#!/usr/bin/env python3
"""
Filename: coinft_tacft_viewer.py
Description: Shows our KitProg CoinFT in Yi's TacFT browser viewer, with his code unchanged.

How it works
  Yi's viewer (github.com/c-y-i/TacFT, tacft-viewer) only reads his own boards: "wire v3" frames over a
  serial port. His code also has the encoder for those frames (tacft_host.protocol.encode_frame). This
  script reads the coin from the KitProg, packs every second sample (~100 Hz) into a wire v3 frame with
  an empty tactile map (we have no finger pads) and the 12 CoinFT channels in the CoinFT trailer, and
  writes it to a virtual serial port. Then it starts his viewer on that port, as if his board were
  plugged in. The CoinFT sample count in each frame is the real one, so his 1000-sample settle, zero
  and drift tracking work as on his board.

What to open in the viewer (http://127.0.0.1:8090)
  The CoinFT panels: 3D force / torque vector, the 6-axis or 12-channel scope ("12 Channels, Zeroed"),
  and the CoinFT Surface tab. The tactile (finger pad) views stay empty.

Force model
  Default: his official CFT24 model with his zero and drift tracking (rough direction only on our coin).
  --model coinA_full gives his viewer our coin's own fit as a linear calibration. His linear calibration
  has NO automatic zero and NO drift tracking: press "Tare All" with hands off after it starts, and
  again whenever it drifts. Shear and twist are then in our relative units (sh, tw), shown as N / N m.

Usage:
  ./run.sh visualization/coinft_tacft_viewer.py                       # coin on the KitProg, CFT24
  ./run.sh visualization/coinft_tacft_viewer.py --model coinA_full    # our coin's fit (Tare All first)
  ./run.sh visualization/coinft_tacft_viewer.py --fake                # no hardware: replays coinA loads
  Ctrl+C stops the bridge and the viewer.
"""

import argparse
import errno
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tty

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_axis_check import CONFIG_DIR, find_port, open_coinft  # noqa: E402
from coinft_yi import DEFAULT_TACFT, import_yi, tacft_version  # noqa: E402

FRAME_EVERY = 2          # one viewer frame per 2 coin samples (~100 Hz, like his boards)


class Bridge:
    def __init__(self, tacft):
        _, self.P = import_yi(tacft)
        self.master, slave = os.openpty()
        tty.setraw(slave)                    # bytes pass through untouched (no newline translation)
        self.slave_path = os.ttyname(slave)
        self._slave = slave                  # kept open so the port exists until the viewer opens it
        os.set_blocking(self.master, False)
        self.count = 0
        self.seq = 0
        self.sent = 0
        self.dropped = 0
        self.t0 = time.monotonic()
        self.blank = np.zeros((self.P.DRIVES, self.P.SENSES), dtype=np.uint16)

    def feed(self, raw):
        """One coin sample (12 raw counts) in; every FRAME_EVERY-th becomes a viewer frame."""
        self.count += 1
        if self.count % FRAME_EVERY:
            return
        P = self.P
        t_us = int((time.monotonic() - self.t0) * 1e6) & 0xFFFFFFFF
        coin = P.CoinSample(version=3, count=self.count, errors=0, time_us=t_us, age_us=0,
                            total_count=self.count, total_errors=0, starts=1,
                            status=P.COIN_SAMPLE | P.COIN_FRESH | P.COIN_POWERED,
                            channels=np.asarray(raw, dtype=np.uint16))
        frame = P.encode_frame(self.blank, sequence=self.seq, origin_us=t_us, flags=P.FLAG_COIN,
                               version=3, coin=coin)
        self.seq += 1
        try:
            os.write(self.master, frame)
            self.sent += 1
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EIO):
                self.dropped += 1            # viewer not reading (yet): drop rather than block
            else:
                raise
        try:
            os.read(self.master, 4096)       # the viewer may send commands; nothing here uses them
        except OSError:
            pass


def kitprog_loop(bridge, port, stop):
    ser, size = open_coinft(port)
    n = (size - 1) // 2
    ser.write(b's')
    try:
        while not stop.is_set():
            if ser.read(1) != b'\x02':
                continue
            d = ser.read(size)
            if len(d) != size or d[-1] != 3:
                continue
            bridge.feed(struct.unpack(f'<{n}H', d[:-1]))
    finally:
        try:
            ser.write(b'i')
        finally:
            ser.close()


def fake_loop(bridge, stop):
    """No hardware: coin A's recorded loads (sanity session) on a slowly drifting baseline, 200 Hz."""
    path = os.path.join(HERE, '..', 'data', 'sanity', 'coinA_sanity.json')
    loads = [r for r in json.load(open(path))['loads'] if not r.get('flagged')]
    seen, cycle = set(), [np.zeros(12)]
    for r in loads:
        if r['key'] not in seen:
            seen.add(r['key'])
            cycle += [np.asarray(r['change'], float), np.zeros(12)]
    rng = np.random.default_rng(0)
    t0 = time.monotonic()
    k = 0
    while not stop.is_set():
        t = k / 200.0
        while time.monotonic() - t0 < t:
            time.sleep(0.001)
        phase = int(max(0.0, t - 8.0) / 3.0) % len(cycle) if t > 8.0 else 0   # 8 s rest for his zero
        raw = 30000 + 0.05 * t + cycle[phase] + rng.normal(0, 2.3, 12)
        bridge.feed(raw)
        k += 1


def model_file(name):
    """Our coin's fit as Yi's linear calibration JSON (matrix 6x12, bias, baseline)."""
    W = json.load(open(os.path.join(CONFIG_DIR, f'{name}_linear.json')))['W']
    f = tempfile.NamedTemporaryFile('w', suffix=f'_{name}.json', delete=False)
    json.dump({'name': f'{name} (coin-ft fit; Tare All with hands off)', 'matrix': W,
               'bias': [0.0] * 6, 'baseline': [0.0] * 12}, f)
    f.close()
    return f.name


def main():
    ap = argparse.ArgumentParser(description="Our KitProg CoinFT in Yi's TacFT browser viewer.")
    ap.add_argument('--port', default=None, help="KitProg serial port (default: auto-detect)")
    ap.add_argument('--tacft', default=None, help=f"Yi's TacFT checkout (default {DEFAULT_TACFT})")
    ap.add_argument('--model', default=None, help="Use our coin's fit, e.g. coinA_full (no auto zero: Tare All)")
    ap.add_argument('--web-port', type=int, default=8090, help="Viewer address port (default 8090)")
    ap.add_argument('--no-open', action='store_true', help="Don't open the browser")
    ap.add_argument('--fake', action='store_true', help="No hardware: replay coin A's recorded loads")
    args = ap.parse_args()

    bridge = Bridge(args.tacft)
    stop = threading.Event()
    if args.fake:
        src = threading.Thread(target=fake_loop, args=(bridge, stop), daemon=True)
        print("FAKE coin: coin A's recorded loads, one every 3 s after an 8 s rest.")
    else:
        port = args.port or find_port()
        src = threading.Thread(target=kitprog_loop, args=(bridge, port, stop), daemon=True)
        print(f"Coin on {port}. Power it 2+ minutes before a demo (start-up drift).")
    src.start()

    host = os.path.join(args.tacft or DEFAULT_TACFT, 'host')
    cmd = [sys.executable, '-c',
           f"import sys; sys.path.insert(0, {host!r}); from tacft_host.cli import main_viewer; "
           f"sys.exit(main_viewer())",
           '--serial-port', bridge.slave_path, '--port', str(args.web_port)]
    if not args.no_open:
        cmd.append('--open')
    if args.model:
        cmd += ['--coin-cal', model_file(args.model)]
        print(f"Model: {args.model}. In the viewer press Tare All with hands off (no automatic zero).")
    print(f"Yi's viewer (TacFT {tacft_version(args.tacft)}) on http://127.0.0.1:{args.web_port}  "
          f"- virtual port {bridge.slave_path}. HANDS OFF for the first ~6 s (his zero).")
    viewer = subprocess.Popen(cmd)
    try:
        while viewer.poll() is None:
            time.sleep(2)
            if not src.is_alive():
                print("\nThe coin stopped streaming - check the KitProg.")
                break
            print(f"\r  frames sent {bridge.sent}, dropped {bridge.dropped}", end='', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if viewer.poll() is None:
            viewer.terminate()
            try:
                viewer.wait(timeout=3)
            except subprocess.TimeoutExpired:
                viewer.kill()
        print("\nClosed.")


if __name__ == '__main__':
    main()

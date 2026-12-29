#!/usr/bin/env python3
"""
Filename: coinft_yi.py
Description: Runs Yi's CoinFT zeroing and model code (TacFT repo, unchanged) on our KitProg stream.

Yi's TacFT host code (github.com/c-y-i/TacFT, host/tacft_host/coinft.py, CoinMLPCalibration) does:
  wait until the CoinFT has sent 1000 samples (~5 s at 200 Hz), zero over the next 100, run the
  official CFT24 network, average the last 10 outputs, and track drift: while |F| < 2.5 N,
  |T| < 0.05 N m and F changes < 0.3 N over 0.5 s, the zero moves toward the reading (20 s time
  constant). His code reads the CoinFT through his own STM32 boards; here each KitProg packet is
  wrapped as one of his CoinSample objects and given to his code as is. Nothing of his is copied
  or changed: it is imported from a TacFT checkout (default ~/Desktop/TacFT, or --tacft / TACFT_ROOT).

Difference from his boards: his firmware keeps the CoinFT powered from the first port open, and his
1000-sample wait counts from that power-up. Here it counts from when this script starts reading.
Power the coin a couple of minutes before a demo either way.

YiCoinFT behaves like coinft_axis_check.CoinFT for the arrow view: history rows are
(time, ft, zeroed channels) where zeroed = raw - Yi's zero, and ft is either Yi's CFT24 output
(--model CFT24) or our coin's own model applied to Yi's zeroed channels.

Usage (through the arrow view):
  ./run.sh visualization/coinft_arrows.py --backend yi                      # all Yi: his zero + CFT24
  ./run.sh visualization/coinft_arrows.py --backend yi --model coinA_full   # his zero, our coin model
  ./run.sh visualization/coinft_yi.py                                       # print his numbers, no window
"""

import argparse
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_axis_check import CoinFT, find_port  # noqa: E402

DEFAULT_TACFT = os.environ.get('TACFT_ROOT', os.path.expanduser('~/Desktop/TacFT'))


def import_yi(root=None):
    """Imports Yi's calibration code from a TacFT checkout. Returns (CoinMLPCalibration, protocol module)."""
    root = root or DEFAULT_TACFT
    host = os.path.join(root, 'host')
    if not os.path.isdir(os.path.join(host, 'tacft_host')):
        sys.exit(f"Yi's TacFT code not found at {root}.\n"
                 f"Get it with:  git clone https://github.com/c-y-i/TacFT.git {root}\n"
                 f"(or pass --tacft /path/to/TacFT)")
    if host not in sys.path:
        sys.path.insert(0, host)
    from tacft_host import protocol
    from tacft_host.coinft import CoinMLPCalibration
    return CoinMLPCalibration, protocol


def tacft_version(root=None):
    """The TacFT commit in use, for the window and recordings."""
    head = os.path.join(root or DEFAULT_TACFT, '.git', 'HEAD')
    try:
        ref = open(head).read().strip()
        if ref.startswith('ref:'):
            ref = open(os.path.join(root or DEFAULT_TACFT, '.git', ref[5:])).read().strip()
        return ref[:7]
    except OSError:
        return 'unknown'


class YiCoinFT(CoinFT):
    """Our KitProg reader; zeroing, drift tracking (and with no own model, the force) are Yi's code."""

    def __init__(self, port, predict=None, auto_port=True, tacft=None):
        CalCls, self.protocol = import_yi(tacft)
        self.cal = CalCls.official_cft24()          # his defaults, as his viewer uses them
        self.own_predict = predict                  # None: show Yi's CFT24 output
        super().__init__(port, predict or (lambda z: np.zeros(6)), auto_port=auto_port, track_zero=False)
        self.yi_ft = np.zeros(6)
        self.t_start = time.monotonic()
        self.noise_std = None
        self._ft0 = None

    # the arrow view and recorder read .offset: here it is Yi's zero (None until he has zeroed)
    @property
    def offset(self):
        b = getattr(self, 'cal', None)
        return None if b is None or b.baseline is None else np.array(b.baseline)

    @offset.setter
    def offset(self, value):        # our base class sets None at start; the zero belongs to Yi's code
        pass

    def zero_progress(self):
        if self.cal.tared:
            return 1.0
        n = self.cal.settle_samples + 100
        return min(0.99, (min(self.count, self.cal.settle_samples) + len(self.cal._tare_accum)) / n)

    def finish_zero(self):
        if self.own_predict is not None:
            self._ft0 = self.own_predict(np.zeros(self.num_ch, dtype=np.float32))

    def retare(self):
        """Like Yi's viewer's Clear Zero: his code zeroes again over the next 100 samples (hands off)."""
        self.cal.clear_tare()
        with self.lock:
            self.history.clear()

    def _sample(self, raw):
        P = self.protocol
        t_us = int((time.monotonic() - self.t_start) * 1e6) & 0xFFFFFFFF
        return P.CoinSample(version=3, count=self.count, errors=0, time_us=t_us, age_us=0,
                            total_count=self.count, total_errors=0, starts=1,
                            status=P.COIN_SAMPLE | P.COIN_FRESH | P.COIN_POWERED,
                            channels=raw.astype(np.uint16))

    def _read_packets(self):
        while self.running:
            if self.ser.read(1) != b'\x02':
                continue
            d = self.ser.read(self.packet_size)
            if len(d) != self.packet_size or d[-1] != 3:
                continue
            raw = np.array(struct.unpack(f'<{self.num_ch}H', d[:-1]), dtype=np.float64)
            self.count += 1
            w = self.cal.apply(self._sample(raw))          # Yi's code: settle, zero, model, track
            if not self.cal.tared:
                continue
            zeroed = raw - self.cal.baseline
            self.yi_ft = w.as_array()
            if self.own_predict is not None:
                if self._ft0 is None:
                    self._ft0 = self.own_predict(np.zeros(self.num_ch, dtype=np.float32))
                ft = self.own_predict(zeroed.astype(np.float32)) - self._ft0
            else:
                ft = self.yi_ft
            row = (time.time(), np.asarray(ft, float), zeroed.astype(np.float32))
            with self.lock:
                self.history.append(row)
                if self.record is not None:
                    self.record.append(row)


def main():
    ap = argparse.ArgumentParser(description="Print Yi's CoinFT output (his zero + CFT24) from the KitProg.")
    ap.add_argument('--port', default=None)
    ap.add_argument('--tacft', default=None, help=f"TacFT checkout (default {DEFAULT_TACFT})")
    ap.add_argument('--seconds', type=float, default=0, help="Stop after this long (0 = until Ctrl+C)")
    args = ap.parse_args()
    s = YiCoinFT(args.port or find_port(), auto_port=args.port is None, tacft=args.tacft)
    print(f"Yi's code: TacFT {tacft_version(args.tacft)}, {s.cal.name}. HANDS OFF while it zeroes.")
    s.start()
    t0 = time.time()
    try:
        while not s.cal.tared:
            if time.time() - t0 > 5 and s.count == 0:
                sys.exit("No packets from the CoinFT.")
            print(f"\r  zeroing {s.zero_progress() * 100:3.0f}%", end='', flush=True)
            time.sleep(0.2)
        print("\n  Fx      Fy      Fz   (N)    Tx       Ty       Tz   (N m)   zero moved (counts)")
        z0 = s.cal.baseline.copy()
        while not args.seconds or time.time() - t0 < args.seconds:
            f = s.yi_ft
            print(f"\r{f[0]:+7.3f} {f[1]:+7.3f} {f[2]:+7.3f}  {f[3]:+8.4f} {f[4]:+8.4f} {f[5]:+8.4f}"
                  f"   {np.abs(s.cal.baseline - z0).mean():6.1f}", end='', flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        s.stop()
        print()


if __name__ == '__main__':
    main()

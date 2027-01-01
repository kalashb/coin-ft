#!/usr/bin/env python3
"""
Filename: coinft_tacft_check.py
Description: Checks whether a CoinFT wired to Yi's TacFT405 board is sending data through it.

Opens the board's serial port (this also turns the coin's power on in Yi's firmware), listens for a
few seconds, decodes his wire v3 frames with his own decoder, and prints the CoinFT counters from the
last frame:
  samples = CoinFT samples the board has received since the coin was started  (~200/s when working)
  errors  = bad CoinFT packets
  starts  = times the board has (re)started the coin. This climbs about once a second while the coin
            stays silent.
  RESULT: COIN IS TALKING  or  coin silent

Used on 2026-12-30 to bring up coin 2 on the TacFT405 Rev A0 carrier board (fix: jumper VCN pad to 3V3 pad).

Usage:
  ./run.sh visualization/coinft_tacft_check.py
  ./run.sh visualization/coinft_tacft_check.py --port /dev/ttyACM0 --seconds 15
Then to see it in Yi's viewer (from ~/Desktop/TacFT/host):
  PYTHONPATH=$PWD ~/Desktop/coin-ft/.venv/bin/python -c "import sys; from tacft_host.cli import main_viewer; sys.exit(main_viewer())" \
      --source serial --serial-port /dev/ttyACM0 --port 8090 --open
"""

import argparse
import os
import sys
import time

import serial
from serial.tools import list_ports

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coinft_yi import DEFAULT_TACFT  # noqa: E402

TACFT_VID = 0xCAFE  # Yi's boards enumerate as cafe:4001 (TacFT405 A0)
TACFT_BAUD = 3000000


def find_tacft_port():
    """Returns the serial port of a connected TacFT board, or exits with a message."""
    for p in list_ports.comports():
        if p.vid == TACFT_VID:
            return p.device
    sys.exit("No TacFT board found (USB cafe:xxxx). Is Yi's board plugged in? "
             "(A KitProg is a different board: use coinft_link_check.py for that.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect Yi's board)")
    ap.add_argument('--seconds', type=float, default=15, help="How long to listen")
    ap.add_argument('--tacft', default=DEFAULT_TACFT, help=f"TacFT checkout (default {DEFAULT_TACFT})")
    args = ap.parse_args()

    host = os.path.join(args.tacft, 'host')
    if not os.path.isdir(os.path.join(host, 'tacft_host')):
        sys.exit(f"Yi's TacFT code not found at {args.tacft}.\n"
                 f"Get it with:  git clone https://github.com/c-y-i/TacFT.git {args.tacft}")
    sys.path.insert(0, host)
    from tacft_host import protocol as P

    port = args.port or find_tacft_port()
    s = serial.Serial(port, TACFT_BAUD, timeout=0.1)
    s.dtr = True
    print(f"Port {port} open (coin power on). Listening {args.seconds:.0f} s...", flush=True)

    def chunks():
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            b = s.read(65536)
            if b:
                yield b

    frames, last = 0, None
    for f in P.decode_frames(chunks(), P.StreamStats()):
        frames += 1
        if f.coin is not None:
            last = f.coin
    s.close()

    print(f"frames: {frames}  ({frames / args.seconds:.0f}/s)")
    if last is None:
        print("No CoinFT trailer in the frames (firmware built without CoinFT?)")
        return
    samples = last.total_count or 0
    print(f"coin samples: {samples}  errors: {last.total_errors}  starts: {last.starts}  powered: {last.is_powered}")
    print("RESULT:", "COIN IS TALKING" if samples > 0 else "coin silent")


if __name__ == '__main__':
    main()

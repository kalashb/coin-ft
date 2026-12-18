#!/usr/bin/env python3
"""
Filename: coinft_link_check.py
Description: Live check of the serial link between a CoinFT and the KitProg, for finding bad wiring.

Prints one line per second:
  good   = valid packets (0x02 ... 0x03, right length)  -> ~200/s on a healthy link
  junk   = bytes that were not part of a valid packet   -> should be 0
  status = OK / GARBLED (data but broken) / SILENT (nothing at all)

It never gives up: if the board goes quiet it keeps re-sending the start command,
so you can wiggle wires / press on solder joints and watch the status change.

Usage:
  ./run.sh visualization/coinft_link_check.py
  ./run.sh visualization/coinft_link_check.py --port /dev/ttyACM1
Quit: Ctrl+C
"""

import argparse
import os
import sys
import time

import serial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coinft_axis_check import BAUD_RATE, find_port  # noqa: E402

PACKET_LEN = 26          # 0x02 + 12 channels x 2 bytes + 0x03


def main():
    ap = argparse.ArgumentParser(description="Live CoinFT serial link check.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    args = ap.parse_args()
    port = args.port or find_port()

    ser = serial.Serial(port, BAUD_RATE, timeout=0.05, exclusive=True)
    ser.write(b'i'); time.sleep(0.2); ser.reset_input_buffer()
    ser.write(b'q'); time.sleep(0.05)
    q = ser.read(1)
    print(f"Port {port}. Reply to 'q': {q.hex() or 'none'} (expected 1a)")
    ser.reset_input_buffer()
    ser.write(b's')
    print("Streaming. Wiggle wires / press joints and watch. Ctrl+C to quit.\n")

    buf = bytearray()
    try:
        while True:
            good = junk = 0
            t_end = time.time() + 1.0
            while time.time() < t_end:
                buf += ser.read(4096)
                while len(buf) >= PACKET_LEN:
                    if buf[0] == 0x02 and buf[PACKET_LEN - 1] == 0x03:
                        good += 1
                        del buf[:PACKET_LEN]
                    else:
                        junk += 1
                        del buf[0]
            if good > 150 and junk == 0:
                status = "OK"
            elif good == 0 and junk == 0:
                status = "SILENT"
                ser.write(b's')          # board may have reset: ask it to stream again
            elif good == 0:
                status = "GARBLED"
            else:
                status = "FLAKY"
            print(f"{time.strftime('%H:%M:%S')}  good {good:4d}/s  junk {junk:5d}  {status}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.write(b'i')
        except (serial.SerialException, OSError):
            pass
        ser.close()


if __name__ == '__main__':
    main()

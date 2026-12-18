#!/usr/bin/env python3
"""
Filename: run_original_visualizer.py
Description: Runs the CoinFT repo's ORIGINAL visualize_coinfts.py, exactly as it is in git, on one
             sensor through a KitProg.

The original is written for the repo's Teensy: 115200 baud, packets "0x00 0x00 + 24 bytes", two
sensors. A KitProg passes on the sensor's own packets instead: 1,000,000 baud, "0x02 + 24 bytes +
0x03", one sensor. So this launcher loads the original code from git (your local edits are not
used) and replaces only the port settings and the packet reader. The model (CFT24), zeroing,
smoothing and plots are the original code, untouched.

Usage:
  ./run.sh visualization/run_original_visualizer.py
  ./run.sh visualization/run_original_visualizer.py --port /dev/ttyACM1
Keep hands off the sensor for the first few seconds (it zeros). Ctrl+C in the terminal to stop.
"""

import argparse
import os
import struct
import subprocess
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_axis_check import BAUD_RATE, find_port  # noqa: E402


def load_original():
    """The committed visualize_coinfts.py as a module (falls back to the file on disk)."""
    try:
        src = subprocess.run(['git', 'show', 'HEAD:visualization/visualize_coinfts.py'], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        origin = "git HEAD"
    except (subprocess.CalledProcessError, FileNotFoundError):
        src = open(os.path.join(HERE, 'visualize_coinfts.py')).read()
        origin = "file on disk"
    mod = types.ModuleType('visualize_coinfts_original')
    mod.__file__ = os.path.join(HERE, 'visualize_coinfts.py')   # so it finds hardware_configs/
    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    return mod, origin


def kitprog_read_packet(ser):
    """One KitProg packet -> [12 raw counts], in the original reader's return format."""
    while True:
        b = ser.read(1)
        if not b:
            return None                     # timeout, as in the original
        if b == b'\x02':
            break
    body = ser.read(25)                     # 24 data bytes + end byte 0x03
    if len(body) != 25 or body[-1] != 0x03:
        return None
    return [np.array(struct.unpack('<12H', body[:24]), dtype=np.float64)]


def main():
    ap = argparse.ArgumentParser(description="Run the repo's original visualizer on a KitProg.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    args = ap.parse_args()

    v, origin = load_original()
    v.NUM_COINFTS = 1
    v.MODEL_FILES, v.NORM_FILES, v.LABELS = v.ALL_MODEL_FILES[:1], v.ALL_NORM_FILES[:1], v.ALL_LABELS[:1]
    v.BODY_LEN = v.BYTES_PER_SENSOR
    v.PORT_NAME = args.port or find_port()
    v.BAUD_RATE = BAUD_RATE
    v.read_packet = kitprog_read_packet
    print(f"Original visualize_coinfts.py from {origin}; KitProg reader on {v.PORT_NAME} at {BAUD_RATE} baud.")
    print("HANDS OFF until it says 'Tare complete.'", flush=True)
    v.main()


if __name__ == '__main__':
    main()

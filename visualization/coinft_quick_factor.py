#!/usr/bin/env python3
"""
Filename: coinft_quick_factor.py
Description: Measure ONE CoinFT's push-down factor with one known weight (5 placements, ~2 min).
             Push-down force (g) = factor x sum of the 12 channel changes from the hands-off reading.
             Needs only pyserial and numpy; works through a KitProg or the repo's Teensy firmware.

Setup: coin flat on a hard surface (taped down), weight placed at the centre on a small contact
       (e.g. a pencil eraser) so it sits only on the coin.

Usage:
  python coinft_quick_factor.py --port /dev/ttyACM0 --grams 100 --unit A
  python coinft_quick_factor.py --port COM6 --link teensy --grams 50 --unit boss
Each result is added to quick_factors.json (next to this script) so units can be compared.
"""
import argparse
import json
import os
import struct
import time

import numpy as np
import serial

LINK = 'kitprog'        # set by --link
GRAMS = 100.0           # set by --grams

def packets(ser):
    """Yields the 12 raw channel counts of each packet."""
    if LINK == 'kitprog':
        ser.write(b'i'); time.sleep(0.2); ser.reset_input_buffer()
        ser.write(b'q'); time.sleep(0.05)
        n = ser.read(1)[0] - 1            # bytes after the start byte, incl. end byte
        ser.write(b's')
        while True:
            if ser.read(1) != b'\x02':
                continue
            d = ser.read(n)
            if len(d) == n and d[-1] == 0x03:
                yield np.array(struct.unpack('<12H', d[:24]), float)
    else:
        ser.write(b'i'); time.sleep(0.2); ser.reset_input_buffer()
        ser.write(b's')
        while True:
            if ser.read(1) != b'\x00' or ser.read(1) != b'\x00':
                continue
            d = ser.read(24)
            if len(d) == 24:
                yield np.array(struct.unpack('<12H', d), float)

def average(gen, ser, seconds):
    ser.reset_input_buffer()              # drop data that piled up while you were busy
    t0, rows = time.time(), []
    while time.time() - t0 < seconds:
        rows.append(next(gen))
    return np.median(rows, axis=0)

def main(ser):
    gen = packets(ser)
    for _ in range(50):
        next(gen)                         # skip the start-up transient
    results = []
    for k in range(1, 6):
        input(f"\n[{k}/5] Hands off, then press Enter "); z1 = average(gen, ser, 2)
        input(f"Place the {GRAMS:g} g weight at the centre, let go, press Enter "); time.sleep(1); load = average(gen, ser, 3)
        input("Remove it, press Enter "); time.sleep(1); z2 = average(gen, ser, 2)
        s = (load - (z1 + z2) / 2).sum()
        print(f"  sum of the 12 channel changes: {s:.0f} counts -> {GRAMS / s:.4f} g per count")
        if s < 50:
            print("  !! very small change - is the weight on the coin? is the sensor streaming?")
        results.append(GRAMS / s)
    f = float(np.median(results))
    print(f"\nYOUR FACTOR: {f:.4f} g per count  =  {f * 0.00981:.2e} N per count")
    print("Push-down force (g) = factor x sum of the 12 channel changes from the hands-off reading.")
    return f, results

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Measure one CoinFT's push-down factor with a known weight.")
    ap.add_argument('--port', required=True, help="e.g. /dev/ttyACM0 or COM6")
    ap.add_argument('--link', choices=['kitprog', 'teensy'], default='kitprog')
    ap.add_argument('--grams', type=float, required=True, help="the known weight, in grams")
    ap.add_argument('--unit', required=True, help="a label for this coin, e.g. A, B, C (write it on the coin)")
    a = ap.parse_args()
    LINK, GRAMS = a.link, a.grams
    ser = serial.Serial(a.port, 1000000 if LINK == 'kitprog' else 115200, timeout=0.1)
    try:
        f, trials = main(ser)
    finally:
        ser.write(b'i'); ser.close()
    log = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'quick_factors.json')
    rows = json.load(open(log)) if os.path.exists(log) else []
    rows.append({'unit': a.unit, 'grams': GRAMS, 'g_per_count': f, 'trials': trials,
                 'link': LINK, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
    json.dump(rows, open(log, 'w'), indent=1)
    spread = np.ptp(trials) / f * 100
    print(f"Saved to {log}. Spread between your 5 placements: {spread:.0f}% "
          f"({'good' if spread < 10 else 'noisy - check the weight sits only on the coin, centred'})")
    units = {}
    for r in rows:
        units[r['unit']] = r['g_per_count']          # latest result per unit
    if len(units) > 1:
        v = np.array(list(units.values()))
        print("All units so far: " + ", ".join(f"{u} {x:.4f}" for u, x in units.items())
              + f"  -> mean {v.mean():.4f} g/count, units differ by +/-{v.std() / v.mean() * 100:.0f}%")

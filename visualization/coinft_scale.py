#!/usr/bin/env python3
"""
Filename: coinft_scale.py
Description: Use a single CoinFT (connected through a KitProg) as a scale.

Every measurement is a tare / load / tare cycle:
  1. Empty the sensor        -> zero reading
  2. Place the object        -> loaded reading
  3. Remove the object       -> zero reading again
The load is the loaded reading minus the average of the two zeros, which cancels slow drift.
Anything permanently attached (a tray, a cup) is part of the zero, so it is subtracted automatically.

Modes
  Weigh (default)      Weighs objects, taking the median of several placements.
  --collect            Records known weights (from your weight set or the precision scale) to build
                       a weight model for THIS sensor from its 12 raw channels. Data is appended to
                       hardware_configs/<sensor>_scale_data.json, so you can add more in later sessions.
                       The model is refit and saved at the end.
  --fit                Refits the model from the saved data (no hardware needed).
  --quick-cal GRAMS    Old method: scales the generic model's Fz with one known weight.

Which model is used when weighing
  1. hardware_configs/<sensor>_scale_raw.json   (own raw-channel model, from --collect/--fit)  - preferred
  2. hardware_configs/<sensor>_scale.json       (correction factor on the generic model's Fz)
  3. the generic model's Fz as is

Usage:
  ./run.sh visualization/coinft_scale.py
  ./run.sh visualization/coinft_scale.py --collect
  ./run.sh visualization/coinft_scale.py --fit
"""

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coinft_axis_check import CONFIG_DIR, DEFAULT_SENSOR, find_port, load_model, open_coinft  # noqa: E402

G = 9.80665            # m/s^2
SETTLE_SECONDS = 1.0   # wait after Enter before measuring, so the fastest creep of the soft layer is skipped
                       # (press Enter only once your hand is away and the object is still)
MEASURE_SECONDS = 2.0  # averaging time per reading
PLACEMENTS = 3         # placements per object; the median is reported
AXES = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']


# =========================
# Hardware I/O
# =========================
def collect(ser, packet_size, seconds):
    """Streams for `seconds` and returns the raw packets as an (N, channels) array."""
    n_ch = (packet_size - 1) // 2
    ser.reset_input_buffer()
    ser.write(b's')
    rows, t_end = [], time.time() + seconds
    while time.time() < t_end:
        if ser.read(1) != b'\x02':
            continue
        d = ser.read(packet_size)
        if len(d) == packet_size and d[-1] == 3:
            rows.append(struct.unpack(f'<{n_ch}H', d[:-1]))
    ser.write(b'i')
    time.sleep(0.05)
    a = np.array(rows, dtype=np.float64)
    return a[10:] if len(a) > 20 else a      # drop the first few samples after start-up


def measure(ser, packet_size, label):
    print(f"   waiting {SETTLE_SECONDS:.0f} s, then measuring {label}", end="", flush=True)
    time.sleep(SETTLE_SECONDS)
    a = collect(ser, packet_size, MEASURE_SECONDS)
    print(f" ... done")
    if len(a) == 0:
        raise RuntimeError("No data received - check the USB connection.")
    return a.mean(axis=0), a.std(axis=0)


def cycle(ser, packet_size, what="the object", where="in the CENTER"):
    """One tare / load / tare cycle. Returns (raw delta per channel, zero drift, noise)."""
    input(f"\n  1) Nothing on the sensor, hands off. Press Enter... ")
    zero_before, noise = measure(ser, packet_size, "empty sensor")
    input(f"  2) Place {what} gently {where}, let go. Press Enter... ")
    loaded, _ = measure(ser, packet_size, "load")
    input(f"  3) Remove it, hands off. Press Enter... ")
    zero_after, _ = measure(ser, packet_size, "empty sensor again")
    delta = loaded - (zero_before + zero_after) / 2
    drift = float(np.max(np.abs(zero_after - zero_before)))
    return delta, drift, float(np.max(noise))


# =========================
# Weight models
# =========================
def features(delta, kind):
    d = np.atleast_2d(delta)
    return d if kind == 'linear' else np.hstack([d, d ** 2 / 1000.0])


def fit_raw_model(data):
    """Ridge regression from raw channel deltas to grams (no intercept: zero load -> zero delta)."""
    return fit_ridge(np.array([r['delta'] for r in data]), np.array([r['grams'] for r in data]))


def fit_ridge(X_raw, y):
    """Ridge regression from raw channel deltas X_raw (N, channels) to one target y (N,), no intercept.
    Picks the feature set and regularization with the lowest leave-one-out error."""
    best = None
    for kind in ('linear', 'quadratic'):
        X = features(X_raw, kind)
        scale = np.sqrt((X ** 2).mean(axis=0)) + 1e-9
        Xs = X / scale
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
            A = Xs.T @ Xs + lam * len(y) * np.eye(Xs.shape[1])
            w = np.linalg.solve(A, Xs.T @ y)
            H = Xs @ np.linalg.solve(A, Xs.T)                    # hat matrix -> exact LOO residuals
            loo = (y - Xs @ w) / np.clip(1 - np.diag(H), 1e-6, None)
            rmse = float(np.sqrt(np.mean(loo ** 2)))
            if best is None or rmse < best['loo_rmse_g']:
                best = {'kind': kind, 'lambda': lam, 'w': (w / scale).tolist(),
                        'loo_rmse_g': rmse, 'loo_resid': loo.tolist()}
    return best


def predict_raw(model, delta):
    return float((features(delta, model['kind']) @ np.array(model['w']))[0])


def report_fit(model, data):
    print(f"\nModel: {model['kind']} ridge (lambda={model['lambda']:g}), fit on {len(data)} placements")
    print(f"Leave-one-out error (honest estimate for new placements): +/-{model['loo_rmse_g']:.1f} g RMS")
    print(f"\n  {'known g':>8}  {'predicted g':>11}  {'error g':>8}")
    for r, res in sorted(zip(data, model['loo_resid']), key=lambda t: t[0]['grams']):
        print(f"  {r['grams']:8.1f}  {r['grams'] - res:11.1f}  {-res:+8.1f}")


# =========================
# Modes
# =========================
def mode_collect(ser, packet_size, data_path, raw_path):
    data = json.load(open(data_path)) if os.path.exists(data_path) else []
    print(f"\n=== Collect known weights ({len(data)} placements saved so far) ===")
    print("Suggested: 10, 20, 50, 100 g and a few stacks (150, 200 g ...), or objects weighed on the")
    print("precision scale. Each one is placed 3 times: center, a bit off one way, a bit off the other way,")
    print("so the model learns to ignore exactly where things sit.")
    spots = ["in the CENTER", "slightly OFF-CENTER (a few mm one way)", "slightly OFF-CENTER (the other way)"]
    try:
        while True:
            ans = input("\nKnown mass in grams (or press Enter to finish): ").strip()
            if not ans:
                break
            grams = float(ans)
            for k, where in enumerate(spots, 1):
                print(f"\n  [{grams:g} g, placement {k}/{len(spots)}]")
                delta, drift, noise = cycle(ser, packet_size, f"the {grams:g} g weight", where)
                data.append({'grams': grams, 'delta': delta.tolist(), 'drift': drift,
                             'time': time.strftime('%Y-%m-%d %H:%M:%S')})
                json.dump(data, open(data_path, 'w'), indent=1)       # save after every placement
                print(f"   saved (signal {np.max(np.abs(delta)):.0f} counts, drift {drift:.0f})")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped - everything recorded so far is saved.")
    mode_fit(data_path, raw_path)


def mode_fit(data_path, raw_path):
    if not os.path.exists(data_path):
        print(f"No data yet at {os.path.relpath(data_path)}. Run with --collect first.")
        return
    data = json.load(open(data_path))
    masses = sorted({r['grams'] for r in data})
    if len(data) < 6 or len(masses) < 2:
        print(f"\nNeed at least 6 placements of 2+ different masses to fit (have {len(data)} of {masses}).")
        return
    model = fit_raw_model(data)
    model.update({'trained_masses_g': masses, 'n_placements': len(data),
                  'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')})
    json.dump(model, open(raw_path, 'w'), indent=1)
    report_fit(model, data)
    print(f"\nSaved to {os.path.relpath(raw_path)} - weighing will use it from now on.")
    print(f"Trained range: {masses[0]:g}-{masses[-1]:g} g. Readings outside this range are less reliable.")


def mode_quick_cal(ser, packet_size, predict, ft_zero, known_g, factor_path):
    readings = []
    for k in range(1, PLACEMENTS + 1):
        print(f"\n  [quick calibration, placement {k}/{PLACEMENTS}]")
        delta, _, _ = cycle(ser, packet_size, f"the {known_g:g} g object")
        fz = float(abs((predict(delta) - ft_zero)[2]))
        readings.append(fz / G * 1000)
        print(f"   generic model read {readings[-1]:.1f} g")
    factor = known_g / float(np.median(readings))
    json.dump({'fz_factor': factor, 'known_g': known_g, 'readings_g': readings,
               'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}, open(factor_path, 'w'), indent=2)
    print(f"\nCorrection factor {factor:.3f} saved to {os.path.relpath(factor_path)}")


def mode_weigh(ser, packet_size, predict, ft_zero, raw_path, factor_path):
    raw_model, factor = None, None
    if os.path.exists(raw_path):
        raw_model = json.load(open(raw_path))
        lo, hi = raw_model['trained_masses_g'][0], raw_model['trained_masses_g'][-1]
        print(f"Using this sensor's own weight model ({raw_model['n_placements']} placements, "
              f"{lo:g}-{hi:g} g, about +/-{raw_model['loo_rmse_g']:.1f} g per placement)")
    elif os.path.exists(factor_path):
        factor = json.load(open(factor_path))['fz_factor']
        print(f"Using generic model x correction factor {factor:.3f}. "
              f"For better accuracy run --collect with your weight set.")
    else:
        factor = 1.0
        print("Uncalibrated generic model. Run --collect with your weight set first for real numbers.")

    while True:
        print(f"\n=== Weigh an object: {PLACEMENTS} placements, median reported ===")
        print("Lift it off completely between placements.")
        readings = []
        for k in range(1, PLACEMENTS + 1):
            print(f"\n  [placement {k}/{PLACEMENTS}]")
            delta, drift, noise = cycle(ser, packet_size)
            if raw_model:
                g = predict_raw(raw_model, delta)
            else:
                g = float(abs((predict(delta) - ft_zero)[2])) * factor / G * 1000
            readings.append(g)
            print(f"   reading: {g:.1f} g")
            if np.max(np.abs(delta)) < 10 * noise:
                print("   ! Signal is close to the noise - object may be too light to weigh reliably.")
        med = float(np.median(readings))
        spread = max(readings) - min(readings)
        print("\n" + "=" * 50)
        print(f"   WEIGHT:  {med:.1f} g   ({med / 1000 * G:.3f} N)")
        print(f"   placements: {', '.join(f'{r:.1f}' for r in readings)} g   (spread {spread:.1f} g)")
        print("=" * 50)
        if raw_model and not (0.8 * lo <= med <= 1.2 * hi):
            print(f"   ! Outside the trained range ({lo:g}-{hi:g} g) - add a known weight near this to --collect.")
        if input("\nWeigh another? [Y/n] ").strip().lower() == 'n':
            break


def main():
    ap = argparse.ArgumentParser(description="Weigh objects with a CoinFT.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    ap.add_argument('--sensor', default=DEFAULT_SENSOR, help="Name prefix for files in hardware_configs/")
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--collect', action='store_true', help="Record known weights and fit this sensor's model")
    g.add_argument('--fit', action='store_true', help="Refit from saved data (no hardware)")
    g.add_argument('--quick-cal', type=float, metavar='GRAMS', help="One-weight correction of the generic model")
    ap.add_argument('--settle', type=float, default=SETTLE_SECONDS,
                    help=f"Seconds to wait after Enter before measuring (default {SETTLE_SECONDS:g})")
    args = ap.parse_args()
    globals()['SETTLE_SECONDS'] = args.settle

    data_path = os.path.join(CONFIG_DIR, f'{args.sensor}_scale_data.json')
    raw_path = os.path.join(CONFIG_DIR, f'{args.sensor}_scale_raw.json')
    factor_path = os.path.join(CONFIG_DIR, f'{args.sensor}_scale.json')

    if args.fit:
        mode_fit(data_path, raw_path)
        return

    predict, _ = load_model(args.sensor)
    port = args.port or find_port()
    ser, packet_size = open_coinft(port)
    ft_zero = predict(np.zeros((packet_size - 1) // 2, dtype=np.float32))
    print(f"Port: {port}")
    try:
        if args.collect:
            mode_collect(ser, packet_size, data_path, raw_path)
        elif args.quick_cal:
            mode_quick_cal(ser, packet_size, predict, ft_zero, args.quick_cal, factor_path)
        else:
            mode_weigh(ser, packet_size, predict, ft_zero, raw_path, factor_path)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        try:
            ser.write(b'i')
        finally:
            ser.close()
        print("Closed.")


if __name__ == '__main__':
    main()

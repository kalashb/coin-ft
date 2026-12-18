#!/usr/bin/env python3
"""
Filename: coinft_demo.py
Description: Live demo for one finger-mounted CoinFT on a KitProg: how hard, where, and which way.
             Includes a guided calibration (--collect) that uses only known weights.

Sensor axes (decide once, mark them on the finger with a pen):
  +X  along the finger, toward the fingertip
  +Y  across the finger: +X turned 90 deg counterclockwise, looking down at the pad
  Fn  normal force, pressing INTO the pad is positive
  Fy  shear (sideways) force across the finger
  Fx  shear along the finger (not calibrated by --collect; shown as 0 once calibrated)

Calibration setups (--collect walks you through them; the finger base is clamped, never the tip):
  A  PAD UP      weight on the pad at: centre, +X end, -X end, +Y side, -Y side
                 -> normal force Fn, and where on the pad the press is
  B  ON +Y SIDE  finger rolled 90 deg so the +Y side faces the table; weight on the upward side at:
                 tip end, centre, base end  -> shear toward +Y
  C  ON -Y SIDE  same, rolled the other way  -> shear toward -Y
Each placement is empty -> weight -> empty, so the fingertip's own weight is cancelled in every setup.

Modes
  Live (default)   Hands off ~2 s while it zeros, then shows total force, where the press is,
                   the shear arrow, the normal force and a scrolling trace.
  --collect        Guided measurements (above). Saves after every placement; refits at the end.
  --fit            Refit from the saved data (no hardware needed).

Quit live view: press q (or Ctrl+W) in the window, close it, or Ctrl+C in the terminal.

Usage:
  ./run.sh visualization/coinft_demo.py --collect
  ./run.sh visualization/coinft_demo.py
  ./run.sh visualization/coinft_demo.py --fit
  ./run.sh visualization/coinft_demo.py --name finger2 --port /dev/ttyACM1
"""

import argparse
import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coinft_axis_check import CONFIG_DIR, DEFAULT_SENSOR, CoinFT, find_port, load_model, open_coinft  # noqa: E402
from coinft_scale import G, cycle, features, fit_ridge  # noqa: E402

TRACE_SECONDS = 10.0
SMOOTH_SAMPLES = 40          # ~0.2 s at 200 Hz, steadies the readout
FORCE_SCALE = 0.5            # every displayed force (N) is multiplied by this; change with --force-scale
MIN_FN_FOR_LOCATION = 0.05   # N; below this the press location is just noise, so it isn't shown
FORCES = ['Fx', 'Fy', 'Fn']
COLORS = ['tab:red', 'tab:green', 'tab:blue']

# Setup -> (title, how to set the finger up, force direction [x, y, n] per unit weight, spots)
# A spot is (name, where to put the weight, which offset it uses: 'x+', 'x-', 'y+', 'y-' or None)
SETUPS = {
    'A': ("PAD UP",
          "Clamp the finger by its BASE with the pad facing straight up (level).",
          (0, 0, 1),
          [('centre', "in the CENTRE of the pad", None),
           ('+X end', "at the +X END of the pad (fingertip end)", 'x+'),
           ('-X end', "at the -X END of the pad (base end)", 'x-'),
           ('+Y side', "on the +Y SIDE of the pad", 'y+'),
           ('-Y side', "on the -Y SIDE of the pad", 'y-')]),
    'B': ("ON +Y SIDE",
          "Roll the finger 90 deg so the +Y side faces the TABLE (pad now faces sideways). Clamp it by its BASE.",
          (0, 1, 0),
          [('tip end', "on the TOP (upward-facing side) of the fingertip, at the TIP END", None),
           ('centre', "on the TOP of the fingertip, in the CENTRE", None),
           ('base end', "on the TOP of the fingertip, at the BASE END", None)]),
    'C': ("ON -Y SIDE",
          "Roll the finger 90 deg the other way so the -Y side faces the TABLE. Clamp it by its BASE.",
          (0, -1, 0),
          [('tip end', "on the TOP (upward-facing side) of the fingertip, at the TIP END", None),
           ('centre', "on the TOP of the fingertip, in the CENTRE", None),
           ('base end', "on the TOP of the fingertip, at the BASE END", None)]),
}


def paths(name):
    return (os.path.join(CONFIG_DIR, f'{name}_finger_data.json'),
            os.path.join(CONFIG_DIR, f'{name}_finger_cal.json'))


def predict_many(model, deltas):
    return features(deltas, model['kind']) @ np.array(model['w'])


# =========================
# Collect / fit
# =========================
def ask(prompt, default=None, kind=float):
    while True:
        ans = input(prompt).strip()
        if not ans:
            return default
        try:
            return kind(ans)
        except ValueError:
            print("   Please type a number.")


def mode_collect(port, name):
    data_path, _ = paths(name)
    data = json.load(open(data_path)) if os.path.exists(data_path) else []
    ser, packet_size = open_coinft(port)
    print(f"Port: {port}")
    print(f"\n=== Collect: {len(data)} placements saved so far in {os.path.relpath(data_path)} ===")

    masses = None
    while not masses:
        ans = input("Weights to use, in grams, separated by spaces [10 20 50 100]: ").strip() or "10 20 50 100"
        try:
            masses = [float(m) for m in ans.split()]
        except ValueError:
            print("   Please type numbers, e.g. 10 20 50 100")

    try:
        for key, (title, how, direction, spots) in SETUPS.items():
            n = len(masses) * len(spots)
            print("\n" + "=" * 70)
            print(f"SETUP {key}: {title}   ({len(masses)} weights x {len(spots)} spots = {n} placements)")
            print(f"  {how}")
            print("=" * 70)
            if input("Press Enter when set up, or type s + Enter to skip this setup: ").strip().lower() == 's':
                continue
            offs = {}
            if key == 'A':
                print("  Distances from the pad centre to each spot (press Enter to keep the value in brackets):")
                dxp = ask("    +X end spot, mm [42]: ", 42.0)
                dxm = ask("    -X end spot, mm [60]: ", 60.0)
                dyp = ask("    +Y side spot, mm [6]: ", 6.0)
                dym = ask("    -Y side spot, mm [6]: ", 6.0)
                offs = {'x+': (dxp, 0), 'x-': (-dxm, 0), 'y+': (0, dyp), 'y-': (0, -dym), None: (0, 0)}
            for grams in masses:
                w = grams / 1000 * G
                for k, (spot, where, off) in enumerate(spots, 1):
                    print(f"\n  [Setup {key}, {grams:g} g, spot {k}/{len(spots)}: {spot}]")
                    delta, drift, noise = cycle(ser, packet_size, f"the {grams:g} g weight", where)
                    x_mm, y_mm = offs.get(off, (0, 0)) if key == 'A' else (None, None)
                    data.append({'setup': key, 'spot': spot, 'grams': grams,
                                 'target_N': [w * direction[0], w * direction[1], w * direction[2]],
                                 'x_mm': x_mm, 'y_mm': y_mm,
                                 'delta': delta.tolist(), 'drift': drift,
                                 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
                    json.dump(data, open(data_path, 'w'), indent=1)       # save after every placement
                    print(f"   saved (signal {np.max(np.abs(delta)):.0f} counts, drift {drift:.0f})")
                    if np.max(np.abs(delta)) < 10 * noise:
                        print("   ! Signal is close to the noise - this weight may be too light here.")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped - everything recorded so far is saved. Rerun --collect to add more.")
    finally:
        try:
            ser.write(b'i')
        finally:
            ser.close()
    mode_fit(name)


def mode_fit(name):
    data_path, cal_path = paths(name)
    if not os.path.exists(data_path):
        print(f"No data yet at {os.path.relpath(data_path)}. Run with --collect first.")
        return
    data = json.load(open(data_path))
    if len(data) < 10:
        print(f"\nNeed at least 10 placements to fit (have {len(data)}). Collect more.")
        return
    X = np.array([r['delta'] for r in data])
    Y = np.array([r['target_N'] for r in data])
    cal = {'forces': {}, 'location': {}, 'n_placements': len(data),
           'setups': sorted({r['setup'] for r in data}), 'masses_g': sorted({r['grams'] for r in data}),
           'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}

    print(f"\nFit on {len(data)} placements (setups {', '.join(cal['setups'])})")
    print(f"  {'output':16} {'trained range':>20}  {'typical error':>14}")
    for i, ax in enumerate(FORCES):
        y = Y[:, i]
        if np.ptp(y) < 1e-6:
            print(f"  {ax:16} {'no data':>20}  - not calibrated")
            continue
        m = fit_ridge(X, y); m.pop('loo_resid')
        cal['forces'][ax] = m
        print(f"  {ax + ' (N)':16} {y.min():+8.3f} .. {y.max():+8.3f}  {m['loo_rmse_g']:11.3f} N")

    # Location: fit the "lever" Fn*x and Fn*y (linear in the raw signal) on pad-up placements;
    # live, location = lever / Fn.
    pad = [r for r in data if r['setup'] == 'A']
    if len(pad) >= 10 and len({(r['x_mm'], r['y_mm']) for r in pad}) >= 3:
        cal['pad_mm'] = [min(r['x_mm'] for r in pad), max(r['x_mm'] for r in pad),
                         min(r['y_mm'] for r in pad), max(r['y_mm'] for r in pad)]   # x0, x1, y0, y1
        Xa = np.array([r['delta'] for r in pad])
        fn = np.array([r['target_N'][2] for r in pad])
        for c in ('x', 'y'):
            pos = np.array([r[f'{c}_mm'] for r in pad])
            if np.ptp(pos) < 1e-6:
                continue
            m = fit_ridge(Xa, fn * pos); m.pop('loo_resid')
            cal['location'][c] = m
            err_mm = m['loo_rmse_g'] / max(float(np.median(fn)), 1e-6)
            print(f"  {'press ' + c + ' (mm)':16} {pos.min():+8.1f} .. {pos.max():+8.1f}  "
                  f"{err_mm:11.1f} mm (at a typical weight)")
    else:
        print("  press location    not enough pad-up (setup A) placements yet")

    json.dump(cal, open(cal_path, 'w'), indent=1)
    print(f"\nSaved to {os.path.relpath(cal_path)} - the live view uses it from now on.")
    print("Typical error = leave-one-out estimate for a new placement. Outside the trained range, trust it less.")


# =========================
# Live view
# =========================
def mode_live(port, args):
    _, cal_path = paths(args.name)
    cal = json.load(open(cal_path)) if os.path.exists(cal_path) else None
    if cal:
        print(f"Using this sensor's calibration ({cal['n_placements']} placements, {cal['timestamp']})")
    else:
        print(f"No calibration at {os.path.relpath(cal_path)} - showing the generic CFT24 model "
              f"(no press location). Run --collect for real numbers.")
    loc = cal['location'] if cal else {}

    predict, _ = load_model(args.sensor)
    print(f"Port: {port}")
    sensor = CoinFT(port, predict, auto_port=args.port is None)
    sensor.start()
    print("HANDS OFF - zeroing (finger in the position you'll use)...", flush=True)
    t0 = time.time()
    while sensor.zero_progress() < 1.0:
        if time.time() - t0 > 5.0 and sensor.count == 0:
            sensor.stop()
            sys.exit("No data packets from the CoinFT after 5 s (the port opened, but nothing valid is streaming).\n"
                     "Check: board powered? wiring/solder joints? Try: ./run.sh visualization/coinft_link_check.py")
        time.sleep(0.05)
    sensor.finish_zero()
    print("Ready. Press q in the window (or Ctrl+C here) to quit.", flush=True)

    def forces(D, ft):
        """(N, 3) array of [Fx, Fy, Fn] in N."""
        if cal:
            out = np.zeros((len(D), 3))
            for i, ax in enumerate(FORCES):
                if ax in cal['forces']:
                    out[:, i] = predict_many(cal['forces'][ax], D)
            return out
        return np.column_stack([ft[:, 0], ft[:, 1], -ft[:, 2]])   # generic: pressing down = -Fz

    # --- Layout ---
    fig = plt.figure(figsize=(13, 7))
    fig.canvas.manager.set_window_title("CoinFT finger demo")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1], width_ratios=[1.2, 1, 1, 0.5])
    ax_num = fig.add_subplot(gs[0, 0]); ax_num.axis('off')
    ax_loc = fig.add_subplot(gs[0, 1])
    ax_sh = fig.add_subplot(gs[0, 2])
    ax_n = fig.add_subplot(gs[0, 3])
    ax_tr = fig.add_subplot(gs[1, :])
    src = "this sensor's calibration" if cal else "generic model - NOT calibrated"

    ax_num.text(0.5, 0.97, "Total force", ha='center', va='top', fontsize=14)
    big = ax_num.text(0.5, 0.62, "", ha='center', va='center', fontsize=40, fontweight='bold')
    sub = ax_num.text(0.5, 0.32, "", ha='center', va='center', fontsize=11, color='gray')
    ax_num.text(0.5, 0.05, src, ha='center', va='bottom', fontsize=9, color='gray')

    # Pad map: the box is the calibrated area (the spots used in setup A)
    x0, x1, y0, y1 = (cal or {}).get('pad_mm', [-60.0, 42.0, -6.0, 6.0])
    mx, my = 0.15 * (x1 - x0) + 1, 0.5 * (y1 - y0) + 1          # margin around the calibrated area
    xlim, ylim = (x0 - mx, x1 + mx), (y0 - my, y1 + my)
    ax_loc.set_title("Where the press is (pad, from above)", fontsize=10)
    ax_loc.set_xlabel("x (mm)  ->  +X fingertip"); ax_loc.set_ylabel("y (mm)  ->  +Y")
    ax_loc.grid(True, alpha=0.3)
    ax_loc.set_xlim(*xlim); ax_loc.set_ylim(*ylim)              # not to scale: y is stretched so it's readable
    ax_loc.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls='--', color='gray'))
    dot, = ax_loc.plot([], [], 'o', color='tab:orange', ms=18, alpha=0.85)
    loc_msg = ax_loc.text(sum(xlim) / 2, ylim[0] + 0.08 * (ylim[1] - ylim[0]), "" if loc else "not calibrated (needs setup A)",
                          ha='center', fontsize=9, color='gray')

    ax_sh.set_title("Shear direction (from above)", fontsize=10)
    ax_sh.set_aspect('equal')
    ax_sh.axhline(0, color='k', lw=0.6); ax_sh.axvline(0, color='k', lw=0.6)
    ax_sh.set_xlabel("Fx (N)  ->  +X"); ax_sh.set_ylabel("Fy (N)  ->  +Y")
    ax_sh.grid(True, alpha=0.3)
    arrow = ax_sh.quiver([0], [0], [0], [0], angles='xy', scale_units='xy', scale=1,
                         color='tab:purple', width=0.02)

    bar_n = ax_n.bar(['Fn'], [0], color=COLORS[2])[0]
    ax_n.set_title("Normal (N)", fontsize=10)
    ax_n.axhline(0, color='k', lw=0.8)
    ax_n.grid(True, axis='y', alpha=0.3)

    lines = [ax_tr.plot([], [], color=c, lw=1.4, label=n)[0] for n, c in zip(FORCES, COLORS)]
    ax_tr.set_xlim(-TRACE_SECONDS, 0)
    ax_tr.set_xlabel("Time (s)"); ax_tr.set_ylabel("Force (N)")
    ax_tr.legend(loc='upper left', fontsize=9)
    ax_tr.grid(True, alpha=0.3)
    fig.tight_layout()

    def update(_):
        with sensor.lock:
            rows = list(sensor.history)
        if not sensor.connected:
            big.set_text("USB lost"); big.set_color('purple')
            sub.set_text("reconnecting... let go of the sensor")
            return
        if len(rows) < 2:
            return
        t = np.array([r[0] for r in rows]); t -= t[-1]
        D = np.array([r[2] for r in rows])
        F = forces(D, np.array([r[1] for r in rows])) * args.force_scale   # display scale (see --force-scale)
        fx, fy, fn = F[-SMOOTH_SAMPLES:].mean(axis=0)
        fn_cal = fn / args.force_scale                                     # unscaled, for the press location
        total = float(np.sqrt(fx ** 2 + fy ** 2 + fn ** 2))
        shear = float(np.hypot(fx, fy))

        big.set_text(f"{total:5.2f} N"); big.set_color('black')
        sub.set_text(f"~{total / G * 1000:.0f} g   |   normal {fn:.2f} N   |   shear {shear:.2f} N")

        if loc and fn_cal > MIN_FN_FOR_LOCATION:
            Dm = D[-SMOOTH_SAMPLES:].mean(axis=0, keepdims=True)
            px = float(predict_many(loc['x'], Dm)[0]) / fn_cal if 'x' in loc else 0.0
            py = float(predict_many(loc['y'], Dm)[0]) / fn_cal if 'y' in loc else 0.0
            dot.set_data([np.clip(px, *xlim)], [np.clip(py, *ylim)])
            loc_msg.set_text(f"x {px:+.1f} mm, y {py:+.1f} mm")
        else:
            dot.set_data([], [])
            if loc:
                loc_msg.set_text("press the pad to see where")

        arrow.set_UVC([fx], [fy])
        lim = max(0.3, shear * 1.3)
        ax_sh.set_xlim(-lim, lim); ax_sh.set_ylim(-lim, lim)
        bar_n.set_height(fn)
        nlim = max(0.5, abs(fn) * 1.3)
        ax_n.set_ylim(-0.2 * nlim, nlim)

        for i, ln in enumerate(lines):
            ln.set_data(t, F[:, i])
        lo, hi = float(min(F.min(), -0.1)), float(max(F.max(), 0.5))
        pad = 0.1 * (hi - lo)
        ax_tr.set_ylim(lo - pad, hi + pad)

    _ani = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()
        print("Closed.")


def main():
    ap = argparse.ArgumentParser(description="Live CoinFT finger demo: how hard, where, and which way.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    ap.add_argument('--name', default='finger',
                    help="Name for this sensor's calibration files: hardware_configs/<name>_finger_*.json")
    ap.add_argument('--force-scale', type=float, default=FORCE_SCALE,
                    help=f"Multiply every displayed force (N) by this (default {FORCE_SCALE:g})")
    ap.add_argument('--sensor', default=DEFAULT_SENSOR, help="Generic model prefix in hardware_configs/ (fallback)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--collect', action='store_true', help="Guided weight measurements, then fit")
    g.add_argument('--fit', action='store_true', help="Refit from saved data (no hardware)")
    args = ap.parse_args()

    if args.fit:
        mode_fit(args.name)
        return
    port = args.port or find_port()
    if args.collect:
        mode_collect(port, args.name)
    else:
        mode_live(port, args)


if __name__ == '__main__':
    main()

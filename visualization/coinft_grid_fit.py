#!/usr/bin/env python3
"""
Filename: coinft_grid_fit.py
Description: Fits THIS coin's own model from grid sessions (coinft_grid_session.py), for coinft_arrows.py.

What a grid session can teach
  Every press is a straight push at a known point (x, y). A push F there makes
      Fz = -F,   Mx = -F * y,   My = F * x
  so the push and where it lands (the press point) can be fitted from the 12 channels.
  The fit works on the channel GROUPS (channels that always move together, found automatically),
  which is less noisy than 12 separate weights.

What it can NOT teach (left at 0 in the model, and said so in the arrow window)
  - Fx, Fy (shear) and Mz (twist): no sideways push or twist was in the data.
  - Newtons, unless a known weight was used: with tweezer presses the size is RELATIVE
    (1.0 = an average press of the session). Add --scale-session with a known-weight session
    (e.g. 3 presses of a 100 g weight at the centre) to turn it into newtons.

How good is it
  Each point is predicted by a model fitted WITHOUT that point's presses (leave-one-point-out), and
  the error in mm is printed next to the generic CFT24 model's error on the same presses.

Usage:
  ./run.sh visualization/coinft_grid_fit.py coinA_tweezers --name coinA
  ./run.sh visualization/coinft_grid_fit.py coinA_tweezers --name coinA --scale-session coinA_100g_centre
  ./run.sh visualization/coinft_arrows.py --model coinA --press-point
Writes hardware_configs/<name>_linear.json.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_grid_html import SESSION_DIR, channel_groups  # noqa: E402

CONFIG_DIR = os.path.join(HERE, '..', 'hardware_configs')
MAX_DRIFT = 30.0        # counts: a press whose empty readings before/after differ more is left out
LAMBDA = 0.1            # ridge strength (chosen by leave-one-point-out on coinA_tweezers)
G_TO_N = 9.80665e-3


def load_presses(names, max_drift):
    rows = []
    for n in names:
        s = json.load(open(os.path.join(SESSION_DIR, f'{n}.json')))
        for r in s['presses']:
            r = dict(r, session=n, grams=s['grams'])
            r['used'] = r['drift'] <= max_drift and r['drift'] <= 0.2 * abs(sum(r['change']))
            rows.append(r)
    return rows


def group_features(C, groups):
    return np.stack([C[:, g].sum(axis=1) for g in groups], axis=1)


def fit(F, xy, lam=LAMBDA):
    """Weights wF, wX, wY so that  wX.f = x * (wF.f)  and  wY.f = y * (wF.f)  for every press,
    with the mean push (wF.f) fixed at 1. Least squares with a ridge, solved in one step."""
    n, p = F.shape
    sc = np.abs(F).mean()
    A = np.zeros((2 * n, 3 * p))
    A[:n, :p], A[:n, p:2 * p] = -xy[:, :1] * F / sc, F / sc
    A[n:, :p], A[n:, 2 * p:] = -xy[:, 1:] * F / sc, F / sc
    c = np.zeros(3 * p); c[:p] = F.mean(axis=0) / sc
    M = A.T @ A + lam * np.eye(3 * p)
    K = np.block([[2 * M, c[:, None]], [c[None, :], np.zeros((1, 1))]])
    th = np.linalg.solve(K, np.r_[np.zeros(3 * p), 1.0])[:3 * p] / sc
    return th[:p], th[p:2 * p], th[2 * p:]


def predict(w, F):
    wF, wX, wY = w
    push = F @ wF
    return push, np.stack([F @ wX / push, F @ wY / push], axis=1)


def cft24_points(C):
    """Press points from the generic CFT24 model, for comparison."""
    try:
        from coinft_axis_check import load_model
        pred, _ = load_model('CFT24')
    except Exception:
        return None
    z = pred(np.zeros(12, np.float32))
    ft = np.array([pred(c.astype(np.float32)) - z for c in C])
    return np.stack([-ft[:, 4] / ft[:, 2], ft[:, 3] / ft[:, 2]], axis=1) * 1000


def main():
    ap = argparse.ArgumentParser(description="Fit this coin's press model from grid sessions.")
    ap.add_argument('sessions', nargs='+', help="Grid session name(s) in data/grid_sessions/")
    ap.add_argument('--name', required=True, help="Model name, e.g. coinA -> hardware_configs/coinA_linear.json")
    ap.add_argument('--scale-session', help="A known-weight grid session (--grams) to set newtons")
    ap.add_argument('--max-drift', type=float, default=MAX_DRIFT, help=f"Leave out presses drifting more (default {MAX_DRIFT:g} counts)")
    ap.add_argument('--lam', type=float, default=LAMBDA, help=f"Ridge strength (default {LAMBDA:g})")
    args = ap.parse_args()

    rows = load_presses(args.sessions, args.max_drift)
    used = [r for r in rows if r['used']]
    print(f"{len(used)} of {len(rows)} presses used ({len(rows) - len(used)} left out for drift > {args.max_drift:g} counts)")
    C = np.array([r['change'] for r in used], float)
    XY = np.array([[r['x_mm'], r['y_mm']] for r in used])
    ids = np.array([f"{r['x_mm']:+.1f},{r['y_mm']:+.1f}" for r in used])
    groups, _ = channel_groups(C)
    groups.sort(key=lambda g: g[0])
    print("Channel groups: " + ' '.join('{' + ', '.join(str(c + 1) for c in g) + '}' for g in groups))
    F = group_features(C, groups)

    # Honest test: each point predicted by a model that never saw it
    print("\nPress point, each point predicted WITHOUT its own presses (mm):")
    print(f" {'true x, y':>13}   {'predicted':>13}   error")
    errs = []
    for u in dict.fromkeys(ids):
        te = ids == u
        _, xy = predict(fit(F[~te], XY[~te], args.lam), F[te])
        e = np.hypot(*(xy - XY[te]).T)
        errs += list(e)
        m = xy.mean(axis=0)
        print(f" ({XY[te][0, 0]:+5.1f},{XY[te][0, 1]:+5.1f})   ({m[0]:+5.1f},{m[1]:+5.1f})   "
              + ' '.join(f'{v:.1f}' for v in e))
    errs = np.array(errs)
    base = cft24_points(C)
    print(f"\nThis model:    median {np.median(errs):.1f} mm, 90% of presses within {np.percentile(errs, 90):.1f} mm")
    if base is not None:
        eb = np.hypot(*(base - XY).T)
        print(f"Generic CFT24: median {np.median(eb):.1f} mm, 90% within {np.percentile(eb, 90):.1f} mm  (same presses)")

    wF, wX, wY = fit(F, XY, args.lam)
    push, _ = predict((wF, wX, wY), F)
    if (push <= 0).any():
        print(f"WARNING: {int((push <= 0).sum())} presses come out as a pull - the fit is not trustworthy.")

    # Force scale
    scale, unit = 1.0, 'relative (1.0 = an average press of the session)'
    if args.scale_session:
        srows = [r for r in load_presses([args.scale_session], args.max_drift) if r['used']]
        if not srows or srows[0]['grams'] is None:
            sys.exit(f"--scale-session {args.scale_session} has no usable known-weight presses.")
        sp = group_features(np.array([r['change'] for r in srows], float), groups) @ wF
        scale = srows[0]['grams'] * G_TO_N / float(np.median(sp))
        unit = f"newtons (from {len(srows)} presses of {srows[0]['grams']:g} g, session {args.scale_session})"
        print(f"Force scale: {scale:.4f} N per unit, from {args.scale_session}")

    # 12-channel weights (each channel gets its group's weight) -> rows Fx Fy Fz Mx My Mz
    def per_channel(wg):
        w = np.zeros(12)
        for g, v in zip(groups, wg):
            w[g] = v
        return w
    W = np.zeros((6, 12))
    W[2] = -scale * per_channel(wF)                   # Fz = -push (pressing down is negative)
    W[3] = -scale * per_channel(wY) * 1e-3            # Mx = -push * y   (N m)
    W[4] = scale * per_channel(wX) * 1e-3             # My =  push * x
    out = {
        'kind': 'linear',
        'description': f"{args.name}: fitted from grid presses ({', '.join(args.sessions)})",
        'W': np.round(W, 10).tolist(),
        'calibrated': ['Fz', 'Mx', 'My'],
        'not_calibrated': ['Fx', 'Fy', 'Mz'],
        'force_unit': unit,
        'force_is_newtons': args.scale_session is not None,
        'groups': [[c + 1 for c in g] for g in groups],
        'test_press_point_error_mm': {'median': round(float(np.median(errs)), 2),
                                      'p90': round(float(np.percentile(errs, 90)), 2)},
        'presses_used': len(used), 'max_drift': args.max_drift, 'lambda': args.lam,
        'made': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    path = os.path.join(CONFIG_DIR, f'{args.name}_linear.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(f"\nSaved {os.path.relpath(path)}")
    print(f"Run:  ./run.sh visualization/coinft_arrows.py --model {args.name} --press-point")


if __name__ == '__main__':
    main()

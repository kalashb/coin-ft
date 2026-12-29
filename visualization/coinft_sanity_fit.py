#!/usr/bin/env python3
"""
Filename: coinft_sanity_fit.py
Description: Sanity check -> arrow view. Fits a full model for coinft_arrows.py from a sanity session
             (coinft_sanity.py) plus the tweezer grid session, and tests it on loads it never saw.

Where each part of the model comes from
  Push (Fz)       the tweezer grid's push model (coinft_grid_fit.py), put into NEWTONS by the sanity
                  run's known-weight presses (and pulls, if a weight was hung for them).
  Press point     the tweezer grid (press point within ~0.7 mm on unseen points).
  (Mx, My)
  Shear (Fx, Fy)  the sanity shear loads, all 12 channels. NEWTONS if every shear load used a hung
                  weight; otherwise RELATIVE: 1.0 = a firm hand shear (light counted as 0.5).
  Twist (Mz)      the sanity twist loads, all 12 channels. RELATIVE: 1.0 = a firm twist.
  Everything else in the data is told "this is not shear / not twist", so a press does not show up as
  shear or twist, and so on.

Pull
  A pull by hand has an unknown size, so it is not used to fit; it is TESTED: a straight pull should
  read as a positive Fz (the opposite of a press). Pulls done with a hung weight are fitted in newtons.

The test (printed, and saved in the model file)
  Every sanity load is predicted by a model fitted without it. The table shows what each load type reads
  on Fx, Fy, Fz and Mz: each row should light up on its own axis only.

Usage:
  ./run.sh visualization/coinft_sanity_fit.py coinA_sanity --name coinA_full
  ./run.sh visualization/coinft_arrows.py --model coinA_full --press-point
Writes hardware_configs/<name>_linear.json (the older coinA model is left as it is).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_grid_fit import (CONFIG_DIR, G_TO_N, LAMBDA, MAX_DRIFT, fit, group_features,  # noqa: E402
                             load_presses, predict)
from coinft_grid_html import channel_groups  # noqa: E402

SANITY_DIR = os.path.join(HERE, '..', 'data', 'sanity')
HAND = {'light': 0.5, 'firm': 1.0}
AXES = ['Fx', 'Fy', 'Fz', 'Mz']


def ridge(X, y, lam=LAMBDA):
    sc = np.abs(X).mean()
    Z = X / sc
    return np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ y) / sc


def load_sanity(name, max_drift):
    s = json.load(open(os.path.join(SANITY_DIR, f'{name}.json')))
    rows = [r for r in s['loads'] if r['drift'] <= max_drift and not r.get('flagged')]   # flagged = bad tries
    return s, rows, len(s['loads']) - len(rows)


def size_of(r, unit_is_n):
    """How big a load was: newtons for a weight, else 1.0 firm / 0.5 light (or grams relative)."""
    if r.get('grams'):
        return r['grams'] * G_TO_N if unit_is_n else r['grams']
    return HAND.get(r['level'], 1.0)


def grid_point_test(grid_name):
    """The press-point test saved by coinft_grid_fit.py for a model fitted on this grid session, if any."""
    for f in sorted(os.listdir(CONFIG_DIR)):
        if f.endswith('_linear.json'):
            m = json.load(open(os.path.join(CONFIG_DIR, f)))
            if grid_name in m.get('description', '') and m.get('test_press_point_error_mm'):
                return m['test_press_point_error_mm']
    return None


def main():
    ap = argparse.ArgumentParser(description="Fit the arrow view's model from a sanity session.")
    ap.add_argument('sanity', help="Sanity session name in data/sanity/ (the full run, not --quick, is best)")
    ap.add_argument('--grid', default='coinA_tweezers', help="Tweezer grid session for the press point")
    ap.add_argument('--name', required=True, help="Model name -> hardware_configs/<name>_linear.json")
    ap.add_argument('--max-drift', type=float, default=MAX_DRIFT)
    args = ap.parse_args()

    sess, S, dropped = load_sanity(args.sanity, args.max_drift)
    print(f"Sanity session {args.sanity}: {len(S)} loads used ({dropped} left out for drift > {args.max_drift:g})"
          + ("   NOTE: a --quick session (1 repeat) - fine for a try, too thin to trust" if sess.get('quick') else ""))
    kinds = lambda pre: [r for r in S if r['key'].startswith(pre)]
    if not kinds('press') or not any(r.get('grams') for r in kinds('press')):
        sys.exit("The sanity session needs presses with known weights (they set the newtons).")

    # ---------- push and press point: grid model, scaled to newtons ----------
    grid = [r for r in load_presses([args.grid], args.max_drift) if r['used']]
    Cg = np.array([r['change'] for r in grid], float)
    XYg = np.array([[r['x_mm'], r['y_mm']] for r in grid])
    groups, _ = channel_groups(Cg)
    groups.sort(key=lambda g: g[0])
    wF, wX, wY = fit(group_features(Cg, groups), XYg)
    push = lambda C: group_features(np.atleast_2d(np.asarray(C, float)), groups) @ wF
    # known-force rows: press with weight (push = +F), pull with weight (push = -F)
    known = [(r, (1 if r['key'] == 'press' else -1) * r['grams'] * G_TO_N) for r in S
             if r.get('grams') and r['key'] in ('press', 'pull')]
    p = np.array([push(r['change'])[0] for r, _ in known])
    F = np.array([f for _, f in known])
    scale = float(p @ F / (p @ p))
    held_fz = [(r, -(F[i]) , -scale_wo * p[i]) for i, (r, _) in enumerate(known)
               for scale_wo in [float(np.delete(p, i) @ np.delete(F, i) / max(np.delete(p, i) @ np.delete(p, i), 1e-12))]]
    print(f"\nPush scale: {scale:.4f} N per grid unit, from {len(known)} known-weight loads.")
    print("  Each weight predicted without itself:  " +
          ', '.join(f"{r['key']} {r['grams']:g} g -> Fz {pred:+.2f} N (true {true:+.2f})" for r, true, pred in held_fz))

    row_of = {id(r): i for i, r in enumerate(S)}
    held_scale = {row_of[id(r)]: pr for r, _, pr in held_fz}

    # ---------- shear and twist: 12-channel fits ----------
    shear_rows = kinds('shear')
    shear_n = bool(shear_rows) and all(r.get('grams') for r in shear_rows)
    twist_rows = kinds('twist')
    X = np.array([r['change'] for r in S] + [r['change'] for r in grid], float)
    n_s = len(S)

    def targets(axis):
        y = np.zeros(len(X))
        for i, r in enumerate(S):
            k = r['key']
            if axis == 'Fx' and k in ('shear_px', 'shear_nx'):
                y[i] = (1 if k == 'shear_px' else -1) * size_of(r, shear_n)
            if axis == 'Fy' and k in ('shear_py', 'shear_ny'):
                y[i] = (1 if k == 'shear_py' else -1) * size_of(r, shear_n)
            if axis == 'Mz' and k in ('twist_ccw', 'twist_cw'):
                y[i] = (1 if k == 'twist_ccw' else -1) * size_of(r, False)
        return y

    fitted = {}
    for axis in ('Fx', 'Fy', 'Mz'):
        if axis == 'Mz' and not twist_rows or axis != 'Mz' and not shear_rows:
            continue
        fitted[axis] = targets(axis)

    W = {a: ridge(X, y) for a, y in fitted.items()}

    # ---------- held-out test: every sanity load predicted without itself ----------
    pred = np.zeros((n_s, 4))
    for i in range(n_s):
        keep = np.ones(len(X), bool); keep[i] = False
        row = X[i]
        for j, a in enumerate(AXES):
            if a == 'Fz':          # weight loads: the scale fitted without this load
                pred[i, j] = held_scale[i] if i in held_scale else -scale * push(row)[0]
            elif a in fitted:
                pred[i, j] = row @ ridge(X[keep], fitted[a][keep])
    units = {'Fx': 'N' if shear_n else 'sh', 'Fy': 'N' if shear_n else 'sh', 'Fz': 'N', 'Mz': 'tw'}
    order = ['press', 'pull', 'twist_ccw', 'twist_cw', 'shear_px', 'shear_nx', 'shear_py', 'shear_ny']
    own = {'press': ('Fz', -1), 'pull': ('Fz', +1), 'twist_ccw': ('Mz', +1), 'twist_cw': ('Mz', -1),
           'shear_px': ('Fx', +1), 'shear_nx': ('Fx', -1), 'shear_py': ('Fy', +1), 'shear_ny': ('Fy', -1)}
    print("\nEach load predicted by a model that never saw it (mean of repeats). Its own axis is marked *;")
    print("the other axes should stay near 0. Units: " + ', '.join(f'{a} {u}' for a, u in units.items())
          + "  (sh / tw: 1.0 = a firm hand load)")
    print(f"  {'load':11} {'n':>2} " + ' '.join(f'{a:>8}' for a in AXES) + "   own axis right way")
    table, right_all = {}, []
    for k in order:
        idx = [i for i, r in enumerate(S) if r['key'] == k]
        if not idx:
            continue
        m = pred[idx].mean(axis=0)
        ax, sign = own[k]
        j = AXES.index(ax)
        right = int(sum(np.sign(pred[i, j]) == sign for i in idx))
        right_all.append((right, len(idx)))
        table[k] = {'n': len(idx), 'mean': np.round(m, 3).tolist(), 'own_axis': ax, 'right_way': f'{right}/{len(idx)}'}
        cells = ' '.join((f'{v:+7.2f}*' if a == ax else f'{v:+8.2f}') for a, v in zip(AXES, m))
        flag = '' if right == len(idx) else '   <- check'
        if k == 'pull' and not any(S[i].get('grams') for i in idx):
            flag += '   (by hand: tested only, not fitted)'
        print(f"  {k:11} {len(idx):>2} {cells}   {right}/{len(idx)}{flag}")

    # ---------- the model file ----------
    def per_channel(wg):
        w = np.zeros(12)
        for g, v in zip(groups, wg):
            w[g] = v
        return w
    M = np.zeros((6, 12))
    if 'Fx' in W: M[0] = W['Fx']
    if 'Fy' in W: M[1] = W['Fy']
    M[2] = -scale * per_channel(wF)
    M[3] = -scale * per_channel(wY) * 1e-3
    M[4] = scale * per_channel(wX) * 1e-3
    if 'Mz' in W: M[5] = W['Mz']
    calibrated = ['Fz', 'Mx', 'My'] + [a for a in ('Fx', 'Fy', 'Mz') if a in W]
    out = {
        'kind': 'linear',
        'description': f"{args.name}: sanity session {args.sanity} + grid {args.grid}",
        'W': np.round(M, 10).tolist(),
        'calibrated': calibrated,
        'not_calibrated': [a for a in ('Fx', 'Fy', 'Mz') if a not in W],
        'force_is_newtons': True,
        'force_unit': 'newtons (push from known weights)',
        'shear_unit': None if shear_n else 'relative (1.0 = a firm hand shear)',
        'mz_unit': 'relative (1.0 = a firm hand twist)' if 'Mz' in W else None,
        'units': units,
        'test_held_out': table,
        'test_push_weights': [{'load': r['key'], 'grams': r['grams'], 'true_Fz': round(float(t), 3),
                               'pred_Fz': round(float(pr), 3)} for r, t, pr in held_fz],
        'test_press_point_error_mm': grid_point_test(args.grid),
        'sanity_session': args.sanity, 'grid_session': args.grid, 'quick_session': bool(sess.get('quick')),
        'made': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    path = os.path.join(CONFIG_DIR, f'{args.name}_linear.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(f"\nSaved {os.path.relpath(path)}")
    print(f"Run:  ./run.sh visualization/coinft_arrows.py --model {args.name} --press-point")


if __name__ == '__main__':
    main()

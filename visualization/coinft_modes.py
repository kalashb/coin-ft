#!/usr/bin/env python3
"""
Filename: coinft_modes.py
Description: Names the load on a CoinFT live (press, pull, twist, shear) by matching its 12 channels
             against that coin's own patterns, recorded in a sanity check (coinft_sanity.py).

How it decides (each call, on the zeroed channels averaged over ~0.2 s)
  A press anywhere on the coin is a mix of three patterns: a straight press (from the sanity check's
  centre presses) and two tilts (from presses off the centre: a grid session, --grid). On coin A
  those three cover 94% of every grid press, so:
  1 No load       the change is under ON_X_NOISE times the noise.
  2 Twist / shear more than LEFTOVER_MIN of the change is NOT explained by pressing anywhere. The
                  leftover is matched against the twist / shear recordings (with their own press part
                  taken out the same way); a match of MATCH_MIN names it, otherwise "LOAD (unclear)".
  3 Press / pull  otherwise it is pressing or pulling: the sign of the straight-press part decides
                  (channels up = press, down = pull). No pull recording is needed for this. A large
                  tilt part adds "off-centre"; too little straight part reads "TILT". A pull needs
                  a clearer dip (PULL_MIN) than a press, since pressing near an edge lifts the far side.
  With the coin's full model (coinft_sanity_fit.py, --model), its twist and shear outputs have the last
  word when the patterns did not name a twist / shear themselves: |Mz| >= TWIST_ON names a twist,
  shear >= SHEAR_ON names a shear in the model's direction (not for a pull). On coin A no grid press reached either (max 0.12 tw, 0.14 sh), while 5/5 twists and 7/9
  shears did. The model got every shear direction right even where the patterns said "press", since
  hand shears are mostly pressing.
  The patterns are only as good as the recordings: a mode done once, or done differently each time,
  gives a poor pattern. Run the full sanity check (3 repeats) for a coin before trusting its labels.

Usage:
  ./run.sh visualization/coinft_modes.py coinA_sanity            # check: label every saved load
  ./run.sh visualization/coinft_modes.py coinA_sanity --grid coinA_tweezers --twist coinA_twist --model coinA_full
  In the arrow view:  ./run.sh visualization/coinft_arrows.py --model coinA_full --modes coinA_sanity
"""

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SANITY_DIR = os.path.join(HERE, '..', 'data', 'sanity')
GRID_DIR = os.path.join(HERE, '..', 'data', 'grid_sessions')

ON_X_NOISE = 5.0      # change (length of the 12-channel vector) must exceed this many noise lengths
LEFTOVER_MIN = 0.35   # share of the change not explained by pressing anywhere, to call it twist / shear
MATCH_MIN = 0.60      # cosine match (60%) needed to name a twist / shear
TILT_OFF_CENTRE = 0.6 # tilt share above which a press / pull is called off-centre
STRAIGHT_MIN = 0.25   # straight-press share below which it is only a tilt (press or pull can't be told)
TWIST_ON = 0.35       # full model: |Mz| in tw (1 = firm twist) that names a twist
SHEAR_ON = 0.15       # full model: shear in sh (1 = firm shear) that names a shear
PULL_MIN = 0.45       # a pull needs a clearer dip: pressing near an edge lifts the far side, which dips too

ORDER = ['press', 'pull', 'twist_ccw', 'twist_cw', 'shear_px', 'shear_nx', 'shear_py', 'shear_ny']
LABELS = {'press': 'PRESS', 'pull': 'PULL', 'twist_ccw': 'TWIST CCW', 'twist_cw': 'TWIST CW',
          'shear_px': 'SHEAR +x', 'shear_nx': 'SHEAR -x', 'shear_py': 'SHEAR +y', 'shear_ny': 'SHEAR -y',
          'tilt': 'TILT', 'unclear': 'LOAD (unclear)'}
SIDE_MODES = ['twist_ccw', 'twist_cw', 'shear_px', 'shear_nx', 'shear_py', 'shear_ny']


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


class ModeDetector:
    def __init__(self, loads, press_family=None, source=''):
        """loads: list of {'key', 'change' (12), 'noise' (12)} as saved by coinft_sanity.py.
        press_family: change vectors of presses at many points (grid session), for the two tilts."""
        self.source = source
        self.skipped = sum(1 for r in loads if r.get('flagged'))
        loads = [r for r in loads if not r.get('flagged')]    # bad tries kept for the record, not learnt from
        by = {}
        for r in loads:
            by.setdefault(r['key'], []).append(np.asarray(r['change'], float))
        if 'press' not in by:
            raise ValueError(f"{source}: no press loads, so press and pull can't be told apart")
        self.counts = {k: len(v) for k, v in by.items()}
        self.p_hat = unit(np.mean([unit(v) for v in by['press']], axis=0))
        # Tilts: what presses off the centre add to the straight press
        self.tilts = np.zeros((0, 12))
        if press_family is not None and len(press_family) >= 3:
            F = np.array([unit(v) for v in press_family])
            F = F - np.outer(F @ self.p_hat, self.p_hat)
            self.tilts = np.linalg.svd(F, full_matrices=False)[2][:2]
        self.B = np.vstack([self.p_hat, self.tilts])          # press anywhere = mix of these rows
        self.side = {k: unit(np.mean([unit(self.leftover(v)) for v in V], axis=0))
                     for k, V in by.items() if k in SIDE_MODES}
        # noise: the steadiest loads (hand loads shake, which would set the bar too high)
        noise = np.asarray([r['noise'] for r in loads if r.get('noise') is not None], float)
        self.noise = noise.min(axis=0) if len(noise) else np.full(12, 3.0)
        self.min_size = ON_X_NOISE * float(np.linalg.norm(self.noise))
        self.missing = [k for k in ORDER if k not in by and k != 'pull']

    @classmethod
    def from_session(cls, name, grid=None):
        sess = json.load(open(os.path.join(SANITY_DIR, f'{name}.json')))
        fam = None
        if grid:
            g = json.load(open(os.path.join(GRID_DIR, f'{grid}.json')))
            fam = [p['change'] for p in g['presses']]
        return cls(sess['loads'], press_family=fam, source=name + (f' + {grid}' if grid else ''))

    def leftover(self, v):
        v = np.asarray(v, float)
        return v - self.B.T @ (self.B @ v)

    def classify(self, d):
        """-> (key or None, label, match 0..1, details {straight, tilt, leftover} as shares of the change)."""
        d = np.asarray(d, float)
        size = float(np.linalg.norm(d))
        if size < self.min_size:
            return None, 'no load', 0.0, {}
        straight = float(d @ self.p_hat) / size
        tilt = float(np.linalg.norm(self.tilts @ d)) / size if len(self.tilts) else 0.0
        r = self.leftover(d)
        left = float(np.linalg.norm(r)) / size
        info = {'straight': straight, 'tilt': tilt, 'leftover': left}
        if left >= LEFTOVER_MIN and self.side:
            ru = unit(r)
            sc = {k: float(ru @ t) for k, t in self.side.items()}
            best = max(sc, key=sc.get)
            info['scores'] = sc
            if sc[best] >= MATCH_MIN:
                return best, LABELS[best], sc[best], info
            return 'unclear', LABELS['unclear'], sc[best], info
        if -PULL_MIN < straight < STRAIGHT_MIN:
            return 'tilt', LABELS['tilt'], 1 - left, info
        key = 'press' if straight > 0 else 'pull'
        label = LABELS[key] + (' (off-centre)' if tilt > TILT_OFF_CENTRE else '')
        return key, label, 1 - left, info


def with_model(result, ft):
    """Combines a classify() result with the coin's full model output ft (Fx Fy in sh, Mz in tw)."""
    key, label, m, info = result
    if key is None or ft is None or key in SIDE_MODES:   # the patterns already named a twist / shear
        return result
    fx, fy, mz = float(ft[0]), float(ft[1]), float(ft[5])
    sh = float(np.hypot(fx, fy))
    if abs(mz) >= TWIST_ON and abs(mz) / TWIST_ON >= sh / SHEAR_ON:
        k = 'twist_ccw' if mz > 0 else 'twist_cw'
        return k, LABELS[k], min(1.0, abs(mz)), dict(info, by='model')
    if sh >= SHEAR_ON and key != 'pull':
        k = (('shear_px' if fx > 0 else 'shear_nx') if abs(fx) >= abs(fy) else
             ('shear_py' if fy > 0 else 'shear_ny'))
        return k, LABELS[k], min(1.0, sh), dict(info, by='model')
    return result


def load_full_model(name):
    """W (6 x 12) of a full model from coinft_sanity_fit.py, or None if it isn't one."""
    path = os.path.join(HERE, '..', 'hardware_configs', f'{name}_linear.json')
    if not os.path.exists(path):
        return None
    info = json.load(open(path))
    return np.array(info['W']) if info.get('sanity_session') else None


# =========================
# Offline check
# =========================
def check(det, items, title, W=None):
    """items: list of (expected key, change). Prints each verdict and a tally."""
    print(f"\n{title}")
    ok = 0
    for want, v in items:
        res = det.classify(v)
        if W is not None:
            res = with_model(res, W @ np.asarray(v, float))
        key, label, m, _ = res
        hit = key == want
        ok += hit
        print(f"  {LABELS.get(want, want):10s} -> {label:15s} {m * 100:4.0f}%  {'ok' if hit else 'WRONG'}")
    print(f"  {ok}/{len(items)} right")
    return ok, len(items)


def main():
    ap = argparse.ArgumentParser(description="Check the live load names on saved loads.")
    ap.add_argument('session', help="Sanity session in data/sanity/ that supplies the patterns")
    ap.add_argument('--grid', help="Grid session (presses at many points): gives the tilts, and every one should read PRESS")
    ap.add_argument('--twist', help="Twist grid session: should read TWIST CCW / CW")
    ap.add_argument('--model', help="Full model (e.g. coinA_full) whose twist and shear also name the load")
    args = ap.parse_args()
    W = load_full_model(args.model) if args.model else None
    if args.model and W is None:
        print(f"{args.model} is not a full model from coinft_sanity_fit.py - patterns only.")
    det = ModeDetector.from_session(args.session, args.grid)
    if not len(det.tilts):
        print("No --grid: off-centre presses can't be recognised and may read as twist / shear.")
    print(f"Patterns from {args.session}: " + ', '.join(f"{k} x{n}" for k, n in det.counts.items()))
    if det.skipped:
        print(f"  {det.skipped} flagged load(s) left out")
    if det.missing:
        print(f"  not recorded, can't be named: {', '.join(det.missing)}")
    print(f"  no-load bar: change length {det.min_size:.0f} counts")
    if any(n < 2 for n in det.counts.values()):
        print("  one recording per mode: the self-check below is only a sanity test of the code, not of the coin")
    sess = json.load(open(os.path.join(SANITY_DIR, f'{args.session}.json')))
    check(det, [(r['key'], r['change']) for r in sess['loads'] if not r.get('flagged')],
          f"Saved loads of {args.session}" + (" (the model saw these - see sanity_fit for its held-out test)" if W is not None else ""), W)
    if args.grid:
        g = json.load(open(os.path.join(GRID_DIR, f'{args.grid}.json')))
        check(det, [('press', p['change']) for p in g['presses']], f"Grid presses {args.grid} (all PRESS)", W)
    if args.twist:
        g = json.load(open(os.path.join(GRID_DIR, f'{args.twist}.json')))
        check(det, [(p['id'], p['change']) for p in g['presses']], f"Twists {args.twist}", W)


if __name__ == '__main__':
    main()

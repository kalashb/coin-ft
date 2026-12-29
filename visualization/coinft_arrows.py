#!/usr/bin/env python3
"""
Filename: coinft_arrows.py
Description: Live 3D arrow view of one CoinFT: force, shear and twist drawn on a model of the coin.
             Plan: docs/arrow_view_plan.html

What is drawn (forces are the force APPLIED to the coin)
  red / green / blue   Fx, Fy, Fz from the centre of the coin. Pressing down = blue arrow pointing down.
  dark blue / teal     the total force: Fx, Fy and Fz combined into one 3D arrow. A push comes down onto
                       the face (dark blue, triangle pointing down, PUSH); a pull goes up from it (teal,
                       triangle pointing up, PULL). Square-root length, so light touches still show.
  purple               shear: Fx and Fy combined, lying flat on the top of the coin.
  orange curved        twist about each axis (Mz about the centre; Mx, My = tilts), right-hand rule.
                       The arc sweeps further as the torque grows.

Where the numbers come from
  12 raw counts -> minus the hands-off zero -> calibration model -> Fx Fy Fz (N), Mx My Mz (N m).
  --model picks hardware_configs/<model>_MLP.onnx + <model>_norm.json. The default CFT24 model was
  made for the lab's CFT24 coin, not ours: arrows then show rough direction only, and the window
  says UNCALIBRATED. A coin's own model (trained against the Bota Mini) plugs in with --model.

Where the press is (--press-point)
  A press off the centre also tilts the coin, so the press point can be worked out from the torques:
  x = -My / Fz, y = Mx / Fz (force applied on the top face). With --press-point the total and shear
  arrows start there and a dot marks it. This needs a correct calibration: with the generic CFT24
  model it lands in the wrong place, so it is off by default and the arrows start at the centre.

Demo (--coin NAME): everything for one coin in one go
  model NAME_full (coinft_sanity_fit.py), load names from the sanity check NAME_sanity, presses off the
  centre from the grid session NAME_tweezers (if there is one), press point on, Yi's back end.
  The right-hand panel lists the paper's detection modes (press, pull, twist both ways, shear x and y)
  and lights up the one the coin sees. Power the coin 2+ minutes before starting (start-up drift).

Back end (--backend, default yi; ours if Yi's TacFT checkout is missing)
  ours  our reader (coinft_axis_check): waits 1000 samples, zeroes over 2 s, tracks slow drift while
        every channel is small and steady.
  yi    Yi's TacFT code, imported unchanged (coinft_yi.py): his wait, zero and drift tracking. With
        --model CFT24 the force is his CFT24 output; with our coin's model, it is our model on his
        zeroed channels, and his CFT24 numbers are shown small underneath for comparison.

Load name (--modes <sanity session>)
  A big label names the load live (PRESS, PULL, TWIST CW, SHEAR +x ...) by matching the 12 channels
  against that coin's sanity-check recordings (coinft_modes.py). Add --modes-grid <grid session> so
  presses off the centre are recognised as presses (otherwise they may read as twist or shear).

Keys in the window: r = start / stop recording, z = re-zero (hands off first), q = quit.

Recording (r)
  Each recording is saved to data/recordings/<date>_<time>_<label>_<n>.csv, one row per packet:
  time (s), the 12 raw counts, their change from the zero, and Fx Fy Fz Mx My Mz from the model.
  Say what you did in --label (e.g. --label press_centre); the number counts up within a session.

Usage:
  ./run.sh visualization/coinft_arrows.py
  ./run.sh visualization/coinft_arrows.py --fake                 # no hardware, made-up loads
  ./run.sh visualization/coinft_arrows.py --force-range 5 --torque-range 0.05
  ./run.sh visualization/coinft_arrows.py --model coinA --press-point   # coin A's own fit (coinft_grid_fit.py)
  ./run.sh visualization/coinft_arrows.py --label shear_x
  ./run.sh visualization/coinft_arrows.py --coin coinA                      # the demo for coin A
  ./run.sh visualization/coinft_arrows.py --coin coinA --fake               # same window, made-up loads
  ./run.sh visualization/coinft_arrows.py --backend yi                      # Yi's code end to end
  ./run.sh visualization/coinft_arrows.py --model coinA_full --modes coinA_sanity --modes-grid coinA_tweezers
  ./run.sh visualization/coinft_arrows.py --fake --modes coinA_quick --modes-grid coinA_tweezers
"""

import argparse
import json
import os
import sys
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coinft_axis_check import DEFAULT_SENSOR, CoinFT, banner, find_port, load_model  # noqa: E402

REC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'recordings')

SMOOTH_SECONDS = 0.2
COIN_R = 1.0                 # the coin is drawn with radius 1; arrows are scaled to it
COIN_RADIUS_M = 0.010        # the real coin's sensing radius (20 mm across)
MIN_FZ_FOR_POINT = 0.3       # N; below this much push the press point is just noise
MIN_SHEAR_FOR_ANGLE = 0.2    # N; below this the shear's direction is just noise, so it isn't shown
COIN_H = 0.15                # drawn thickness
FULL_ARROW = 1.6             # a force equal to --force-range draws an arrow this long
MAX_SWEEP_DEG = 300          # a torque equal to --torque-range sweeps this far round
MIN_SWEEP_DEG = 20           # smaller twists are not drawn (noise would make arcs flicker)
PUSH_COLOR = '#0b4f8a'        # the total-force arrow when pressing
PULL_COLOR = '#0a8f8f'        # ... and when pulling apart
COLORS = {'Fx': '#c1121f', 'Fy': '#1d7a3a', 'Fz': '#0b4f8a', 'shear': '#6a2c91', 'M': '#d96c00',
          'F': '#10131a'}
NAMES = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
UNITS = ['N', 'N', 'N', 'N·m', 'N·m', 'N·m']


# =========================
# Data
# =========================
def recent_ft(sensor, seconds):
    """Mean of the 6 values over the last `seconds` (zeros if nothing yet)."""
    with sensor.lock:
        rows = list(sensor.history)
    if not rows:
        return np.zeros(6)
    t_end = rows[-1][0]
    return np.mean([r[1] for r in rows if r[0] >= t_end - seconds], axis=0)


def recent_delta(sensor, seconds):
    """Mean zeroed channels over the last `seconds`, or None if the sensor gives none."""
    with sensor.lock:
        rows = list(sensor.history)
    rows = [r for r in rows if r[2] is not None]
    if not rows:
        return None
    t_end = rows[-1][0]
    return np.mean([r[2] for r in rows if r[0] >= t_end - seconds], axis=0)


def rezero(sensor, seconds=0.5):
    """Folds the current reading into the zero (call with hands off)."""
    if hasattr(sensor, 'retare'):           # Yi's back end: his code zeroes again
        sensor.retare()
        return
    with sensor.lock:
        rows = list(sensor.history)
    if rows:
        t_end = rows[-1][0]
        sensor.offset = sensor.offset + np.mean([r[2] for r in rows if r[0] >= t_end - seconds], axis=0)
        with sensor.lock:
            sensor.history.clear()
            sensor._recent.clear()          # zero tracking restarts from the new zero


def open_sensor(port, model, auto_port, backend='ours', tacft=None):
    if backend == 'yi':
        from coinft_yi import YiCoinFT
        predict = None if model == DEFAULT_SENSOR else load_model(model)[0]
        sensor = YiCoinFT(port, predict, auto_port=auto_port, tacft=tacft)
    else:
        predict, path = load_model(model)
        sensor = CoinFT(port, predict, auto_port=auto_port, track_zero=True)
    sensor.start()
    banner("HANDS OFF - zeroing the CoinFT. Do not touch it.")
    t0 = time.time()
    while sensor.zero_progress() < 1.0:
        if time.time() - t0 > 5.0 and sensor.count == 0:
            sensor.stop()
            sys.exit("No data packets from the CoinFT after 5 s (the port opened, but nothing valid is streaming).\n"
                     "Check: board powered? shield wire on SHD? Try: ./run.sh visualization/coinft_link_check.py")
        time.sleep(0.05)
    sensor.finish_zero()
    return sensor


class FakeSensor:
    """Made-up loads that cycle through press, pull, shear and twist."""

    def __init__(self, fr, tr, detector=None, predict=None):
        self.det = detector
        self.predict = predict          # with a coin model: arrows come from the same made-up channels
        self.lock = threading.Lock()
        self.history = deque(maxlen=2000)
        self.connected = True
        self.running = True
        self.record = None
        self.fr, self.tr = fr, tr
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        t0 = time.time()
        rng = np.random.default_rng(0)
        while self.running:
            t = time.time() - t0
            a = 0.6 * t
            fz = -0.8 * self.fr * abs(np.sin(0.4 * t))                 # pressing, harder and softer
            px, py = 0.006 * np.cos(0.25 * t), 0.006 * np.sin(0.25 * t)  # press point circles 6 mm out
            ft = np.array([0.4 * self.fr * np.cos(a), 0.4 * self.fr * np.sin(a), fz,
                           py * fz, -px * fz,                            # tilt from pressing off-centre
                           0.9 * self.tr * np.sin(0.3 * t)])
            ft += rng.normal(0, 0.01, 6) * np.r_[[self.fr] * 3, [self.tr] * 3]
            ch = self._fake_channels(t, rng)
            if self.predict is not None and ch is not None:
                ft = np.asarray(self.predict(ch), float)
            row = (time.time(), ft, ch)
            with self.lock:
                self.history.append(row)
                if self.record is not None:
                    self.record.append(row)
            time.sleep(0.005)

    def _fake_channels(self, t, rng):
        """With --modes: made-up channels cycling through the coin's own patterns (3 s each), so the
        load name can be checked without hardware. Hand twists and shears get some press mixed in."""
        if self.det is None:
            return None
        d = self.det
        cycle = [('rest', np.zeros(12)), ('press', d.p_hat), ('pull', -d.p_hat)]
        if len(d.tilts):
            cycle.append(('press off-centre', 0.6 * d.p_hat + 0.8 * d.tilts[0]))
        if getattr(self, 'real', None):             # the coin's own recordings, as they were done
            cycle += [(k, v / d.min_size / 2.0) for k, v in self.real.items()]
        else:
            cycle += [(k, v + 0.3 * d.p_hat) for k, v in d.side.items()]
        name, vec = cycle[int(t / 3) % len(cycle)]
        self.fake_truth = name
        return (2.0 * d.min_size * vec + rng.normal(0, 1, 12) * d.noise).astype(np.float32)

    def stop(self):
        self.running = False


# =========================
# Drawing
# =========================
class Recorder:
    """Collects the sensor's packets between two presses of r and saves them as a CSV."""

    def __init__(self, sensor, label, info):
        self.sensor, self.label, self.info = sensor, label, info
        self.n = 0
        self.t0 = None
        self.offset = None

    @property
    def on(self):
        return self.t0 is not None

    def start(self):
        self.offset = getattr(self.sensor, 'offset', None)
        with self.sensor.lock:
            self.sensor.record = []
        self.t0 = time.time()
        print(f"\nRECORDING ({self.label}) - press r again to stop.", flush=True)

    def stop(self):
        with self.sensor.lock:
            rows, self.sensor.record = self.sensor.record, None
        secs = time.time() - self.t0
        self.t0 = None
        if not rows:
            print("Nothing recorded (no packets arrived).", flush=True)
            return
        self.n += 1
        os.makedirs(REC_DIR, exist_ok=True)
        name = f"{time.strftime('%Y%m%d_%H%M%S')}_{self.label}_{self.n}.csv"
        path = os.path.join(REC_DIR, name)
        ch = range(1, 13)
        head = (['t_s'] + [f'raw{c}' for c in ch] + [f'change{c}' for c in ch]
                + ['Fx_N', 'Fy_N', 'Fz_N', 'Mx_Nm', 'My_Nm', 'Mz_Nm'])
        t_first = rows[0][0]
        with open(path, 'w') as f:
            for k, v in self.info.items():
                f.write(f"# {k}: {v}\n")
            f.write(','.join(head) + '\n')
            for t, ft, d in rows:
                d = np.full(12, np.nan) if d is None else np.asarray(d)
                raw = d + self.offset if self.offset is not None else np.full(12, np.nan)
                vals = [t - t_first, *raw, *d, *ft]
                f.write(','.join(f'{v:.6g}' for v in vals) + '\n')
        print(f"Saved {len(rows)} samples ({secs:.1f} s) to {os.path.relpath(path)}", flush=True)


def press_point(ft):
    """Where on the top face the force is applied, in coin radii, or None if it can't be told."""
    fz = ft[2]
    if abs(fz) < MIN_FZ_FOR_POINT:
        return None
    x, y = -ft[4] / fz / COIN_RADIUS_M, ft[3] / fz / COIN_RADIUS_M
    if np.hypot(x, y) > 1.1 * COIN_R:      # off the coin: the estimate is not believable
        return None
    return np.array([x, y, 0.0])


def axis_frame(axis):
    """Two unit vectors spanning the plane perpendicular to `axis` (right-handed: u x v = axis)."""
    axis = np.asarray(axis, float)
    u = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    u = u - axis * (u @ axis); u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def twist_arc(axis, centre, radius, torque, trange, start_deg=0.0):
    """Points of an arc about `axis` sweeping in the torque's direction, and its end tangent."""
    sweep = np.radians(MAX_SWEEP_DEG * min(abs(torque) / trange, 1.0)) * np.sign(torque)
    if abs(sweep) < np.radians(MIN_SWEEP_DEG):
        return None, None, None
    u, v = axis_frame(axis)
    s = np.radians(start_deg)
    th = np.linspace(s, s + sweep, 40)
    pts = centre + radius * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))
    end = th[-1]
    tangent = np.sign(sweep) * (-np.sin(end) * u + np.cos(end) * v)
    return pts, pts[-1], tangent


def draw_coin(ax):
    """A flat cylinder with +X / +Y marks on top (top face at z = 0)."""
    a = np.linspace(0, 2 * np.pi, 60)
    r = np.linspace(0, COIN_R, 2)
    A, R = np.meshgrid(a, r)
    ax.plot_surface(R * np.cos(A), R * np.sin(A), np.zeros_like(A), color='#b9c2cc', alpha=0.55, linewidth=0)
    Z = np.array([[-COIN_H], [0.0]]) * np.ones((2, 60))
    ax.plot_surface(COIN_R * np.cos(A[:1].repeat(2, 0)), COIN_R * np.sin(A[:1].repeat(2, 0)), Z,
                    color='#8a949f', alpha=0.45, linewidth=0)
    ax.plot(COIN_R * np.cos(a), COIN_R * np.sin(a), 0, color='#4a5160', lw=1.2)
    ax.plot([0, COIN_R], [0, 0], [0, 0], color='#4a5160', lw=1, ls='--')
    ax.plot([0, 0], [0, COIN_R], [0, 0], color='#4a5160', lw=1, ls='--')
    ax.text(COIN_R * 1.08, 0, 0, '+X', fontsize=10)
    ax.text(0, COIN_R * 1.08, 0, '+Y', fontsize=10)


def linear_info(model):
    """The description saved by coinft_grid_fit.py, or None for an ONNX model."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hardware_configs', f'{model}_linear.json')
    if not os.path.exists(path):
        return None
    return json.load(open(path))


MODE_PANEL = [('press', 'PRESS', 'push down'), ('pull', 'PULL', 'pull apart'),
              ('twist_ccw', 'TWIST CCW', 'Tz +'), ('twist_cw', 'TWIST CW', 'Tz -'),
              ('shear_px', 'SHEAR +x', 'Fx +'), ('shear_nx', 'SHEAR -x', 'Fx -'),
              ('shear_py', 'SHEAR +y', 'Fy +'), ('shear_ny', 'SHEAR -y', 'Fy -')]
MODE_COLORS = {'press': COLORS['Fz'], 'pull': '#0a8f8f', 'twist_ccw': COLORS['M'], 'twist_cw': COLORS['M'],
               'shear_px': COLORS['shear'], 'shear_nx': COLORS['shear'], 'shear_py': COLORS['shear'],
               'shear_ny': COLORS['shear']}


def apply_coin(args):
    """--coin NAME fills in the model, load names, grid and press point for that coin."""
    if not args.coin:
        return
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    need = {'model': (f'{args.coin}_full', os.path.join(root, 'hardware_configs', f'{args.coin}_full_linear.json')),
            'modes': (f'{args.coin}_sanity', os.path.join(root, 'data', 'sanity', f'{args.coin}_sanity.json'))}
    for k, (name, path) in need.items():
        if not os.path.exists(path):
            sys.exit(f"--coin {args.coin}: {os.path.relpath(path)} is missing.\n"
                     f"Make it with the sanity check (coinft_sanity.py --session {args.coin}_sanity) and "
                     f"coinft_sanity_fit.py {args.coin}_sanity --name {args.coin}_full")
    if args.model == DEFAULT_SENSOR:
        args.model = need['model'][0]
    args.modes = args.modes or need['modes'][0]
    grid = os.path.join(root, 'data', 'grid_sessions', f'{args.coin}_tweezers.json')
    if not args.modes_grid and os.path.exists(grid):
        args.modes_grid = f'{args.coin}_tweezers'
    args.press_point = True


def pick_backend(args):
    if args.backend is None:
        from coinft_yi import DEFAULT_TACFT
        ok = os.path.isdir(os.path.join(args.tacft or DEFAULT_TACFT, 'host', 'tacft_host'))
        args.backend = 'yi' if ok else 'ours'
        if not ok:
            print("Yi's TacFT code not found (~/Desktop/TacFT) - using our back end.")


def mode_live(args):
    apply_coin(args)
    pick_backend(args)
    info = linear_info(args.model) if (not args.fake or args.coin) else None
    full = bool(info and info.get('sanity_session'))  # a full model from the sanity check (coinft_sanity_fit.py)
    if args.force_range is None:     # relative units: an average press is 1.0, so 2.5 fills the arrow
        args.force_range = 4.0 if full else 2.5 if info and not info.get('force_is_newtons') else 10.0
    if args.torque_range is None:    # relative: an average press 10 mm off centre = 0.01 u·m
        args.torque_range = 0.01 if info and (full or not info.get('force_is_newtons')) else 0.03
    fr, tr = args.force_range, args.torque_range
    det, with_model = None, None
    if args.modes:
        from coinft_modes import ModeDetector, with_model
        det = ModeDetector.from_session(args.modes, args.modes_grid)
        print(f"Load names from {det.source}" + ("" if len(det.tilts) else
              " (no --modes-grid: off-centre presses may read as twist / shear)"))
    if args.fake:
        pred = load_model(args.model)[0] if info else None
        sensor = FakeSensor(fr, tr, det, pred)
        if det is not None and args.coin:
            sess = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'sanity',
                                               f'{args.modes}.json')))
            real = {}
            for r in sess['loads']:
                if not r.get('flagged') and r['key'] not in real and r['key'] not in ('press', 'pull'):
                    real[r['key']] = np.asarray(r['change'], float)
            sensor.real = real
        calib = "FAKE DATA - no hardware is being read" + (f" (made-up channels through {args.model})" if pred else "")
        warn = True
    else:
        port = args.port or find_port()
        sensor = open_sensor(port, args.model, auto_port=args.port is None, backend=args.backend,
                             tacft=args.tacft)
        print(f"Port: {sensor.port}")
        warn = args.model == DEFAULT_SENSOR
        calib = (f"UNCALIBRATED - generic {DEFAULT_SENSOR} model, not this coin's: direction and rough size only"
                 if warn else f"model: {args.model}")
        if full and not args.fake:
            shear_how = 'RELATIVE (1 = firm hand shear)' if info.get('shear_unit') else 'newtons'
            nc = info.get('not_calibrated', [])
            calib = (f"{args.model}: this coin's own fit (sanity check {info['sanity_session']}). "
                     f"Push in newtons; press point; shear {shear_how}; twist RELATIVE (1 = firm twist)."
                     + (f"\nNOT calibrated, shown as 0: {', '.join(nc)}." if nc else "")
                     + (" Fitted from a QUICK session - a try-out only." if info.get('quick_session') else ""))
            warn = bool(nc) or bool(info.get('quick_session'))
        elif info:
            e = info.get('test_press_point_error_mm', {})
            calib = (f"{args.model}: this coin's own fit. Push and press point"
                     + (" and twist" if info.get('mz_unit') else "") + " calibrated "
                     f"(press point within ~{e.get('median', '?')} mm on test presses).\n"
                     f"NOT calibrated, shown as 0: {', '.join(info.get('not_calibrated', []))}. "
                     + ("" if info.get('force_is_newtons') else
                        "Force size is RELATIVE (1.0 = an average tweezer press), not newtons."))
            warn = not info.get('force_is_newtons')
    if args.backend == 'yi' and not args.fake:
        from coinft_yi import tacft_version
        yi_note = (f"Back end: Yi's TacFT code {tacft_version(args.tacft)} (his zero and drift tracking)"
                   + (", force = his CFT24 output" if args.model == DEFAULT_SENSOR else ""))
        calib = yi_note + "\n" + calib
    print("Ready. In the window: z = re-zero (hands off first), q = quit.", flush=True)

    fig = plt.figure(figsize=(12, 8))
    fig.canvas.manager.set_window_title("CoinFT arrows")
    ax = fig.add_axes([0.20, 0.04, 0.56 if det is not None else 0.76, 0.86], projection='3d')
    lim = FULL_ARROW * 1.05
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.set_axis_off()                 # no box or axis letters: the coin carries its own +X / +Y marks
    ax.view_init(elev=22, azim=-55)
    draw_coin(ax)
    fig.suptitle("CoinFT live forces and twists", fontsize=15, x=0.02, ha='left')
    fig.text(0.02, 0.91, calib, color='#c1121f' if warn else '#4a5160', fontsize=10)
    funit = 'N' if not info or info.get('force_is_newtons') else 'u'
    units = UNITS if funit == 'N' else ['u', 'u', 'u', 'u·m', 'u·m', 'u·m']
    mz_rel = bool(info and info.get('mz_unit'))       # twist in its own relative units
    if mz_rel:
        units = units[:5] + ['tw']
    shear_rel = bool(info and info.get('shear_unit'))  # shear in its own relative units
    sunit = 'sh' if shear_rel else funit
    if shear_rel:
        units = ['sh', 'sh'] + units[2:]
    sr = args.shear_range if args.shear_range else ((0.5 if full else 1.5) if shear_rel else fr)
    tr_mz = args.twist_range if args.twist_range else ((1.0 if full else 1.5) if mz_rel else tr)
    fig.text(0.02, 0.10, f"Full-length arrow = {fr:g} {funit}\nFull arc (300°) = {tr:g} {units[3]}"
             + (f"\nShear arrow full = {sr:g} sh (1 = firm hand shear)" if shear_rel else "")
             + (f", twist {tr_mz:g} tw (1 = {'firm' if full else 'average'} twist)" if mz_rel else "") + "\n"
                         "Main arrow: push = dark blue down, pull = teal up (square-root length)\nr = record, z = re-zero, q = quit",
             fontsize=9, color='#4a5160', va='bottom')
    readout = [fig.text(0.02, 0.80 - 0.065 * i, "", fontsize=15, family='monospace',
                        color=COLORS.get(n, COLORS['M'])) for i, n in enumerate(NAMES)]
    shear_txt = fig.text(0.02, 0.80 - 0.065 * 6, "", fontsize=13, family='monospace', color=COLORS['shear'])
    total_txt = fig.text(0.02, 0.80 - 0.065 * 7, "", fontsize=13, family='monospace', color=COLORS['F'])
    point_txt = fig.text(0.02, 0.80 - 0.065 * 8, "", fontsize=11, family='monospace', color='#4a5160')
    link_txt = fig.text(0.02, 0.19, "", fontsize=11, color='#c1121f')
    rec_txt = fig.text(0.98, 0.93, "", fontsize=14, color='#c1121f', ha='right', weight='bold')
    mode_txt = fig.text(0.98, 0.84, "", fontsize=26, color='#10131a', ha='right', weight='bold')
    mode_sub = fig.text(0.98, 0.80, "", fontsize=9, color='#4a5160', ha='right', family='monospace')
    panel = []
    if det is not None:
        fig.text(0.775, 0.72, "Detection modes", fontsize=11, color='#4a5160', weight='bold')
        for i, (key, name, axis) in enumerate(MODE_PANEL):
            missing = key != 'pull' and key not in det.side and key != 'press'
            panel.append((key, fig.text(0.775, 0.67 - 0.052 * i, f"  {name:10s} {axis}", fontsize=12,
                                         family='monospace', color='#c4cad1' if missing else '#9aa3ad')))
        fig.text(0.775, 0.67 - 0.052 * len(MODE_PANEL), "named from this coin's sanity-check\nrecordings and its model",
                 fontsize=8, color='#9aa3ad', va='top')
    yi_txt = fig.text(0.02, 0.225, "", fontsize=9, color='#4a5160', family='monospace')
    show_yi = args.backend == 'yi' and not args.fake and args.model != DEFAULT_SENSOR
    drawn = []
    rec = Recorder(sensor, args.label, {
        'model': 'FAKE' if args.fake else args.model,
        'backend': 'yi (TacFT CoinMLPCalibration, unchanged)' if args.backend == 'yi' else 'ours',
        'note': ('Fx..Mz come from the model above; with CFT24 they are NOT this coin\'s calibration' if not info
                 else f"own fit; not calibrated (0): {', '.join(info.get('not_calibrated', []))}; force unit: {info.get('force_unit')}"),
        'started': time.strftime('%Y-%m-%d %H:%M:%S')})

    def on_key(event):
        if event.key == 'r':
            rec.stop() if rec.on else rec.start()
        elif event.key == 'z' and not args.fake:
            rezero(sensor)
            print("Re-zeroed.", flush=True)
        elif event.key == 'q':
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)

    def arrow(start, vec, color, lw, head=0.25, alpha=1.0):
        drawn.append(ax.quiver(*start, *vec, color=color, linewidth=lw, arrow_length_ratio=head,
                               normalize=False, alpha=alpha))

    def update(_frame):
        for h in drawn:
            h.remove()
        drawn.clear()
        ft = recent_ft(sensor, SMOOTH_SECONDS)
        k = FULL_ARROW / fr
        clip = lambda v, kk=k: float(np.clip(v * kk, -FULL_ARROW * 1.2, FULL_ARROW * 1.2))
        ks = FULL_ARROW / sr                       # shear has its own scale when it is relative
        fx, fy, fz = clip(ft[0], ks), clip(ft[1], ks), clip(ft[2])
        o = np.zeros(3)
        p = press_point(ft) if args.press_point else None
        start = o if p is None else p
        if p is not None:
            drawn.append(ax.scatter(*p, color=COLORS['F'], s=40))
        # Shear lies on the top face: wide and see-through, so the Fx / Fy arrows show inside it
        if np.hypot(fx, fy) > 0.04:
            arrow(start + (0, 0, 0.01), (fx, fy, 0), COLORS['shear'], 9, alpha=0.45)
        for vec, name in [((fx, 0, 0), 'Fx'), ((0, fy, 0), 'Fy'), ((0, 0, fz), 'Fz')]:
            if np.linalg.norm(vec) > 0.04:
                arrow(o, vec, COLORS[name], 3)
        # The total force: one 3D arrow. A push ends at the press point (as if pushing on it); a pull
        # starts at the face and points away. Relative shear is added on its drawn scale, so the
        # arrow leans the way the coin is being slid.
        # A push and a pull would otherwise look alike (a line above the coin either way), so the tip
        # gets a big triangle and a word, and the two get different colours. Its length uses a
        # square-root scale, so a light touch still draws a clear arrow (it still grows with force).
        lin = np.array([fx, fy, fz])
        n = float(np.linalg.norm(lin))
        if n > 0.04:
            pulling = fz > 0
            col = PULL_COLOR if pulling else PUSH_COLOR
            total = lin / n * min(np.sqrt(n * FULL_ARROW), FULL_ARROW * 1.2)
            tail = start if pulling else start - total
            tip = tail + total
            arrow(tail, total, col, 6, head=0.0)
            drawn.append(ax.scatter(*tip, marker='^' if pulling else 'v', s=420, color=col, depthshade=False))
            if n > 0.15:
                where = tip + (0, 0, 0.2) if pulling else tail + (0, 0, 0.15)
                drawn.append(ax.text(*where, 'PULL' if pulling else 'PUSH', color=col, fontsize=13,
                                     weight='bold', ha='center'))
        # Twists: Mz circles above the coin; Mx and My circle the +X and +Y edges
        for axis, centre, radius, val, start, rng in [((0, 0, 1), (0, 0, 0.55), 0.55, ft[5], -90, tr_mz),
                                                      ((1, 0, 0), (COIN_R + 0.25, 0, 0), 0.35, ft[3], 0, tr),
                                                      ((0, 1, 0), (0, COIN_R + 0.25, 0), 0.35, ft[4], 0, tr)]:
            pts, end, tan = twist_arc(np.array(axis, float), np.array(centre), radius, val, rng, start)
            if pts is None:
                continue
            drawn.append(ax.plot(*pts.T, color=COLORS['M'], lw=3.5)[0])
            arrow(end - 0.2 * tan, 0.2 * tan, COLORS['M'], 3.5, head=0.9)
        for t, n, u, v in zip(readout, NAMES, units, ft):
            t.set_text(f"{n} {v:+8.3f} {u}")
        if abs(ft[2]) > 0.04 * fr:
            readout[2].set_text(readout[2].get_text() + ("  ↑ pull" if ft[2] > 0 else "  ↓ push"))
        sh = np.hypot(*ft[:2])
        # The direction of a tiny shear is just noise or offset, so it is only shown for a real push
        where = f"at {np.degrees(np.arctan2(ft[1], ft[0])):+5.0f}° from +X" if sh >= MIN_SHEAR_FOR_ANGLE else ""
        shear_txt.set_text(f"shear {sh:7.3f} {sunit}  {where}")
        total_txt.set_text((f"pull  {ft[2]:7.3f} {funit}" if ft[2] > 0 else f"push  {-ft[2]:7.3f} {funit}") if shear_rel else
                           f"total {np.linalg.norm(ft[:3]):7.3f} {funit}")
        if args.press_point:
            point_txt.set_text("press point: centre (too light to tell)" if p is None else
                               f"press point: x {p[0] * COIN_RADIUS_M * 1000:+.1f} mm, "
                               f"y {p[1] * COIN_RADIUS_M * 1000:+.1f} mm")
        if det is not None:
            dl = recent_delta(sensor, SMOOTH_SECONDS)
            if dl is None:
                mode_txt.set_text(""); mode_sub.set_text("no channel data")
            else:
                res = det.classify(dl)
                if full:                                  # the coin's model also names twist / shear
                    res = with_model(res, ft)
                key, label, m, inf = res
                mode_txt.set_text("" if key is None else label)
                mode_txt.set_color(MODE_COLORS.get(key, '#9aa3ad'))
                for k2, t2 in panel:
                    on = k2 == key
                    t2.set_color(MODE_COLORS[k2] if on else '#9aa3ad')
                    t2.set_weight('bold' if on else 'normal')
                    t2.set_text(("> " if on else "  ") + t2.get_text()[2:])
                sub = "" if key is None else (f"press {inf['straight']:+.0%}  tilt {inf['tilt']:.0%}  "
                                              f"other {inf['leftover']:.0%}" + ("  (from the model)" if inf.get('by') == 'model'
                                              else f"  match {m:.0%}" if key not in ('press', 'pull', 'tilt') else ""))
                if args.fake:
                    sub = f"(fake: {getattr(sensor, 'fake_truth', '')})  " + sub
                mode_sub.set_text(sub)
        if show_yi:
            y = sensor.yi_ft
            yi_txt.set_text(f"Yi CFT24: F {y[0]:+.2f} {y[1]:+.2f} {y[2]:+.2f} N   T {y[3]:+.3f} {y[4]:+.3f} {y[5]:+.3f} N·m")
        link_txt.set_text("" if sensor.connected else "USB DISCONNECTED - reconnecting...")
        rec_txt.set_text(f"● REC {time.time() - rec.t0:4.0f} s  ({args.label})" if rec.on
                         else f"r = record ({rec.n} saved)")

    if args.snapshot:                       # render a few moments to PNGs and stop (no window)
        base, ext = os.path.splitext(args.snapshot)
        t0 = time.time()
        for i, at in enumerate(args.snapshot_at):
            time.sleep(max(0.0, t0 + at - time.time()))
            update(0)
            fig.savefig(f"{base}_{i}{ext or '.png'}", dpi=80)
        sensor.stop()
        return
    _ani = FuncAnimation(fig, update, interval=70, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        if rec.on:
            rec.stop()          # closing the window mid-recording still saves it
        sensor.stop()
        print("Closed.")


def main():
    ap = argparse.ArgumentParser(description="Live 3D arrow view of a CoinFT's force, shear and twist.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    ap.add_argument('--model', default=DEFAULT_SENSOR,
                    help=f"Calibration model prefix in hardware_configs/ (default {DEFAULT_SENSOR}, not ours)")
    ap.add_argument('--force-range', type=float, default=None,
                    help="Force drawn as a full-length arrow (default 10 N; 4 N for a full coin model; 2.5 for a relative-size model)")
    ap.add_argument('--torque-range', type=float, default=None,
                    help="Torque drawn as a full arc (default 0.03 N m; 0.01 for a relative-size model)")
    ap.add_argument('--shear-range', type=float, default=None,
                    help="Shear drawn as a full arrow, for a model with relative shear (default 0.5 for a full model, else 1.5)")
    ap.add_argument('--twist-range', type=float, default=None,
                    help="Twist (Mz) drawn as a full arc, for a model with relative twist (default 1.0 for a full model, else 1.5)")
    ap.add_argument('--press-point', action='store_true',
                    help="Start the total and shear arrows where the coin is pressed (needs a real calibration)")
    ap.add_argument('--label', default='run',
                    help="Name for recordings, e.g. press_centre (saved in data/recordings/)")
    ap.add_argument('--fake', action='store_true', help="Made-up loads, no hardware")
    ap.add_argument('--coin', default=None,
                    help="Demo preset for one coin, e.g. coinA: its _full model, _sanity load names, grid, press point")
    ap.add_argument('--backend', choices=['ours', 'yi'], default=None,
                    help="Zero and drift tracking: yi (default: Yi's TacFT code unchanged, see coinft_yi.py) or ours")
    ap.add_argument('--snapshot', default=None, help=argparse.SUPPRESS)       # testing: save PNGs, no window
    ap.add_argument('--snapshot-at', type=float, nargs='+', default=[2.0], help=argparse.SUPPRESS)
    ap.add_argument('--tacft', default=None, help="Yi's TacFT checkout for --backend yi (default ~/Desktop/TacFT)")
    ap.add_argument('--modes', default=None,
                    help="Sanity session (data/sanity/) whose recordings name the load live: PRESS, PULL, TWIST, SHEAR")
    ap.add_argument('--modes-grid', default=None,
                    help="Grid session (data/grid_sessions/) so off-centre presses are known as presses")
    mode_live(ap.parse_args())


if __name__ == '__main__':
    main()

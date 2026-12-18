#!/usr/bin/env python3
"""
Filename: coinft_grid_session.py
Description: Guided, systematic press session on the CoinFT grid: a known weight on a probe is
             placed on each grid point in turn, several times, and the 12 raw channels are saved.
             Grid: hardware_configs/CoinFT_grid_points.json (mm, origin = centre of the disc,
             +x toward the 'x' written on the pressing face, +y toward the 'y').

Tweezers mode (leave out --grams): you press with tweezers at an unknown force instead. After Enter
the window says PRESS (hold it while it measures, ~3 s), then RELEASE. Since the force is unknown, each
press is scaled to its own size: the figures show each channel's SHARE of the response at each point,
and repeats are compared by how well their patterns match, not by how big they were.

Twist mode (--twist): instead of grid points, you twist the top of the coin about its centre (like
opening an Oreo), counter-clockwise and clockwise looking down at the pressing face, alternating.
Same hold-and-release flow; it teaches the twist (Mz) pattern. Its own session; --analyze prints a summary.

Redo on the spot: if a press drifts (the empty readings before and after differ by more than 30 counts
or 20% of the press) or hardly registers, it asks right away whether to redo it - Enter redoes just
that press, k keeps it. Nothing else has to be repeated.

Each press is   empty -> weight on -> empty   and the load reading is compared with the average of
the empty readings either side, which cancels slow drift. The "empty" after one press is the
"empty" before the next, so a press is just two Enters.

Sets of points (--points)
  coarse  13 points: centre, a cross at ~5 mm, the 4 diagonals, a cross at ~7-9 mm   (default)
  safe    the 41 points at least 1 mm inside the rim
  all     all 54 points
  or a list of ids:  --points i+0_j+0,i+2_j+0

Saved after EVERY press to data/grid_sessions/<session>.json, so a session can be stopped (Ctrl+C)
and continued later with the same --session name: finished presses are skipped.

Usage:
  ./run.sh visualization/coinft_grid_session.py --grams 100 --session coinA_100g
  ./run.sh visualization/coinft_grid_session.py --grams 100 --session coinA_100g --points safe
  ./run.sh visualization/coinft_grid_session.py --session coinA_tweezers                # tweezers, unknown force
  ./run.sh visualization/coinft_grid_session.py --session coinA_twist --twist --repeats 5     # twists
  ./run.sh visualization/coinft_grid_session.py --analyze coinA_100g        # figures only, no hardware
  ./run.sh visualization/coinft_grid_session.py --grams 100 --session test --fake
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_axis_check import CONFIG_DIR, CoinFT, banner, find_port  # noqa: E402

GRID_FILE = os.path.join(CONFIG_DIR, 'CoinFT_grid_points.json')
SESSION_DIR = os.path.join(HERE, '..', 'data', 'grid_sessions')
COARSE = ['i+0_j+0',
          'i+2_j+0', 'i+0_j+2', 'i-2_j+0', 'i+0_j-2',
          'i+2_j+2', 'i-2_j+2', 'i-2_j-2', 'i+2_j-2',
          'i+3_j+0', 'i+0_j+3', 'i-3_j+0', 'i+0_j-3']
SETTLE_S = 1.0          # wait after placing / removing before measuring
EMPTY_S = 2.0           # how long the empty reading is averaged
LOAD_S = 3.0            # how long the loaded reading is averaged
GET_ON_S = 1.5          # tweezers mode: time to get the tweezers onto the point after Enter
NUM_CH = 12
MAX_DRIFT = 30.0        # counts: a press drifting more than this (or 20% of the press) is offered a redo
TWISTS = {'twist_ccw': {'x_mm': 0.0, 'y_mm': 0.0, 'dir': +1, 'say': 'COUNTER-CLOCKWISE'},
          'twist_cw': {'x_mm': 0.0, 'y_mm': 0.0, 'dir': -1, 'say': 'CLOCKWISE'}}


# =========================
# Grid and session files
# =========================
def load_grid(path):
    g = json.load(open(path))
    return g, {p['id']: p for p in g['points']}


def choose_points(spec, grid_pts):
    if spec == 'coarse':
        ids = COARSE
    elif spec == 'safe':
        ids = [p for p, v in grid_pts.items() if v['zone'] == 'safe']
    elif spec == 'all':
        ids = list(grid_pts)
    else:
        ids = [s.strip() for s in spec.split(',') if s.strip()]
    bad = [i for i in ids if i not in grid_pts]
    if bad:
        sys.exit(f"Not in the grid file: {', '.join(bad)}")
    return ids


def session_path(name):
    return os.path.join(SESSION_DIR, f'{name}.json')


def load_session(name):
    p = session_path(name)
    return json.load(open(p)) if os.path.exists(p) else None


def save_session(sess):
    os.makedirs(SESSION_DIR, exist_ok=True)
    tmp = session_path(sess['session']) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(sess, f, indent=1)
    os.replace(tmp, session_path(sess['session']))      # never leaves a half-written file


# =========================
# Sensor
# =========================
def window_mean(sensor, t_from, seconds):
    """Waits until `seconds` of data after t_from exist, returns (median change per channel, noise)."""
    while True:
        with sensor.lock:
            rows = [r for r in sensor.history if r[0] >= t_from]
        if rows and rows[-1][0] - t_from >= seconds:
            break
        if not sensor.connected:
            raise RuntimeError("USB disconnected during a measurement")
        time.sleep(0.05)
    D = np.array([r[2] for r in rows if r[0] <= t_from + seconds])
    return np.median(D, axis=0), D.std(axis=0)


def open_sensor(port, auto_port):
    sensor = CoinFT(port, lambda d: np.zeros(6, dtype=np.float32), auto_port=auto_port)
    sensor.start()
    banner("HANDS OFF, NO WEIGHT - zeroing the CoinFT.")
    t0 = time.time()
    while sensor.zero_progress() < 1.0:
        if time.time() - t0 > 5.0 and sensor.count == 0:
            sensor.stop()
            sys.exit("No data packets from the CoinFT after 5 s. Try: ./run.sh visualization/coinft_link_check.py")
        time.sleep(0.05)
    sensor.finish_zero()
    return sensor


class FakeSensor:
    """No hardware: each channel 'sits' somewhere on the coin; a weight on a point raises the
    channels near it. `load_at` is set by the test (or stays None = empty)."""

    def __init__(self):
        a = np.linspace(0, 2 * np.pi, NUM_CH, endpoint=False)
        self.pos = 5.5 * np.column_stack([np.cos(a), np.sin(a)])
        self.lock = threading.Lock()
        self.history = deque(maxlen=4000)
        self.connected = True
        self.running = True
        self.load_at = None
        self.twist = 0          # +1 / -1: a made-up twist pattern
        self.noise_std = np.full(NUM_CH, 2.0)
        self.port = 'FAKE'
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        rng = np.random.default_rng(0)
        t0 = time.time()
        while self.running:
            d = rng.normal(0, 2, NUM_CH) + 0.5 * (time.time() - t0)      # noise + slow drift
            if self.twist:
                d = d + self.twist * 120 * np.sin(2 * np.arctan2(self.pos[:, 1], self.pos[:, 0]) + 0.5)
            if self.load_at is not None:
                d2 = ((self.pos - self.load_at) ** 2).sum(axis=1)
                d = d + 30 + 200 * np.exp(-d2 / 40)
            with self.lock:
                self.history.append((time.time(), None, d))
            time.sleep(0.005)

    def stop(self):
        self.running = False


# =========================
# Guided session (runs in a thread; the window runs in the main thread)
# =========================
class Guide:
    def __init__(self, sensor, sess, todo, grid_pts):
        self.sensor, self.sess, self.todo, self.grid_pts = sensor, sess, todo, grid_pts
        self.current = None
        self.status = "starting"
        self.color = 'gray'
        self.done = False
        self.last = ""

    def ask(self, msg):
        self.status = msg
        return input(f"\n{msg}\n  press Enter ")

    def run(self):
        s, g = self.sensor, self.sess['grams']
        try:
            self.color = 'red'
            self.ask("No weight on the coin, hands off.")
            time.sleep(SETTLE_S)
            z_prev, _ = window_mean(s, time.time(), EMPTY_S)
            for k, (pid, rep) in enumerate(self.todo, 1):
                p = self.grid_pts[pid]
                self.current = pid
                twist = pid in TWISTS
                tag = (f"[{k}/{len(self.todo)}] TWIST {TWISTS[pid]['say']}, twist {rep}" if twist else
                       f"[{k}/{len(self.todo)}] point {pid} (x {p['x_mm']:+.1f}, y {p['y_mm']:+.1f} mm), press {rep}")
                tries = 0
                while True:
                    tries += 1
                    self.color = 'green'
                    if twist:
                        self.ask(f"{tag}\nFingers on the top of the coin. Press Enter, then TWIST "
                                 f"{TWISTS[pid]['say']} (looking down at the pressing face) and HOLD.")
                        self.status = f"TWIST {TWISTS[pid]['say']} and HOLD"
                    elif g is None:
                        self.ask(f"{tag}\nTweezers ready over the point. Press Enter, then PRESS and HOLD.")
                        self.status = f"PRESS {pid} and HOLD"
                    if twist or g is None:
                        print(f"  {self.status} ...", flush=True)
                        time.sleep(GET_ON_S)
                        load, load_noise = window_mean(s, time.time(), LOAD_S)
                        self.color = 'red'
                        self.status = "RELEASE - hands off"
                        print("  RELEASE, hands off.", flush=True)
                    else:
                        self.ask(f"{tag}\nPlace the {g:g} g probe on the point, let go.")
                        time.sleep(SETTLE_S)
                        load, load_noise = window_mean(s, time.time(), LOAD_S)
                        self.color = 'red'
                        self.ask("Remove the weight, hands off.")
                    time.sleep(SETTLE_S)
                    z_next, _ = window_mean(s, time.time(), EMPTY_S)
                    change = load - (z_prev + z_next) / 2
                    drift = float(np.abs(z_next - z_prev).mean())
                    z_prev = z_next                     # this empty is the next press's "before"
                    size = float(np.abs(change).sum())
                    problems = []
                    if size < 20 * np.median(load_noise) + 1:
                        problems.append("hardly any change - did it land?")
                    if drift > MAX_DRIFT or drift > 0.2 * size:
                        problems.append(f"the empty readings before and after differ by {drift:.0f} counts (drift)")
                    if not problems:
                        break
                    print("  !! " + "; ".join(problems))
                    self.status = "Drifted - Enter = redo this one, k = keep it"
                    self.color = 'red'
                    ans = (self.ask("Redo this one now? Enter = redo (hands off first), k + Enter = keep it anyway")
                           or '').strip().lower()
                    if ans == 'k':
                        break
                    print("  Redoing - hands off for a moment.", flush=True)
                    time.sleep(SETTLE_S)
                    z_prev, _ = window_mean(s, time.time(), EMPTY_S)
                rec = {'id': pid, 'repeat': rep, 'x_mm': p['x_mm'], 'y_mm': p['y_mm'],
                       'change': np.round(change, 2).tolist(),
                       'load_noise': np.round(load_noise, 2).tolist(),
                       'drift': round(drift, 2), 'tries': tries, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
                if twist:
                    rec.update(kind='twist', dir=TWISTS[pid]['dir'])
                self.sess['presses'].append(rec)
                save_session(self.sess)
                total = change.sum()
                same = [sum(r['change']) for r in self.sess['presses'] if r['id'] == pid]
                if g is None:
                    V = [np.array(r['change']) for r in self.sess['presses'] if r['id'] == pid]
                    spread = (f"   pattern match with earlier repeats: {pattern_match(V) * 100:.0f}%"
                              if len(V) > 1 else "")
                else:
                    spread = (f"   repeats so far: {', '.join(f'{v:.0f}' for v in same)}"
                              + (f"  (spread {np.ptp(same) / max(abs(np.mean(same)), 1e-9) * 100:.0f}%)"
                                 if len(same) > 1 else ""))
                self.last = f"{pid} #{rep}: size {size:.0f} counts, drift {drift:.1f}"
                print(f"  saved: size {size:.0f} counts (sum of |changes|), drift {drift:.1f}{spread}")
            self.status = "Done - close the window to see the figures."
            self.color = 'blue'
            print(f"\nAll presses done. Saved in {os.path.relpath(session_path(self.sess['session']))}")
        except (EOFError, KeyboardInterrupt):
            self.status = "Stopped - progress is saved."
        except RuntimeError as e:
            self.status = f"Stopped: {e}. Progress is saved; rerun to continue."
            print(f"\n{self.status}")
        finally:
            self.current = None
            self.done = True


def shares(change):
    """Each channel's share of the response: change / sum of |change| (so press strength drops out)."""
    c = np.asarray(change, float)
    return c / max(np.abs(c).sum(), 1e-9)


def pattern_match(vectors):
    """Mean cosine similarity between all pairs of repeats: 100% = same pattern, any strength."""
    U = [v / max(np.linalg.norm(v), 1e-9) for v in vectors]
    sims = [float(U[a] @ U[b]) for a in range(len(U)) for b in range(a + 1, len(U))]
    return float(np.mean(sims)) if sims else float('nan')


def live_window(sensor, guide, grid, grid_pts, ids, sess):
    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={'width_ratios': [1, 1.1]})
    fig.canvas.manager.set_window_title("CoinFT grid session")
    R = grid['disc_radius_mm']
    a = np.linspace(0, 2 * np.pi, 200)
    ax_map.fill(R * np.cos(a), R * np.sin(a), color='#cfe8dc')
    ax_map.plot(R * np.cos(a), R * np.sin(a), color='#4a5160')
    allp = np.array([[p['x_mm'], p['y_mm']] for p in grid_pts.values()])
    ax_map.scatter(allp[:, 0], allp[:, 1], s=8, color='#9aa3ad')
    sel = np.array([[grid_pts[i]['x_mm'], grid_pts[i]['y_mm']] for i in ids if i not in TWISTS] or [[np.nan, np.nan]])
    ids_drawn = [i for i in ids if i not in TWISTS]
    todo_sc = ax_map.scatter(sel[:, 0], sel[:, 1], s=60, facecolor='white', edgecolor='k', zorder=3)
    target, = ax_map.plot([], [], 'o', ms=22, mfc='none', mec='#c1121f', mew=3, zorder=4)
    ax_map.annotate('', xy=(R * 0.45, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='purple'))
    ax_map.annotate('', xy=(0, R * 0.45), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='purple'))
    ax_map.text(R * 0.47, -0.8, '+x', color='purple'); ax_map.text(0.3, R * 0.47, '+y', color='purple')
    ax_map.set_aspect('equal'); ax_map.set_xlim(-R - 1, R + 1); ax_map.set_ylim(-R - 1, R + 1)
    ax_map.set_title("Pressing face. Twist about the centre (ring)" if ids[0] in TWISTS else
                     "Pressing face. Red ring = next point; filled = presses done")
    bars = ax_bar.bar(range(1, NUM_CH + 1), np.zeros(NUM_CH), color='#0b4f8a')
    ax_bar.set_xticks(range(1, NUM_CH + 1)); ax_bar.set_xlabel('channel')
    ax_bar.set_ylabel('change from start (counts)'); ax_bar.set_title('Live raw channel change')
    ax_bar.axhline(0, color='k', lw=0.8)
    status = fig.text(0.5, 0.97, "", ha='center', va='top', fontsize=12, weight='bold')
    last = fig.text(0.5, 0.02, "", ha='center', fontsize=10, color='#4a5160')
    fig.subplots_adjust(top=0.84, bottom=0.1)
    state = {'ylim': 20.0}

    def update(_):
        n_done = {i: sum(1 for r in sess['presses'] if r['id'] == i) for i in ids}
        reps = sess['repeats']
        if ids_drawn:
            todo_sc.set_facecolor([(0.11, 0.48, 0.23, min(1.0, 0.25 + 0.75 * n_done[i] / reps)) if n_done[i]
                                   else (1, 1, 1, 1) for i in ids_drawn])
        if guide.current:
            p = grid_pts[guide.current]
            target.set_data([p['x_mm']], [p['y_mm']])
        else:
            target.set_data([], [])
        with sensor.lock:
            rows = list(sensor.history)[-60:]
        if rows:
            d = np.mean([r[2] for r in rows], axis=0)
            for b, v in zip(bars, d):
                b.set_height(v)
            state['ylim'] = max(state['ylim'], 1.2 * float(np.abs(d).max()))
            ax_bar.set_ylim(-state['ylim'], state['ylim'])
        status.set_text(guide.status)
        status.set_color({'red': '#c1121f', 'green': '#1d7a3a', 'blue': '#0b4f8a'}.get(guide.color, 'gray'))
        last.set_text(guide.last + ("" if sensor.connected else "   USB DISCONNECTED"))

    ani = FuncAnimation(fig, update, interval=150, cache_frame_data=False)
    plt.show()
    return ani


# =========================
# Figures from a saved session
# =========================
def analyze_twist(name, sess):
    P = sess['presses']
    print(f"\nTwist session {name}: {len(P)} twists")
    means = {}
    for pid, t in TWISTS.items():
        V = [np.array(r['change']) for r in P if r['id'] == pid]
        if not V:
            continue
        means[pid] = np.mean([v / max(np.abs(v).sum(), 1e-9) for v in V], axis=0)
        sizes = [np.abs(v).sum() for v in V]
        print(f" {t['say']:18} {len(V)} twists, size {min(sizes):.0f}..{max(sizes):.0f} counts, "
              f"pattern match {pattern_match(V) * 100:.0f}%")
        print("   share per channel: " + ' '.join(f"ch{c + 1} {v * 100:+.0f}%" for c, v in enumerate(means[pid])))
    if len(means) == 2:
        a, b = means['twist_ccw'], means['twist_cw']
        cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
        print(f"Mirror check: the two directions' patterns correlate {cos * 100:+.0f}% "
              f"(-100% = exact opposites, the ideal for a clean twist; near +100% = both look like a press)")



def analyze(name, show=True):
    sess = load_session(name)
    if not sess or not sess['presses']:
        sys.exit(f"No presses saved for session '{name}'.")
    if sess.get('kind') == 'twist':
        return analyze_twist(name, sess)
    grid, _ = load_grid(GRID_FILE)
    R = grid['disc_radius_mm']
    P = sess['presses']
    ids = list(dict.fromkeys(r['id'] for r in P))
    xy = np.array([[next(r for r in P if r['id'] == i)[k] for k in ('x_mm', 'y_mm')] for i in ids])
    tweezers = sess['grams'] is None
    if tweezers:     # unknown force: average each channel's share, so strong and light presses count alike
        C = np.array([np.mean([shares(r['change']) for r in P if r['id'] == i], axis=0) for i in ids])
        match = np.array([pattern_match([np.array(r['change']) for r in P if r['id'] == i]) for i in ids])
    else:
        C = np.array([np.mean([r['change'] for r in P if r['id'] == i], axis=0) for i in ids])   # (points, 12)
    tot = [[sum(r['change']) for r in P if r['id'] == i] for i in ids]
    tmean = np.array([np.mean(t) for t in tot])
    tspread = np.array([np.ptp(t) / max(abs(np.mean(t)), 1e-9) * 100 if len(t) > 1 else np.nan for t in tot])

    if tweezers:
        print(f"\nSession {name}: {len(P)} presses, {len(ids)} points, tweezers (force unknown)")
        print(f" {'point':10} {'x mm':>6} {'y mm':>6} {'pattern match':>14}  strongest channels (share)")
        for i, (x, y), m, c in zip(ids, xy, match, C):
            top = np.argsort(-np.abs(c))[:3]
            mm = '' if np.isnan(m) else f'{m * 100:.0f}%'
            print(f" {i:10} {x:+6.1f} {y:+6.1f} {mm:>14}  "
                  + ', '.join(f'ch{t + 1} {c[t] * 100:+.0f}%' for t in top))
        print("Pattern match = how alike the repeats at a point are, whatever the press strength (100% = identical).")
    else:
        _print_weight_table(name, sess, ids, xy, tmean, tspread)
    _figure(name, sess, R, xy, C, tmean, tspread, match if tweezers else None, show)


def _print_weight_table(name, sess, ids, xy, tmean, tspread):
    print(f"\nSession {name}: {len(sess['presses'])} presses, {len(ids)} points, {sess['grams']:g} g")
    print(f" {'point':10} {'x mm':>6} {'y mm':>6} {'total change':>13} {'repeat spread':>14}")
    for i, (x, y), m, s_ in zip(ids, xy, tmean, tspread):
        print(f" {i:10} {x:+6.1f} {y:+6.1f} {m:13.0f} {'' if np.isnan(s_) else f'{s_:12.0f}%':>14}")
    c = tmean[np.argmin(np.hypot(*xy.T))]
    print(f"Total change: centre {c:.0f}, all points {tmean.min():.0f}..{tmean.max():.0f} counts "
          f"(ratio max/min {tmean.max() / max(tmean.min(), 1e-9):.2f}). "
          f"-> {sess['grams'] / c:.4f} g per count at the centre")


def _figure(name, sess, R, xy, C, tmean, tspread, match, show):
    tweezers = match is not None
    a = np.linspace(0, 2 * np.pi, 200)
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(f"{name}: " + ("tweezer presses, force unknown - each channel's share of the response"
                                 if tweezers else f"{sess['grams']:g} g at each point")
                 + ", mean of repeats (pressing face, mm)", fontsize=13)
    gs = fig.add_gridspec(3, 6)
    ax = fig.add_subplot(gs[:2, :2])
    if tweezers:
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=match * 100, s=260, cmap='RdYlGn', vmin=50, vmax=100, edgecolor='k')
        ax.set_title('Pattern match between repeats\n(100% = same pattern, any strength)')
        fig.colorbar(sc, ax=ax, shrink=0.8, label='%')
    else:
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=tmean, s=260, cmap='viridis', edgecolor='k')
        for (x, y), s_ in zip(xy, tspread):
            if not np.isnan(s_):
                ax.text(x, y - 1.6, f'±{s_ / 2:.0f}%', ha='center', fontsize=8)
        ax.set_title('Total change (sum of 12 channels)\nlabel = half the spread of repeats')
        fig.colorbar(sc, ax=ax, shrink=0.8, label='counts')
    ax.plot(R * np.cos(a), R * np.sin(a), 'k-', lw=1)
    ax.set_aspect('equal')
    lim = np.abs(C).max()
    for ch in range(NUM_CH):
        r_, c_ = divmod(ch, 4)
        axc = fig.add_subplot(gs[r_, 2 + c_])
        axc.scatter(xy[:, 0], xy[:, 1], c=C[:, ch], s=70, cmap='coolwarm', vmin=-lim, vmax=lim, edgecolor='k', lw=0.4)
        axc.plot(R * np.cos(a), R * np.sin(a), 'k-', lw=0.6)
        w = np.clip(C[:, ch], 0, None)
        if w.sum() > 0:
            cx, cy = (w[:, None] * xy).sum(0) / w.sum()
            axc.plot(cx, cy, 'k+', ms=12, mew=2)
        axc.set_aspect('equal'); axc.set_xticks([]); axc.set_yticks([])
        axc.set_title(f'ch{ch + 1} (+ = centre of response)', fontsize=9)
    axr = fig.add_subplot(gs[2, :2])
    if tweezers:     # how much each channel leads, point by point
        im = axr.imshow(C.T * 100, aspect='auto', cmap='coolwarm', vmin=-lim * 100, vmax=lim * 100)
        axr.set_yticks(range(NUM_CH)); axr.set_yticklabels([f'ch{c + 1}' for c in range(NUM_CH)], fontsize=7)
        axr.set_xticks(range(len(xy))); axr.set_xticklabels([f'{x:+.0f},{y:+.0f}' for x, y in xy],
                                                            rotation=60, fontsize=7)
        axr.set_title('Share of response per channel (%), by point (x,y mm)')
        fig.colorbar(im, ax=axr, shrink=0.9)
    else:
        r = np.hypot(*xy.T)
        axr.scatter(r, tmean, color='#0b4f8a')
        axr.set_xlabel('distance from centre (mm)'); axr.set_ylabel('total change'); axr.grid(alpha=0.3)
        axr.set_title('Does the same weight read the same everywhere?')
    fig.tight_layout()
    out = os.path.join(SESSION_DIR, f'{name}.png')
    fig.savefig(out, dpi=110)
    print(f"Figure saved to {os.path.relpath(out)}")
    if show:
        plt.show()


# =========================
def main():
    ap = argparse.ArgumentParser(description="Guided grid press session on the CoinFT.")
    ap.add_argument('--session', help="Name for this session's file, e.g. coinA_100g (reuse it to continue)")
    ap.add_argument('--grams', type=float, help="The probe + weight, in grams. Leave out for tweezer presses (force unknown)")
    ap.add_argument('--points', default='coarse', help="coarse (13, default), safe (41), all (54) or a list of ids")
    ap.add_argument('--repeats', type=int, default=3, help="Presses per point (default 3)")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    ap.add_argument('--analyze', metavar='SESSION', help="Only make the figures for a saved session")
    ap.add_argument('--twist', action='store_true', help="Twist session: counter-clockwise / clockwise, alternating")
    ap.add_argument('--fake', action='store_true', help="No hardware (for testing the flow)")
    args = ap.parse_args()

    if args.analyze:
        analyze(args.analyze)
        return
    if not args.session:
        ap.error("--session is needed for a session (or use --analyze NAME)")
    if args.twist and args.grams:
        ap.error("--twist does not take --grams")

    grid, grid_pts = load_grid(GRID_FILE)
    if args.twist:
        grid_pts.update(TWISTS)
        ids = list(TWISTS)
    else:
        ids = choose_points(args.points, grid_pts)
    sess = load_session(args.session)
    if sess:
        if sess['grams'] != args.grams:
            how = lambda g: 'tweezers' if g is None else f'{g:g} g'
            sys.exit(f"Session '{args.session}' was recorded with {how(sess['grams'])}, not {how(args.grams)}. "
                     f"Use another --session name.")
        print(f"Continuing session '{args.session}' ({len(sess['presses'])} presses already saved).")
        if (sess.get('kind') == 'twist') != args.twist:
            sys.exit(f"Session '{args.session}' is a {'twist' if sess.get('kind') == 'twist' else 'press'} session. "
                     f"Use another --session name.")
        sess['repeats'] = max(sess['repeats'], args.repeats)
    else:
        sess = {'session': args.session, 'grams': args.grams, 'repeats': args.repeats,
                'grid_file': os.path.basename(GRID_FILE), 'frame': grid['frame'],
                'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'presses': []}
        if args.twist:
            sess['kind'] = 'twist'
            sess['grams'] = None
    done = {(r['id'], r['repeat']) for r in sess['presses']}
    # Go round all points once, then again, so each repeat is a fresh placement
    todo = [(i, k) for k in range(1, args.repeats + 1) for i in ids if (i, k) not in done]
    if not todo:
        print("Nothing left to do in this session.")
        analyze(args.session)
        return
    what = ('twists, alternating directions' if args.twist else
            'tweezers, force unknown' if args.grams is None else f'{args.grams:g} g')
    print(f"{len(todo)} presses to do: {len(ids)} points x {args.repeats} repeats, {what}. "
          f"About {len(todo) * (9 if args.grams is None else 12) / 60:.0f} min.\nAnswer the prompts HERE in the terminal; the window shows "
          f"where to press. Ctrl+C stops (progress is saved).")

    sensor = FakeSensor() if args.fake else open_sensor(args.port or find_port(), auto_port=args.port is None)
    guide = Guide(sensor, sess, todo, grid_pts)
    threading.Thread(target=guide.run, daemon=True).start()
    try:
        live_window(sensor, guide, grid, grid_pts, ids, sess)
    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()
    if sess['presses']:
        analyze(args.session)


if __name__ == '__main__':
    main()

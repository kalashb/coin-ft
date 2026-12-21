#!/usr/bin/env python3
"""
Filename: coinft_surface.py
Description: Live 3D surface of the CoinFT's 12 raw channels, like the lab's MATLAB "Live View".
             Each channel sits at its spot on the coin; its change from the zero reading is the
             height there, and a smooth sheet is drawn between the spots. No calibration needed.

Two kinds of setup (--mount, asked at start if you leave it out)
  bare    The coin on its own. The view is the 20 mm coin; --map presses 9 spots on it.
  finger  The coin under a fingertip pad. The view is the pad (sizes you give, in mm, along
          and across the finger); --map presses 5 spots on the pad.
  Each setup keeps its own map: hardware_configs/<name>_<mount>_channel_map.json.

Axes: pick any direction for +X and mark it. +Y is +X turned 90 deg counterclockwise, looking
down at the top. Use the same marks every time.

Where the channels sit (--map)
  The PCB shows 4 quadrants of comb electrodes, but not which data channel is which pad.
  --map finds out: you press at a few spots (a pencil eraser works well) and each channel is
  placed where it responded most. Until you run it, the channels are spread evenly on a ring
  and the window says "PROVISIONAL" - the shape is then not where you pressed.

What it can and can't show
  The coin senses the TOTAL push, pull, shear and twist on it. Pressing shows as a red bump,
  pulling apart (or the side tilting away) as a blue dip. Two presses at once look like one bigger press
  between them - the sensor can't tell separate contact points apart.

Modes
  Live (default)  Hands off ~2 s while it zeros, then the live surface.
                  Keys in the window: z = re-zero (hands off first), q = quit.
  --map           Guided presses (bare ~75 s, finger ~40 s), then saves the channel map.
  --fake          No hardware: a made-up press circles around, to check the window works.

Usage:
  ./run.sh visualization/coinft_surface.py --mount bare --map
  ./run.sh visualization/coinft_surface.py --mount bare
  ./run.sh visualization/coinft_surface.py --mount finger --map
  ./run.sh visualization/coinft_surface.py --mount bare --fake
  ./run.sh visualization/coinft_surface.py --mount bare --name coin2 --port /dev/ttyACM1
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
from coinft_axis_check import CONFIG_DIR, CoinFT, banner, find_port  # noqa: E402

NUM_CH = 12
COIN_RADIUS_MM = 10.0       # sensing area on the PCB is ~20 mm across
SPREAD_FRACTION = 0.2       # each channel's bump is this fraction of the view's width
SMOOTH_SECONDS = 0.15       # average the last this-many seconds for a steady picture
MIN_ZLIM = 20.0             # counts; the vertical scale never shrinks below this
GRID_N = 31                 # surface resolution (points per side)

# --mount bare: where to press on the coin (x, y in mm, using the +X/+Y you marked)
BARE_SPOTS = [
    ('centre',          (0.0, 0.0)),
    ('+X edge',         (6.5, 0.0)),
    ('+X +Y quadrant',  (4.5, 4.5)),
    ('+Y edge',         (0.0, 6.5)),
    ('-X +Y quadrant',  (-4.5, 4.5)),
    ('-X edge',         (-6.5, 0.0)),
    ('-X -Y quadrant',  (-4.5, -4.5)),
    ('-Y edge',         (0.0, -6.5)),
    ('+X -Y quadrant',  (4.5, -4.5)),
]
# --mount finger: default pad size, mm from the centre of the coin (same defaults as coinft_demo)
FINGER_DEFAULTS = {'+X end': 42.0, '-X end': 60.0, '+Y side': 6.0, '-Y side': 6.0}
MAP_REST_S, MAP_PRESS_S = 4.0, 4.0


def map_path(name, mount):
    return os.path.join(CONFIG_DIR, f'{name}_{mount}_channel_map.json')


class Region:
    """The area drawn: the bare coin (a circle) or the finger pad (a rectangle), in mm."""

    def __init__(self, mount, pad=None):
        self.mount = mount
        if mount == 'bare':
            r = COIN_RADIUS_MM
            self.x0, self.x1, self.y0, self.y1 = -r, r, -r, r
        else:
            pad = pad or FINGER_DEFAULTS
            self.x0, self.x1 = -pad['-X end'], pad['+X end']
            self.y0, self.y1 = -pad['-Y side'], pad['+Y side']
        self.pad = pad
        self.spread = SPREAD_FRACTION * max(self.x1 - self.x0, self.y1 - self.y0)   # 4 mm on the coin

    def grid(self):
        """X, Y mesh over the area and a mask of the points outside it."""
        if self.mount == 'bare':
            g = np.linspace(-COIN_RADIUS_MM, COIN_RADIUS_MM, GRID_N)
            X, Y = np.meshgrid(g, g)
            return X, Y, X ** 2 + Y ** 2 > COIN_RADIUS_MM ** 2
        X, Y = np.meshgrid(np.linspace(self.x0, self.x1, GRID_N), np.linspace(self.y0, self.y1, GRID_N))
        return X, Y, np.zeros_like(X, dtype=bool)

    def outline(self):
        if self.mount == 'bare':
            a = np.linspace(0, 2 * np.pi, 100)
            return COIN_RADIUS_MM * np.cos(a), COIN_RADIUS_MM * np.sin(a)
        return ([self.x0, self.x1, self.x1, self.x0, self.x0],
                [self.y0, self.y0, self.y1, self.y1, self.y0])

    def spots(self):
        if self.mount == 'bare':
            return BARE_SPOTS
        p = self.pad
        return [('centre (over the coin)', (0.0, 0.0)),
                ('+X end', (p['+X end'], 0.0)),
                ('-X end', (-p['-X end'], 0.0)),
                ('+Y side', (0.0, p['+Y side'])),
                ('-Y side', (0.0, -p['-Y side']))]


def provisional_layout(region, n=NUM_CH):
    """Channels evenly on a ring; used only until --map has been run."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
    rx, ry = 0.6 * (region.x1 - region.x0) / 2, 0.6 * (region.y1 - region.y0) / 2
    cx, cy = (region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2
    pos = np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])
    return pos, np.ones(n)


def surface_heights(heights, pos, X, Y, spread):
    """Sum of a smooth bump per channel, centred on its spot, as tall as its change."""
    d2 = (X[..., None] - pos[:, 0]) ** 2 + (Y[..., None] - pos[:, 1]) ** 2
    return (np.exp(-d2 / (2 * spread ** 2)) * heights).sum(axis=-1)


# =========================
# Data sources
# =========================
def recent_deltas(sensor, seconds):
    """(N, ch) raw changes from the last `seconds`, newest last."""
    with sensor.lock:
        rows = list(sensor.history)
    if not rows:
        return np.zeros((0, sensor.num_ch))
    t_end = rows[-1][0]
    return np.array([r[2] for r in rows if r[0] >= t_end - seconds])


def rezero(sensor, seconds=0.5):
    """Folds the current reading into the zero offset (call with hands off)."""
    D = recent_deltas(sensor, seconds)
    if len(D):
        sensor.offset = sensor.offset + D.mean(axis=0)
        with sensor.lock:
            sensor.history.clear()
            sensor._recent.clear()          # zero tracking restarts from the new zero


def open_sensor(port, auto_port):
    sensor = CoinFT(port, lambda d: np.zeros(6, dtype=np.float32), auto_port=auto_port, track_zero=True)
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
    if sensor.num_ch != NUM_CH:
        print(f"Note: this board sends {sensor.num_ch} channels (expected {NUM_CH}).")
    return sensor


class FakeSensor:
    """Stands in for the CoinFT: a press that slowly circles the coin."""

    def __init__(self, pos, region):
        self.num_ch = len(pos)
        self.pos = pos
        self.rx, self.ry = 0.6 * (region.x1 - region.x0) / 2, 0.6 * (region.y1 - region.y0) / 2
        self.cx, self.cy = (region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2
        self.width2 = (region.spread * 1.4) ** 2
        self.lock = threading.Lock()
        self.history = deque(maxlen=2000)
        self.offset = np.zeros(self.num_ch)
        self.running = True
        self.connected = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        rng = np.random.default_rng(0)
        t0 = time.time()
        while self.running:
            t = time.time() - t0
            press = np.array([self.cx + self.rx * np.cos(0.6 * t), self.cy + self.ry * np.sin(0.6 * t)])
            depth = 150 * np.sin(0.9 * t)          # positive = press, negative = pull apart
            d2 = ((self.pos - press) ** 2).sum(axis=1)
            delta = depth * np.exp(-d2 / self.width2) + rng.normal(0, 2, self.num_ch) - self.offset
            with self.lock:
                self.history.append((time.time(), None, delta))
            time.sleep(0.005)

    def stop(self):
        self.running = False


# =========================
# --map
# =========================
def countdown(msg, seconds):
    end = time.time() + seconds
    while (left := end - time.time()) > 0:
        print(f"\r  {msg} {left:3.0f} s ", end="", flush=True)
        time.sleep(min(0.2, left))
    print()


def ask(prompt, default):
    s = input(prompt).strip()
    try:
        return float(s) if s else default
    except ValueError:
        print(f"  not a number - using {default:g}")
        return default


def mode_map(port, args):
    if args.mount == 'finger':
        print("Finger pad size: distance from the centre of the coin to each spot you'll press (mm).")
        pad = {k: ask(f"  {k}, mm [{v:g}]: ", v) for k, v in FINGER_DEFAULTS.items()}
        region = Region('finger', pad)
    else:
        region = Region('bare')
    spots = region.spots()
    sensor = open_sensor(port, auto_port=args.port is None)
    where = "on the coin" if args.mount == 'bare' else "on the finger pad"
    print(f"\nYou'll press {len(spots)} spots {where}, one at a time. Use the +X/+Y you marked.\n"
          "Press firmly with a small tip (pencil eraser), straight down, and hold still.\n"
          "The press size doesn't matter much - only WHERE each channel responds most.")
    responses = []
    try:
        for k, (spot, xy) in enumerate(spots, 1):
            banner(f"[{k}/{len(spots)}] HANDS OFF - next: press the {spot.upper()} "
                   f"(x {xy[0]:+.1f} mm, y {xy[1]:+.1f} mm)")
            countdown("hands off...", MAP_REST_S)
            rest = recent_deltas(sensor, 1.0)
            banner(f"[{k}/{len(spots)}] PRESS NOW - {spot.upper()} - and hold")
            countdown("hold...", MAP_PRESS_S)
            held = recent_deltas(sensor, 2.0)
            if len(rest) == 0 or len(held) == 0:
                sys.exit("No data during this step - did the USB drop? Rerun --map.")
            r = held.mean(axis=0) - rest.mean(axis=0)
            responses.append(r)
            print("  change per channel:", " ".join(f"{v:+.0f}" for v in r))
        banner("DONE - release.")
    finally:
        sensor.stop()

    R = np.array(responses)                      # (spots, ch)
    spots_xy = np.array([xy for _, xy in spots])
    A = np.abs(R)
    # A channel that changes the same at every spot has no location: only the extra above its
    # weakest response counts. Its position is the weighted average of the spots, squared so the
    # strongest spots count most.
    W = (A - A.min(axis=0)) ** 2
    total = W.sum(axis=0)
    pos = np.zeros((R.shape[1], 2))
    ok = total > 1e-9
    pos[ok] = (W[:, ok].T @ spots_xy) / total[ok, None]
    strongest = A.argmax(axis=0)
    sign = np.sign(R[strongest, np.arange(R.shape[1])])
    sign[sign == 0] = 1
    noise = sensor.noise_std
    clear = A.max(axis=0) > 5 * noise

    print("\n ch    x mm    y mm   biggest change   at spot              press makes it")
    for c in range(R.shape[1]):
        flag = "" if clear[c] else "   <- weak: barely above noise, position is a guess"
        print(f" {c + 1:2d}  {pos[c, 0]:+6.1f}  {pos[c, 1]:+6.1f}   {A[strongest[c], c]:10.0f}       "
              f"{spots[strongest[c]][0]:18s}   {'go up' if sign[c] > 0 else 'go down'}{flag}")

    out = {
        'mount': args.mount,
        'pad_mm': region.pad if args.mount == 'finger' else None,
        'positions_mm': pos.round(2).tolist(),
        'press_sign': sign.astype(int).tolist(),
        'spots': [{'spot': s, 'xy_mm': list(xy), 'change': r.round(1).tolist()}
                  for (s, xy), r in zip(spots, R)],
        'noise_std': np.round(noise, 2).tolist(),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    path = map_path(args.name, args.mount)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {os.path.relpath(path)} - the live view uses it from now on.")
    if (~clear).sum() > R.shape[1] // 2:
        print("Most channels barely responded: press harder, or check the sensor is streaming properly.")


# =========================
# Live view
# =========================
def mode_live(port, args):
    path = map_path(args.name, args.mount)
    if os.path.exists(path):
        m = json.load(open(path))
        region = Region(args.mount, m.get('pad_mm'))
        pos, sign = np.array(m['positions_mm']), np.array(m['press_sign'], dtype=float)
        layout = f"channel map {os.path.basename(path)} ({m['timestamp']})"
        provisional = False
    else:
        region = Region(args.mount)
        pos, sign = provisional_layout(region)
        layout = f"PROVISIONAL layout - run --mount {args.mount} --map so the shape is where you press"
        provisional = True
    if args.raw_sign:
        sign = np.ones(len(pos))
    print(f"Layout: {layout}")

    if args.fake:
        sensor = FakeSensor(pos, region)
        print("FAKE data - no hardware is being read.")
    else:
        sensor = open_sensor(port, auto_port=args.port is None)
        print(f"Port: {sensor.port}")
    if sensor.num_ch != len(pos):
        sensor.stop()
        sys.exit(f"The channel map has {len(pos)} channels but the board sends {sensor.num_ch}.")
    print("Ready. In the window: z = re-zero (hands off first), q = quit.", flush=True)

    X, Y, outside = region.grid()      # points outside the coin are left blank

    fig = plt.figure(figsize=(9, 8))
    fig.canvas.manager.set_window_title("CoinFT live surface")
    ax = fig.add_subplot(projection='3d')
    ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)')
    ax.set_zlabel('change (counts)' + ('' if args.raw_sign else ', press = up'))
    ax.set_xlim(region.x0, region.x1); ax.set_ylim(region.y0, region.y1)
    if args.mount == 'finger':
        ax.set_box_aspect((3, 1, 1))     # long and narrow, like the finger
    ax.view_init(elev=30, azim=-60)
    what = "bare coin" if args.mount == 'bare' else "finger-mounted"
    title = f"CoinFT live surface - {what}" + ("  (FAKE DATA)" if args.fake else "")
    fig.suptitle(title, fontsize=14)
    fig.text(0.5, 0.92, layout, ha='center', color='red' if provisional else 'gray', fontsize=10)
    status = fig.text(0.02, 0.02, "", fontsize=10, family='monospace')

    # The outline and the channel spots stay on the floor; only the sheet is redrawn.
    ox, oy = region.outline()
    ax.plot(ox, oy, 0, color='k', lw=1)
    ax.scatter(pos[:, 0], pos[:, 1], 0, color='k', s=12)
    for c, (x, y) in enumerate(pos):
        ax.text(x, y, 0, f' {c + 1}', fontsize=8)

    state = {'surf': None, 'zlim': MIN_ZLIM}

    def on_key(event):
        if event.key == 'z' and not args.fake:
            rezero(sensor)
            state['zlim'] = MIN_ZLIM
            print("Re-zeroed.", flush=True)
        elif event.key == 'q':
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)

    def update(_frame):
        D = recent_deltas(sensor, SMOOTH_SECONDS)
        h = sign * D.mean(axis=0) if len(D) else np.zeros(len(pos))
        Z = surface_heights(h, pos, X, Y, region.spread)
        peak = float(np.abs(Z[~outside]).max())
        Z[outside] = np.nan
        state['zlim'] = max(state['zlim'], 1.2 * peak, MIN_ZLIM)   # grows, never jumps back down
        zl = state['zlim']
        if state['surf'] is not None:
            state['surf'].remove()
        state['surf'] = ax.plot_surface(X, Y, Z, cmap='coolwarm', vmin=-zl, vmax=zl,
                                        rstride=1, cstride=1, linewidth=0.3, edgecolor=(0, 0, 0, 0.35))
        ax.set_zlim(-zl, zl)
        top = np.argsort(-np.abs(h))[:3]
        link = "" if sensor.connected else "   USB DISCONNECTED - reconnecting..."
        status.set_text("biggest: " + "  ".join(f"ch{c + 1} {h[c]:+.0f}" for c in top)
                        + f"   (scale +/-{zl:.0f}, z re-zeros)" + link)

    _ani = FuncAnimation(fig, update, interval=80, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()
        print("Closed.")


def main():
    ap = argparse.ArgumentParser(description="Live 3D surface of the CoinFT's raw channels.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    ap.add_argument('--mount', choices=['bare', 'finger'],
                    help="bare = the coin on its own, finger = under a fingertip pad (asked if left out)")
    ap.add_argument('--name', default='coinft',
                    help="Sensor name for the channel map: hardware_configs/<name>_<mount>_channel_map.json")
    ap.add_argument('--raw-sign', action='store_true',
                    help="Show each channel's raw change (some dip when pressed) instead of press = up")
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--map', action='store_true', help="Guided presses to find where each channel sits")
    g.add_argument('--fake', action='store_true', help="Made-up data, no hardware")
    args = ap.parse_args()
    while args.mount is None:
        a = input("Which setup? b = bare coin, f = finger-mounted: ").strip().lower()
        args.mount = {'b': 'bare', 'bare': 'bare', 'f': 'finger', 'finger': 'finger'}.get(a)

    port = args.port or find_port()
    if args.map:
        mode_map(port, args)
    else:
        mode_live(port, args)


if __name__ == '__main__':
    main()

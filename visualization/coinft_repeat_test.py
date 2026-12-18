#!/usr/bin/env python3
"""
Filename: coinft_repeat_test.py
Description: Repeatability test. You place and remove the same weight N times, following timed
             prompts in the plot window, while the CoinFT streams continuously. Afterwards it draws a
             candlestick chart with one candle per placement:

                 open  = reading just after the weight was placed (hand clear)
                 close = reading just before the weight was lifted
                 high / low = extremes while it sat there (lightly smoothed)

             Body height = how much the reading crept while loaded.
             Candle-to-candle scatter = how repeatable placements are.

Each placement is measured against its own zero (the average of the empty readings just before
and just after it), so slow drift over the test cancels out.

Weight conversion uses, in order of preference:
  hardware_configs/<sensor>_scale_raw.json  (this sensor's own model, from coinft_scale.py --collect)
  hardware_configs/<sensor>_scale.json      (generic model x correction factor)
  the generic model's Fz as is

Results (PNG chart, CSV of every placement, and the full raw recording as .npz) are saved to data/.
Load the .npz with numpy: d = np.load(path); d['t'], d['raw'], d['phase_kind'], ...

Usage:
  ./run.sh visualization/coinft_repeat_test.py --mass 100
  ./run.sh visualization/coinft_repeat_test.py --mass 50 --trials 20 --load-seconds 8
"""

import argparse
import csv
import json
import os
import struct
import sys
import threading
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coinft_axis_check import CONFIG_DIR, DEFAULT_SENSOR, find_port, load_model, open_coinft  # noqa: E402
from coinft_scale import predict_raw  # noqa: E402

G = 9.80665
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

START_REST   = 6.0    # initial hands-off period (first zero)
HAND_CLEAR   = 2.0    # ignore this long after PLACE / REMOVE starts: your hand is still moving
EDGE_MARGIN  = 0.3    # ignore this long before the prompt switches
OPEN_CLOSE_S = 0.5    # averaging window for open / close values
SMOOTH_N     = 25     # samples (~0.12 s) of smoothing for high / low


# =========================
# Weight conversion
# =========================
def make_converter(sensor):
    """Returns (function raw_delta[N, ch] -> grams[N], description)."""
    raw_path = os.path.join(CONFIG_DIR, f'{sensor}_scale_raw.json')
    factor_path = os.path.join(CONFIG_DIR, f'{sensor}_scale.json')
    if os.path.exists(raw_path):
        model = json.load(open(raw_path))
        return (lambda d: np.array([predict_raw(model, row) for row in d]),
                f"own weight model (+/-{model['loo_rmse_g']:.1f} g per placement)")

    predict, _ = load_model(sensor)
    factor, desc = 1.0, "generic model, UNCALIBRATED"
    if os.path.exists(factor_path):
        factor = json.load(open(factor_path))['fz_factor']
        desc = f"generic model x correction factor {factor:.3f}"

    def convert(d):
        fz0 = predict(np.zeros(d.shape[1], dtype=np.float32))[2]
        fz = np.array([predict(row.astype(np.float32))[2] for row in d]) - fz0
        return fz * factor / G * 1000        # signed; the sign is fixed up after the test
    convert.signed = True
    return convert, desc


# =========================
# Streaming
# =========================
class Stream:
    def __init__(self, port):
        self.ser, self.packet_size = open_coinft(port)
        self.n_ch = (self.packet_size - 1) // 2
        self.t, self.raw = [], []
        self.lock = threading.Lock()
        self.running = True
        self.error = None

    def start(self):
        self.ser.write(b's')
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        try:
            while self.running:
                if self.ser.read(1) != b'\x02':
                    continue
                d = self.ser.read(self.packet_size)
                if len(d) == self.packet_size and d[-1] == 3:
                    vals = struct.unpack(f'<{self.n_ch}H', d[:-1])
                    with self.lock:
                        self.t.append(time.time())
                        self.raw.append(vals)
        except Exception as e:          # USB drop etc. - reported at the end
            self.error = e

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        try:
            self.ser.write(b'i')
        except Exception:
            pass
        self.ser.close()

    def arrays(self):
        with self.lock:
            return np.array(self.t), np.array(self.raw, dtype=np.float64)


# =========================
# Test sequence
# =========================
class Sequence:
    def __init__(self, trials, load_s, rest_s):
        self.trials, self.load_s, self.rest_s = trials, load_s, rest_s
        self.phases = []                       # (kind, trial, t_start, t_end)
        self.status, self.color = "HANDS OFF - zeroing", 'red'
        self.done = False

    def run(self):
        self._phase('rest', 0, START_REST, "HANDS OFF - zeroing", 'red')
        for k in range(1, self.trials + 1):
            print(f"[{k}/{self.trials}] PLACE the weight", flush=True)
            self._phase('load', k, self.load_s, f"[{k}/{self.trials}] PLACE the weight in the center - let go", 'green')
            print(f"[{k}/{self.trials}] REMOVE it", flush=True)
            self._phase('rest', k, self.rest_s, f"[{k}/{self.trials}] REMOVE it - hands off", 'darkorange')
        self.status, self.color = "DONE - close this window to see the candle chart", 'blue'
        self.done = True

    def _phase(self, kind, trial, seconds, text, color):
        t0 = time.time()
        end = t0 + seconds
        while (left := end - time.time()) > 0:
            self.status, self.color = f"{text}   {left:.0f}s", color
            time.sleep(0.05)
        self.phases.append((kind, trial, t0, time.time()))


# =========================
# Analysis
# =========================
def window(t, a, b):
    return (t >= a) & (t <= b)


def analyze(t, raw, phases, convert):
    rests = [p for p in phases if p[0] == 'rest']
    loads = [p for p in phases if p[0] == 'load']

    def zero_of(rest):
        m = window(t, rest[2] + HAND_CLEAR, rest[3] - EDGE_MARGIN)
        return raw[m].mean(axis=0) if m.any() else None

    rows = []
    for (_, k, a, b) in loads:
        before = zero_of(rests[k - 1])                    # rest before this load
        after = zero_of(rests[k]) if k < len(rests) else None
        zeros = [z for z in (before, after) if z is not None]
        m = window(t, a + HAND_CLEAR, b - EDGE_MARGIN)
        if not zeros or m.sum() < 20:
            rows.append(None)
            continue
        zero = np.mean(zeros, axis=0)
        tt = t[m]
        g = convert(raw[m] - zero)
        rows.append({'trial': k, 't': tt, 'g': g,
                     'drift_counts': float(np.max(np.abs(after - before))) if after is not None else np.nan})

    valid = [r for r in rows if r is not None]
    if getattr(convert, 'signed', False) and valid:
        sign = np.sign(np.median(np.concatenate([r['g'] for r in valid]))) or 1.0
        for r in valid:
            r['g'] = r['g'] * sign

    for r in valid:
        g, tt = r['g'], r['t']
        k = max(1, SMOOTH_N)
        gs = np.convolve(g, np.ones(k) / k, mode='valid') if len(g) > k else g
        r['open'] = float(g[tt <= tt[0] + OPEN_CLOSE_S].mean())
        r['close'] = float(g[tt >= tt[-1] - OPEN_CLOSE_S].mean())
        r['high'] = float(gs.max())
        r['low'] = float(gs.min())
        r['mean'] = float(g.mean())
    return rows


def plot_candles(rows, mass, desc, out_png):
    valid = [r for r in rows if r is not None]
    means = np.array([r['mean'] for r in valid])
    fig, ax = plt.subplots(figsize=(11, 6))
    for r in valid:
        x = r['trial']
        up = r['close'] >= r['open']
        color = 'tab:green' if up else 'tab:red'
        ax.vlines(x, r['low'], r['high'], color=color, lw=1.5)
        lo, hi = sorted((r['open'], r['close']))
        ax.add_patch(Rectangle((x - 0.3, lo), 0.6, max(hi - lo, 1e-3), facecolor=color,
                               edgecolor=color, alpha=0.8))
    if mass is not None:
        ax.axhline(mass, color='black', ls='--', lw=1.2, label=f'true mass {mass:g} g')
    ax.axhline(means.mean(), color='tab:blue', lw=1, label=f'average {means.mean():.1f} g')
    ax.axhspan(means.mean() - means.std(), means.mean() + means.std(), color='tab:blue', alpha=0.1,
               label=f'+/-1 std ({means.std():.1f} g)')
    ax.set_xticks([r['trial'] for r in valid])
    ax.set_xlabel('Placement')
    ax.set_ylabel('Measured weight (g)')
    title = f"CoinFT repeatability: {len(valid)} placements"
    if mass is not None:
        err = means.mean() - mass
        title += f" of {mass:g} g  |  bias {err:+.1f} g ({100 * err / mass:+.1f}%), spread +/-{means.std():.1f} g"
    ax.set_title(title)
    ax.text(0.01, 0.01, f"Green: reading rose while loaded, red: fell (creep).  Conversion: {desc}",
            transform=ax.transAxes, fontsize=8, color='gray')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    return fig


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser(description="Place/remove a weight N times and plot a candlestick chart.")
    ap.add_argument('--mass', type=float, default=None, help="True mass in grams (draws a reference line)")
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--load-seconds', type=float, default=6.0, help="How long each placement lasts")
    ap.add_argument('--rest-seconds', type=float, default=6.0, help="How long between placements")
    ap.add_argument('--port', default=None)
    ap.add_argument('--sensor', default=DEFAULT_SENSOR)
    args = ap.parse_args()
    if args.load_seconds < HAND_CLEAR + 2 or args.rest_seconds < HAND_CLEAR + 2:
        sys.exit(f"--load-seconds and --rest-seconds must be at least {HAND_CLEAR + 2:g}")

    convert, desc = make_converter(args.sensor)
    port = args.port or find_port()
    stream = Stream(port)
    total = START_REST + args.trials * (args.load_seconds + args.rest_seconds)
    print(f"Port: {port}   Conversion: {desc}")
    print(f"{args.trials} placements, {args.load_seconds:g} s on / {args.rest_seconds:g} s off "
          f"(about {total / 60:.1f} min). Follow the title of the plot window.")
    stream.start()
    seq = Sequence(args.trials, args.load_seconds, args.rest_seconds)
    threading.Thread(target=seq.run, daemon=True).start()

    # --- live view: raw channel change vs. the first second of data ---
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.subplots_adjust(top=0.85)
    title = fig.suptitle("", fontsize=15, fontweight='bold')
    line, = ax.plot([], [], lw=1)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Total raw change (counts)')
    ax.grid(True, alpha=0.3)
    ref = {}

    def update(_):
        title.set_text(seq.status)
        title.set_color(seq.color)
        t, raw = stream.arrays()
        if len(t) < 50:
            return
        if 'z' not in ref:
            ref['z'], ref['t0'] = raw[:40].mean(axis=0), t[0]
        s = (raw - ref['z']).sum(axis=1)
        line.set_data(t - ref['t0'], s)
        ax.set_xlim(max(0, t[-1] - ref['t0'] - 40), t[-1] - ref['t0'] + 1)
        ax.relim(); ax.autoscale_view(scalex=False)

    _ani = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
    plt.show()
    stream.stop()

    if stream.error:
        print(f"!! Streaming stopped early: {stream.error}")
    if not seq.phases or not any(p[0] == 'load' for p in seq.phases):
        print("Test window closed before any placement finished - nothing to analyze.")
        return
    if not seq.done:
        print("Window closed early - analyzing the placements completed so far.")

    t, raw = stream.arrays()
    os.makedirs(DATA_DIR, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = f"{args.mass:g}g_" if args.mass else ""
    # Full raw recording, for offline analysis (creep curves, drift, settle time, refitting)
    out_npz = os.path.join(DATA_DIR, f'repeat_test_{tag}{stamp}_raw.npz')
    np.savez_compressed(out_npz, t=t, raw=raw, mass=np.nan if args.mass is None else args.mass,
                        phase_kind=np.array([p[0] for p in seq.phases]),
                        phase_trial=np.array([p[1] for p in seq.phases]),
                        phase_start=np.array([p[2] for p in seq.phases]),
                        phase_end=np.array([p[3] for p in seq.phases]))
    print(f"Raw recording saved: {os.path.relpath(out_npz)}")
    rows = analyze(t, raw, seq.phases, convert)
    valid = [r for r in rows if r is not None]
    if not valid:
        print("No usable placements.")
        return

    print(f"\n{'#':>3} {'open':>8} {'close':>8} {'high':>8} {'low':>8} {'mean':>8}   drift(counts)")
    for r in valid:
        print(f"{r['trial']:>3} {r['open']:8.1f} {r['close']:8.1f} {r['high']:8.1f} {r['low']:8.1f} "
              f"{r['mean']:8.1f}   {r['drift_counts']:.0f}")
    means = np.array([r['mean'] for r in valid])
    creep = np.array([r['close'] - r['open'] for r in valid])
    print(f"\nAverage {means.mean():.1f} g, spread (std) {means.std():.1f} g, "
          f"range {means.min():.1f}-{means.max():.1f} g")
    print(f"Creep while loaded: {creep.mean():+.1f} g on average")
    if args.mass:
        err = means.mean() - args.mass
        print(f"Bias vs true {args.mass:g} g: {err:+.1f} g ({100 * err / args.mass:+.1f}%)")

    out_png = os.path.join(DATA_DIR, f'repeat_test_{tag}{stamp}.png')
    out_csv = os.path.join(DATA_DIR, f'repeat_test_{tag}{stamp}.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['trial', 'open_g', 'close_g', 'high_g', 'low_g', 'mean_g', 'zero_drift_counts', 'true_g'])
        for r in valid:
            w.writerow([r['trial'], r['open'], r['close'], r['high'], r['low'], r['mean'],
                        r['drift_counts'], args.mass or ''])
    plot_candles(rows, args.mass, desc, out_png)
    print(f"\nSaved: {os.path.relpath(out_png)}\n       {os.path.relpath(out_csv)}")
    plt.show()


if __name__ == '__main__':
    main()

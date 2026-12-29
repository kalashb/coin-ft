#!/usr/bin/env python3
"""
Filename: coinft_sanity.py
Description: Guided full sanity check of one CoinFT, then a pass/fail report page.

The checks
  1 Press        pressing down is seen
  2 Pull         pulling the two PCBs apart is seen, and looks like the opposite of a press
  3 Twist        counter-clockwise and clockwise are seen, and are opposites
  4 Shear        sliding the top PCB over the bottom one in +x, -x, +y, -y is seen; opposites mirror
  5 Magnitude    more load reads bigger: 50 / 100 / 150 g presses, and firm > light for the rest
  6 Empty        5 min with nothing on it: how far it drifts, and whether a live view would show a
                 false load (raw, and with the live views' zero tracking)
  7 Constant     100 g left on for 5 min: does the reading creep, does anything show up elsewhere

How it judges (raw channels, so it works before pull and shear are calibrated)
  - responds:    the change is well above the noise
  - repeatable:  repeats of the same load have the same pattern (match >= 90%)
  - opposites:   opposite directions give mirror patterns. Hand loads always press a bit too, so for
                 twist and shear the press pattern is removed before comparing.
  - distinct:    different modes give different patterns
  The pass marks are written in THRESHOLDS below and on the page; they are a first proposal.

Loads
  Each mode asks once: weights (type the grams, e.g. 50,100) or by hand (Enter: light, then firm).
  Every load is  empty -> load -> empty  (drift cancels). A load that drifts or barely registers is
  offered a redo on the spot. Progress is saved after each load; rerun the same command to continue.
  Hand loads are hands-free: a countdown (with a beep) starts each one, no Enter, and a bad one is
  redone by itself up to 3 tries, then kept and flagged. --enter brings back the Enter prompts.
  Keys typed by accident are thrown away before every question.

Usage:
  ./run.sh visualization/coinft_sanity.py --session coinA_sanity
  ./run.sh visualization/coinft_sanity.py --session coinA_quick --quick                 # ~5 min try-out
  ./run.sh visualization/coinft_sanity.py --session coinA_sanity --only press,twist     # some checks
  ./run.sh visualization/coinft_sanity.py --report coinA_sanity                         # page only
Saves data/sanity/<session>.json and data/sanity/<session>.html (copy the page to docs/ to share).
"""

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from coinft_axis_check import CONFIG_DIR, TRACK_SMALL, TRACK_STEADY, TRACK_TC_S, find_port  # noqa: E402
from coinft_grid_session import (GET_ON_S, LOAD_S, MAX_DRIFT, SETTLE_S, EMPTY_S,  # noqa: E402
                                 open_sensor, pattern_match, window_mean)

SANITY_DIR = os.path.join(HERE, '..', 'data', 'sanity')
REPEATS = 3
LONG_S = 300.0
PRESS_DEFAULT, HAND_DEFAULT = '50,100,150', ['light', 'firm']


def set_quick():
    """--quick: one repeat, one level, 30 s long recordings (~5 min). A try-out, not a full check."""
    global REPEATS, LONG_S, PRESS_DEFAULT, HAND_DEFAULT
    REPEATS, LONG_S, PRESS_DEFAULT, HAND_DEFAULT = 1, 30.0, '100', ['firm']
BIN_S = 0.1                     # long recordings are kept as 0.1 s averages
HANDS_FREE = True               # hand loads run on a countdown, no Enter (both hands stay on the coin)
READY_S = 4                     # hands-free: countdown before each hand load
AUTO_TRIES = 3                  # hands-free: a bad load is redone by itself up to this many tries, then kept and flagged
CONST_GRAMS = 100.0

# (key, mode, direction, what to do, how to do it by hand)
LOADS = [
    ('press', 'press', '+', "PRESS DOWN at the centre", "weights: place on the centre"),
    ('pull', 'pull', '+', "PULL the top PCB straight UP (apart)", "hand: lift the top straight up"),
    ('twist_ccw', 'twist', 'ccw', "TWIST COUNTER-CLOCKWISE (looking down at the pressing face)", ""),
    ('twist_cw', 'twist', 'cw', "TWIST CLOCKWISE (looking down at the pressing face)", ""),
    ('shear_px', 'shear', '+x', "SLIDE the top PCB toward +x", ""),
    ('shear_nx', 'shear', '-x', "SLIDE the top PCB toward -x", ""),
    ('shear_py', 'shear', '+y', "SLIDE the top PCB toward +y", ""),
    ('shear_ny', 'shear', '-y', "SLIDE the top PCB toward -y", ""),
]
MODES = ['empty', 'press', 'pull', 'twist', 'shear', 'constant']
OPPOSITES = [('press', 'pull'), ('twist_ccw', 'twist_cw'), ('shear_px', 'shear_nx'), ('shear_py', 'shear_ny')]
THRESHOLDS = {
    'responds_x_noise': 20,         # load size (sum of |changes|) above 20 x one channel's noise
    'repeat_match': 0.90,           # pattern match between repeats
    'opposite_max_cos': -0.5,       # opposite directions: pattern correlation at most -50%
    'distinct_max_cos': 0.90,       # two different loads: pattern correlation below 90%
    'linear_r2': 0.95,              # press size vs grams
    'empty_drift_counts_per_s': 0.5,  # mean channel drift, raw
    'empty_false_press': 0.05,      # with zero tracking: biggest false push, as a share of a 100 g press
    'constant_creep_pct': 5.0,      # reading change over 5 min under 100 g
}


def path(name, ext='json'):
    return os.path.join(SANITY_DIR, f'{name}.{ext}')


def save(sess):
    os.makedirs(SANITY_DIR, exist_ok=True)
    tmp = path(sess['session']) + '.tmp'
    json.dump(sess, open(tmp, 'w'), indent=1)
    os.replace(tmp, path(sess['session']))


# =========================
# Guided session
# =========================
def parse_plan(txt, hand_ok):
    """'50,100' -> [50.0, 100.0]; 'firm' / 'light, firm' -> ['firm'] / ['light', 'firm']; anything else -> None."""
    plan = []
    for tok in (t.strip().lower().rstrip('g').strip() for t in txt.split(',') if t.strip()):
        if hand_ok and tok in ('light', 'firm'):
            plan.append(tok)
        else:
            try:
                plan.append(float(tok))
            except ValueError:
                return None
    return plan or None


def flush_keys():
    """Throws away keys typed into the terminal but not yet read."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


class Session:
    def __init__(self, sensor, sess, only):
        self.s, self.sess, self.only = sensor, sess, only
        self.status, self.color = "starting", 'gray'

    def ask(self, msg):
        self.status = msg.splitlines()[-1]
        flush_keys()                    # drop keys pressed by accident (an elbow) before the question
        return input(f"\n{msg}\n  > ")

    def countdown(self, what):
        """Hands-free start of a hand load: shows what is next and counts down, no Enter."""
        for k in range(READY_S, 0, -1):
            self.say(f"NEXT: {what}  -  get ready {k}", 'gray')
            print('\a', end='', flush=True)
            time.sleep(1.0)

    def say(self, msg, color=None):
        self.status = msg
        self.color = color or self.color
        print(f"  {msg}", flush=True)

    def empty(self):
        time.sleep(SETTLE_S)
        z, _ = window_mean(self.s, time.time(), EMPTY_S)
        return z

    # ---- one load, with redo ----
    def one(self, key, todo, level, grams, rep, n, total, z_prev):
        tries = 0
        while True:
            tries += 1
            tag = f"[{n}/{total}] {todo}  -  {level}, repeat {rep}"
            self.color = 'green'
            if grams:
                self.ask(f"{tag}\nPut the {grams:g} g on (hang it if it is on a thread), let go, then Enter.")
                time.sleep(SETTLE_S)
                load, noise = window_mean(self.s, time.time(), LOAD_S)
                self.color = 'red'
                self.ask("Take the weight off, hands off, then Enter.")
            else:
                if HANDS_FREE:
                    print(f"\n{tag}" + (f"  (try {tries})" if tries > 1 else ""))
                    self.countdown(f"{todo} ({level})")
                else:
                    self.ask(f"{tag}\nGet ready. Press Enter, then do it ({level}) and HOLD until RELEASE.")
                print('\a', end='', flush=True)
                self.say(f"{todo} ({level}) - HOLD", 'green')
                time.sleep(GET_ON_S)
                load, noise = window_mean(self.s, time.time(), LOAD_S)
                self.say("RELEASE - hands off", 'red')
            z_next = self.empty()
            change = load - (z_prev + z_next) / 2
            drift = float(np.abs(z_next - z_prev).mean())
            size = float(np.abs(change).sum())
            z_prev = z_next
            problems = []
            if size < THRESHOLDS['responds_x_noise'] * float(np.median(noise)):
                problems.append(f"small change ({size:.0f} counts) - did it register?")
            if drift > MAX_DRIFT or drift > 0.2 * size:
                problems.append(f"drift {drift:.0f} counts between the empty readings")
            if not problems:
                break
            print("  !! " + "; ".join(problems))
            if HANDS_FREE and not grams:
                if tries >= AUTO_TRIES:
                    print(f"  kept after {tries} tries, marked as flagged")
                    break
                self.say("Not good - redoing it. Hands off.", 'red')
                z_prev = self.empty()
                continue
            if (self.ask("Redo now? Enter = redo (hands off first), k = keep") or '').strip().lower() == 'k':
                break
            z_prev = self.empty()
        rec = {'key': key, 'level': level, 'grams': grams, 'repeat': rep, 'change': np.round(change, 2).tolist(),
               'noise': np.round(noise, 2).tolist(), 'drift': round(drift, 2), 'tries': tries,
               'flagged': problems or None,
               'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        same = [np.array(r['change']) for r in self.sess['loads'] if r['key'] == key and r['level'] == level]
        match = f", pattern match with earlier repeats {pattern_match(same + [change]) * 100:.0f}%" if same else ""
        print(f"  saved: size {size:.0f} counts, drift {drift:.1f}{match}")
        return rec, z_prev

    # ---- a 5 minute recording ----
    def long(self, kind):
        z_before = None
        if kind == 'constant':
            self.ask("CONSTANT LOAD, step 1: nothing on the coin, hands off, then Enter (empty reading).")
            z_before = self.empty()
            self.ask(f"CONSTANT LOAD, step 2: put {CONST_GRAMS:g} g on the centre, let go, hands away, then Enter.\n"
                     f"It records {LONG_S:.0f} s. Do not touch the bench.")
        else:
            self.ask(f"EMPTY: nothing on the coin, hands away, then Enter.\n"
                     f"It records {LONG_S:.0f} s. Do not touch the bench.")
        time.sleep(SETTLE_S)
        t0, last, bins = time.time(), time.time(), []
        acc = []
        while time.time() - t0 < LONG_S:
            time.sleep(BIN_S)
            with self.s.lock:
                rows = [r for r in self.s.history if r[0] > last]
            if rows:
                last = rows[-1][0]
                bins.append(np.mean([r[2] for r in rows], axis=0))
            left = LONG_S - (time.time() - t0)
            self.say(f"{kind.upper()} - recording, {left:4.0f} s left, do not touch", 'red' if kind == 'empty' else 'green')
            if not self.s.connected:
                raise RuntimeError("USB disconnected during the recording")
        z_after = None
        if kind == 'constant':
            self.ask("Done. Take the weight off, hands off, then Enter (empty reading).")
            z_after = self.empty()
        rec = {'bin_s': BIN_S, 'trace': np.round(np.array(bins), 2).tolist(),
               'empty_before': None if z_before is None else np.round(z_before, 2).tolist(),
               'empty_after': None if z_after is None else np.round(z_after, 2).tolist(),
               'noise': np.round(self.s.noise_std, 2).tolist(), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        print(f"  saved {len(bins)} samples ({len(bins) * BIN_S:.0f} s)")
        return rec

    def run(self):
        sess = self.sess
        try:
            for mode in MODES:
                if self.only and mode not in self.only:
                    continue
                if mode in ('empty', 'constant'):
                    if mode in sess['long']:
                        continue
                    sess['long'][mode] = self.long(mode)
                    save(sess)
                    continue
                keys = [L for L in LOADS if L[1] == mode]
                plan = sess['plan'].get(mode)
                while plan is None:
                    if mode == 'press':
                        txt = self.ask(f"PRESS uses known weights at the centre. Which? (Enter = {PRESS_DEFAULT})")
                        plan = parse_plan(txt or PRESS_DEFAULT, hand_ok=False)
                    else:
                        txt = self.ask(f"{mode.upper()}: weights in grams (e.g. 50,100) or by hand "
                                       f"(light, firm or both; Enter = {', '.join(HAND_DEFAULT)})?")
                        plan = parse_plan(txt, hand_ok=True) if txt.strip() else list(HAND_DEFAULT)
                    if plan is None:
                        print("  Didn't understand that - type grams like 50,100" +
                              (", or light / firm / light,firm, or just Enter." if mode != 'press' else ", or just Enter."))
                    sess['plan'][mode] = plan
                    save(sess)
                todo = [(L, lev, rep) for rep in range(1, REPEATS + 1) for lev in plan for L in keys
                        if not any(r['key'] == L[0] and r['level'] == str(lev) and r['repeat'] == rep for r in sess['loads'])]
                if not todo:
                    continue
                print(f"\n=== {mode.upper()}: {len(todo)} loads ===")
                self.ask("Hands off the coin, then Enter (it takes an empty reading).")
                z = self.empty()
                for n, (L, lev, rep) in enumerate(todo, 1):
                    grams = lev if isinstance(lev, float) else None
                    level = f"{lev:g} g" if grams else lev
                    rec, z = self.one(L[0], L[3], level, grams, rep, n, len(todo), z)
                    rec['level'] = str(lev)
                    sess['loads'].append(rec)
                    save(sess)
            self.say("All done - the report is being made.", 'blue')
        except (EOFError, KeyboardInterrupt):
            self.say("Stopped - progress is saved; rerun the same command to continue.")
        except RuntimeError as e:
            self.say(f"Stopped: {e}. Progress is saved; rerun to continue.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.say(f"Stopped by an error ({e.__class__.__name__}). Progress is saved; rerun to continue.")
        self.done = True


def live_window(sensor, guide):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.canvas.manager.set_window_title("CoinFT sanity check")
    bars = ax.bar(range(1, 13), np.zeros(12), color='#0b4f8a')
    ax.set_xticks(range(1, 13)); ax.set_xlabel('channel'); ax.set_ylabel('change from zero (counts)')
    ax.axhline(0, color='k', lw=0.8)
    status = fig.text(0.5, 0.93, "", ha='center', fontsize=18, weight='bold', wrap=True)
    st = {'y': 20.0}

    def update(_):
        with sensor.lock:
            rows = list(sensor.history)[-40:]
        if rows:
            d = np.mean([r[2] for r in rows], axis=0)
            for b, v in zip(bars, d):
                b.set_height(v)
            st['y'] = max(st['y'], 1.2 * float(np.abs(d).max()))
            ax.set_ylim(-st['y'], st['y'])
        status.set_text(guide.status)
        status.set_color({'red': '#c1121f', 'green': '#1d7a3a', 'blue': '#0b4f8a'}.get(guide.color, 'gray'))
        if getattr(guide, 'done', False):
            plt.close(fig)
    fig.subplots_adjust(top=0.86)
    ani = FuncAnimation(fig, update, interval=150, cache_frame_data=False)
    plt.show()
    return ani


# =========================
# Analysis
# =========================
def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def track_offline(trace, noise, bin_s):
    """The live views' zero tracking (coinft_axis_check) replayed on 0.1 s averages."""
    win = max(1, int(round(0.5 / bin_s)))
    off = np.zeros(trace.shape[1])
    out = np.empty_like(trace)
    for i, row in enumerate(trace):
        d = row - off
        out[i] = d
        R = trace[max(0, i - win + 1):i + 1] - off
        if i >= win - 1 and (np.abs(R.mean(0)) < TRACK_SMALL * noise).all() and (R.std(0) < TRACK_STEADY * noise).all():
            off = off + d * bin_s / TRACK_TC_S
    return out


def load_model(name):
    p = os.path.join(CONFIG_DIR, f'{name}_linear.json')
    return np.array(json.load(open(p))['W']) if os.path.exists(p) else None


def analyze(sess, model_name):
    T = THRESHOLDS
    W = load_model(model_name)
    flagged = [r for r in sess['loads'] if r.get('flagged')]
    loads = [r for r in sess['loads'] if not r.get('flagged')]   # bad tries are listed, not judged
    res = {'checks': [], 'loads': {}, 'thresholds': T, 'model': model_name if W is not None else None,
           'flagged': [f"{r['key']} {r['level']} repeat {r['repeat']}: {'; '.join(r['flagged'])}" for r in flagged]}

    def group(key, level=None):
        return [np.array(r['change']) for r in loads if r['key'] == key and (level is None or r['level'] == level)]

    # Press pattern (to remove the press part of hand loads)
    P = group('press')
    p_hat = None
    if P:
        m = np.mean([v / np.linalg.norm(v) for v in P], axis=0)
        p_hat = m / np.linalg.norm(m)

    def no_press(v):
        return v - (v @ p_hat) * p_hat if p_hat is not None else v

    # Per load type
    for key, mode, d, todo, _ in LOADS:
        rows = [r for r in loads if r['key'] == key]
        if not rows:
            continue
        levels = list(dict.fromkeys(r['level'] for r in rows))
        info = {'mode': mode, 'dir': d, 'todo': todo, 'levels': []}
        for lev in levels:
            V = group(key, lev)
            noise = np.median([np.median(r['noise']) for r in rows if r['level'] == lev])
            sizes = [float(np.abs(v).sum()) for v in V]
            info['levels'].append({'level': lev, 'n': len(V), 'sizes': [round(s) for s in sizes],
                                   'size': round(float(np.median(sizes))),
                                   'match': round(pattern_match(V), 3) if len(V) > 1 else None,
                                   'responds': bool(np.median(sizes) > T['responds_x_noise'] * noise),
                                   'mean': np.round(np.mean(V, axis=0), 1).tolist(),
                                   'press_share': round(float(np.mean([abs(v @ p_hat) / np.linalg.norm(v) for v in V])), 2)
                                   if p_hat is not None and mode != 'press' else None})
        V = group(key)
        info['pattern'] = np.round(np.mean([v / np.abs(v).sum() for v in V], axis=0), 4).tolist()
        info['pattern_np'] = np.round(np.mean([no_press(v) / max(np.abs(v).sum(), 1e-9) for v in V], axis=0), 4).tolist()
        res['loads'][key] = info

    def add(n, name, status, detail):
        res['checks'].append({'n': n, 'name': name, 'status': status, 'detail': detail})

    L = res['loads']
    # 1-4: directions
    for n, (name, keys) in enumerate([('Press', ['press']), ('Pull', ['pull']),
                                      ('Twist', ['twist_ccw', 'twist_cw']),
                                      ('Shear', ['shear_px', 'shear_nx', 'shear_py', 'shear_ny'])], 1):
        have = [k for k in keys if k in L]
        if not have:
            add(n, name, 'not run', '')
            continue
        lv = [x for k in have for x in L[k]['levels']]
        resp = all(x['responds'] for x in lv)
        rep = [x['match'] for x in lv if x['match'] is not None]
        rep_ok = all(m >= T['repeat_match'] for m in rep)
        notes = [f"responds: {'yes' if resp else 'NO'}",
                 f"repeats match {min(rep) * 100:.0f}-{max(rep) * 100:.0f}%" if rep else "one repeat only"]
        ok = resp and rep_ok
        # opposite pairs belonging to this check: pull vs press as is; twist and shear without the press part
        pairs = {'Pull': [('press', 'pull', False)], 'Twist': [('twist_ccw', 'twist_cw', True)],
                 'Shear': [('shear_px', 'shear_nx', True), ('shear_py', 'shear_ny', True)]}.get(name, [])
        for a, b, remove_press in pairs:
            if a not in L or b not in L:
                continue
            k = 'pattern_np' if remove_press else 'pattern'
            c = cos(np.array(L[a][k]), np.array(L[b][k]))
            res.setdefault('opposites', {})[f'{a}|{b}'] = round(c, 3)
            ok = ok and c <= T['opposite_max_cos']
            notes.append(f"{L[a]['mode']} {L[a]['dir']} vs {L[b]['mode']} {L[b]['dir']}: {c * 100:+.0f}% (mirror = -100%)"
                         .replace('press + vs pull +', 'press vs pull'))
        add(n, name, 'pass' if ok else 'check', '; '.join(notes))

    # distinct modes
    keys = list(L)
    M = np.array([[cos(np.array(L[a]['pattern']), np.array(L[b]['pattern'])) for b in keys] for a in keys])
    res['similarity'] = {'keys': keys, 'M': np.round(M, 3).tolist()}

    # 5: magnitude
    notes, ok = [], True
    if 'press' in L:
        g = [(float(x['level']), x['size']) for x in L['press']['levels'] if x['level'].replace('.', '').isdigit()]
        if len(g) >= 2:
            g.sort()
            gx, sy = np.array(g).T
            mono = bool(np.all(np.diff(sy) > 0))
            a, b = np.polyfit(gx, sy, 1)
            r2 = 1 - ((sy - (a * gx + b)) ** 2).sum() / max(((sy - sy.mean()) ** 2).sum(), 1e-9)
            res['press_line'] = {'grams': gx.tolist(), 'size': sy.tolist(), 'slope': round(a, 3), 'r2': round(r2, 4)}
            ok = ok and mono and r2 >= T['linear_r2']
            notes.append(f"press {', '.join(f'{x:g} g {y:.0f}' for x, y in g)} counts: "
                         f"{'rises' if mono else 'NOT rising'}, straight line R² {r2:.3f}")
    for k, v in L.items():
        lv = {x['level']: x['size'] for x in v['levels']}
        if 'light' in lv and 'firm' in lv:
            good = lv['firm'] > lv['light']
            ok = ok and good
            notes.append(f"{k}: firm {lv['firm']} vs light {lv['light']}{'' if good else ' (NOT bigger)'}")
    add(5, 'Magnitude', ('pass' if ok else 'check') if notes else 'not run',
        '; '.join(notes) or 'needs two or more load sizes (the full run, or --quick with weights 50,100)')

    # 6: empty
    E = sess['long'].get('empty')
    if E:
        tr, noise, bs = np.array(E['trace']), np.array(E['noise']), E['bin_s']
        t = np.arange(len(tr)) * bs
        start_offset = float(tr[t < 2].mean())          # built up between the script's zero and the recording
        tr = tr - tr[t < 2].mean(axis=0)                # judge the recording against its own first 2 s
        rate = float(np.polyfit(t, tr.mean(1), 1)[0])
        trk = track_offline(tr, noise, bs)
        ref = L['press']['levels'] if 'press' in L else []
        ref100 = next((x['size'] for x in ref if x['level'] in ('100.0', '100')), None)
        false_raw = float(np.abs(tr.sum(1)).max())
        false_trk = float(np.abs(trk.sum(1)).max())
        res['empty'] = {'t': t[::10].round(1).tolist(), 'raw': tr.mean(1)[::10].round(2).tolist(),
                        'tracked': trk.mean(1)[::10].round(2).tolist(), 'rate': round(rate, 3),
                        'false_raw': round(false_raw), 'false_trk': round(false_trk), 'ref100': ref100}
        ok = abs(rate) <= T['empty_drift_counts_per_s']
        d = f"raw drift {rate:+.2f} counts/s per channel ({rate * 60:+.0f}/min)"
        res['empty']['start_offset'] = round(start_offset, 1)
        if ref100:
            share = false_trk / ref100
            ok = ok and share <= T['empty_false_press']
            d += (f"; biggest false reading with live-view tracking = {share * 100:.1f}% of a 100 g press "
                  f"(raw, untracked: {false_raw / ref100 * 100:.0f}%)")
        d += (f"; measured from the start of the recording (before it began, the reading had already moved "
              f"{start_offset:+.0f} counts/channel since the script's zero - start-up drift)")
        add(6, 'Empty: no false load, no drift', 'pass' if ok else 'check', d)
    else:
        add(6, 'Empty: no false load, no drift', 'not run', '')

    # 7: constant
    Cn = sess['long'].get('constant')
    if Cn:
        tr, bs = np.array(Cn['trace']), Cn['bin_s']
        t = np.arange(len(tr)) * bs
        have_empties = Cn.get('empty_before') is not None and Cn.get('empty_after') is not None
        if have_empties:            # remove drift: straight line between the empty readings before and after
            zb, za = np.array(Cn['empty_before']), np.array(Cn['empty_after'])
            tr = tr - (zb + np.outer(t / max(t[-1], 1e-9), za - zb))
        size = np.abs(tr).sum(1)
        s10 = float(size[(t >= 8) & (t < 12)].mean())
        s_end = float(size[t >= t[-1] - 4].mean())
        creep = (s_end - s10) / max(s10, 1e-9) * 100
        pat_start = tr[(t >= 8) & (t < 12)].mean(0)
        pat_end = tr[t >= t[-1] - 4].mean(0)
        res['constant'] = {'t': t[::10].round(1).tolist(), 'size': size[::10].round(1).tolist(),
                           'creep_pct': round(creep, 2), 'pattern_keep': round(cos(pat_start, pat_end), 4)}
        d = f"reading {s10:.0f} -> {s_end:.0f} counts over {t[-1]:.0f} s ({creep:+.1f}%); " \
            f"pattern stays {cos(pat_start, pat_end) * 100:.1f}% the same"
        if have_empties:
            d += f"; drift removed using empty readings before and after (they differ by {np.abs(za - zb).mean():.0f} counts/channel)"
        else:
            d += "; NO empty readings around it (older session), so this mixes creep with drift"
        ok = abs(creep) <= T['constant_creep_pct']
        if W is not None:
            ft = tr @ W.T
            mz = ft[:, 5]
            fz = -ft[:, 2]
            px = np.where(fz > 0.1, -ft[:, 4] / np.maximum(np.abs(ft[:, 2]), 1e-9) * 1000, np.nan)
            py = np.where(fz > 0.1, ft[:, 3] / np.maximum(np.abs(ft[:, 2]), 1e-9) * 1000, np.nan)
            res['constant'].update(mz_max=round(float(np.nanmax(np.abs(mz[t > 8]))), 3),
                                   point_move_mm=round(float(np.hypot(np.nanmax(px[t > 8]) - np.nanmin(px[t > 8]),
                                                                      np.nanmax(py[t > 8]) - np.nanmin(py[t > 8]))), 2))
            d += (f"; {model_name} model: twist stays within {res['constant']['mz_max']:.2f} of an average twist, "
                  f"press point moves {res['constant']['point_move_mm']:.1f} mm")
        add(7, 'Constant load: no creep, nothing elsewhere', 'pass' if ok else 'check', d)
    else:
        add(7, 'Constant load: no creep, nothing elsewhere', 'not run', '')
    for v in L.values():
        v.pop('pattern_np', None)
    return res


PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CoinFT sanity check</title>
<style>
  :root { --ink:#1d2430; --mute:#5b6472; --line:#d5dae1; --bg:#f6f7f9; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--bg); }
  .page { max-width:1180px; margin:0 auto; padding:20px 28px 40px; }
  h1 { font-size:21px; margin:0 0 2px; } h2 { font-size:16px; margin:26px 0 10px; }
  .sub, .note { color:var(--mute); } .note { font-size:13px; }
  .panel { background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px; }
  table { border-collapse:collapse; width:100%; }
  td, th { text-align:left; padding:8px 10px; border-top:1px solid var(--line); vertical-align:top; }
  th { color:var(--mute); font-weight:600; border-top:0; }
  .pill { display:inline-block; padding:2px 9px; border-radius:20px; font-weight:700; font-size:12px; }
  .pass { background:#dcf3e3; color:#14652f; } .check { background:#fde4d6; color:#a03a0b; } .notrun { background:#eceff3; color:#5b6472; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:12px; }
  .card h3 { font-size:14px; margin:0 0 4px; }
  svg text { font-family:system-ui,sans-serif; }
  #tip { position:fixed; pointer-events:none; background:#1d2430; color:#fff; padding:6px 8px; border-radius:6px; font:12px ui-monospace,monospace; white-space:pre; display:none; }
</style></head><body><div class="page">
<h1 id="title"></h1><div class="sub" id="sub"></div>
<h2>The checks</h2>
<div class="panel"><table id="checks"><tr><th>#</th><th>Check</th><th>Result</th><th>Details</th></tr></table>
<p class="note" id="thr"></p></div>
<h2>Every load type <span class="note">(mean change per channel; bars coloured by channel group: ch1/2/9, ch3/4/10, ch5/6/11, ch7/8/12)</span></h2>
<div class="grid" id="loads"></div>
<h2>Are the load types different from each other? <span class="note">(pattern correlation: +100% = same pattern, −100% = mirror image)</span></h2>
<div class="panel" id="sim"></div>
<div id="long"></div>
</div><div id="tip"></div>
<script>
const D = /*DATA*/null;
const $ = id => document.getElementById(id), NS = 'http://www.w3.org/2000/svg';
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const tip = $('tip');
const tipOn = (e, s) => { tip.textContent = s; tip.style.display = 'block'; tip.style.left = e.clientX + 12 + 'px'; tip.style.top = e.clientY + 12 + 'px'; };
const tipOff = () => tip.style.display = 'none';
const GROUPS = [[0,1,8],[2,3,9],[4,5,10],[6,7,11]], COL = ['#2563eb','#e07a10','#15803d','#9333ea'];
const ORDER = GROUPS.flat(), colorOf = c => COL[GROUPS.findIndex(g => g.includes(c))];
$('title').textContent = `CoinFT sanity check: ${D.session}`;
$('sub').textContent = (D.quick ? 'QUICK TRY-OUT (1 repeat, 1 level, 30 s recordings) – not a full check · ' : '') +
  `started ${D.started} · ${D.n_loads} loads` + (D.res.model ? ` · model ${D.res.model}` : '');
const T = $('checks');
D.res.checks.forEach(c => { const r = T.insertRow();
  const cls = c.status === 'pass' ? 'pass' : c.status === 'check' ? 'check' : 'notrun';
  r.innerHTML = `<td>${c.n}</td><td><b>${c.name}</b></td><td><span class="pill ${cls}">${c.status === 'check' ? 'LOOK' : c.status.toUpperCase()}</span></td><td>${c.detail || '–'}</td>`; });
const th = D.res.thresholds;
$('thr').textContent = `Pass marks (first proposal): responds = load > ${th.responds_x_noise}× noise; repeats match ≥ ${th.repeat_match * 100}%; ` +
  `opposites correlate ≤ ${th.opposite_max_cos * 100}% (twist and shear compared after removing the press pattern, since hand loads also press); ` +
  `press vs grams R² ≥ ${th.linear_r2}; empty drift ≤ ${th.empty_drift_counts_per_s} counts/s and false reading ≤ ${th.empty_false_press * 100}% of a 100 g press (with the live views' zero tracking); ` +
  `constant-load creep ≤ ${th.constant_creep_pct}% over 5 min. LOOK = worth a closer look, not necessarily broken.`;
function bars(vals, w, h) {
  const s = el('svg', { width: w, height: h }); const m = Math.max(1, ...vals.map(Math.abs)), z = h / 2, bw = (w - 10) / 12;
  el('line', { x1: 4, x2: w - 4, y1: z, y2: z, stroke: '#c8ced6' }, s);
  ORDER.forEach((c, j) => { const hh = Math.abs(vals[c]) / m * (z - 3);
    el('rect', { x: 5 + j * bw, y: vals[c] >= 0 ? z - hh : z, width: bw - 2, height: Math.max(hh, 0.6), fill: colorOf(c) }, s); });
  s.addEventListener('mousemove', e => tipOn(e, ORDER.map(c => `ch${String(c + 1).padStart(2)} ${vals[c].toFixed(0).padStart(6)}`).join('\n')));
  s.addEventListener('mouseleave', tipOff); return s;
}
for (const [k, v] of Object.entries(D.res.loads)) {
  const c = document.createElement('div'); c.className = 'panel card';
  c.innerHTML = `<h3>${v.todo}</h3>`;
  v.levels.forEach(x => { const row = document.createElement('div'); row.style.cssText = 'display:flex;gap:8px;align-items:center;margin:4px 0';
    const lab = document.createElement('div'); lab.className = 'note'; lab.style.width = '96px';
    lab.innerHTML = `${isNaN(+x.level) ? x.level : (+x.level) + ' g'}<br>size ${x.size}` + (x.match !== null ? `<br>match ${Math.round(x.match * 100)}%` : '');
    row.appendChild(lab); row.appendChild(bars(x.mean, 150, 54));
    if (x.press_share !== null) { const ps = document.createElement('div'); ps.className = 'note'; ps.textContent = `${Math.round(x.press_share * 100)}% press-like`; row.appendChild(ps); }
    c.appendChild(row); });
  $('loads').appendChild(c);
}
// similarity matrix
(() => { const S = D.res.similarity; if (!S || !S.keys.length) return; const n = S.keys.length, cs = 46, off = 110;
  const s = el('svg', { width: off + n * cs + 10, height: off + n * cs + 10 });
  const lab = k => D.res.loads[k].mode + ' ' + (D.res.loads[k].dir === '+' ? '' : D.res.loads[k].dir);
  S.keys.forEach((k, i) => {
    el('text', { x: off - 6, y: off + i * cs + cs / 2 + 4, 'text-anchor': 'end', 'font-size': 12 }, s).textContent = lab(k);
    const t = el('text', { x: off + i * cs + cs / 2, y: off - 6, 'font-size': 12, transform: `rotate(-45 ${off + i * cs + cs / 2} ${off - 6})` }, s); t.textContent = lab(k);
    S.keys.forEach((k2, j) => { const v = S.M[i][j], a = Math.abs(v);
      const fill = v >= 0 ? `rgba(193,18,31,${a})` : `rgba(37,99,235,${a})`;
      el('rect', { x: off + j * cs, y: off + i * cs, width: cs - 2, height: cs - 2, fill, stroke: '#e3e7ec' }, s);
      el('text', { x: off + j * cs + cs / 2 - 1, y: off + i * cs + cs / 2 + 4, 'text-anchor': 'middle', 'font-size': 11, fill: a > 0.55 ? '#fff' : '#1d2430' }, s).textContent = Math.round(v * 100); }); });
  $('sim').appendChild(s);
  const p = document.createElement('p'); p.className = 'note';
  p.textContent = 'Raw patterns (press part included). Opposite directions should be strongly blue; different modes should not be strongly red. Hand loads also press, which pulls everything toward red – the checks table compares twist and shear after removing the press pattern.';
  $('sim').appendChild(p); })();
// long recordings
function trace(title, note, t, series, unit) {
  const box = document.createElement('div'); box.innerHTML = `<h2>${title} <span class="note">${note}</span></h2>`;
  const P = document.createElement('div'); P.className = 'panel'; box.appendChild(P);
  const W = 1100, H = 240, L = 50, B = 30, s = el('svg', { width: '100%', viewBox: `0 0 ${W} ${H}` });
  const all = series.flatMap(x => x.y).filter(v => v !== null), lo = Math.min(0, ...all), hi = Math.max(...all, 1), tm = Math.max(...t);
  const X = v => L + v / tm * (W - L - 10), Y = v => H - B - (v - lo) / (hi - lo) * (H - B - 10);
  el('line', { x1: L, x2: W - 10, y1: Y(0), y2: Y(0), stroke: '#c8ced6' }, s);
  for (let k = 0; k <= 5; k++) { const v = lo + (hi - lo) * k / 5; el('text', { x: L - 6, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#5b6472' }, s).textContent = v.toFixed(v > 50 ? 0 : 1); }
  const step = tm > 120 ? 60 : 10;
  for (let v = 0; v <= tm; v += step) el('text', { x: X(v), y: H - 10, 'text-anchor': 'middle', 'font-size': 11, fill: '#5b6472' }, s).textContent = step === 60 ? v / 60 + ' min' : v + ' s';
  series.forEach(x => el('polyline', { points: x.y.map((v, i) => `${X(t[i])},${Y(v)}`).join(' '), fill: 'none', stroke: x.c, 'stroke-width': 2 }, s));
  P.appendChild(s);
  const lg = document.createElement('div'); lg.className = 'note';
  lg.innerHTML = series.map(x => `<span style="color:${x.c}">■</span> ${x.name}`).join(' &nbsp; ') + ` &nbsp; (${unit})`; P.appendChild(lg);
  $('long').appendChild(box);
}
if (D.res.empty) { const e = D.res.empty;
  trace(`Empty, ${Math.round(Math.max(...e.t))} s`, `raw drift ${e.rate} counts/s per channel`, e.t,
        [{ name: 'raw (zero taken once)', y: e.raw, c: '#c1121f' }, { name: 'with the live views\' zero tracking', y: e.tracked, c: '#1d7a3a' }],
        'mean change per channel, counts'); }
if (D.res.constant) { const c = D.res.constant;
  trace(`Constant ${D.const_grams} g, ${Math.round(Math.max(...c.t))} s`, `creep ${c.creep_pct}%`, c.t, [{ name: 'size of the reading', y: c.size, c: '#0b4f8a' }], 'sum of |changes|, counts'); }
</script></body></html>
'''


def report(name, model):
    sess = json.load(open(path(name)))
    res = analyze(sess, model)
    for c in res['checks']:
        print(f" {c['n']}. {c['name']:42} {c['status'].upper():8} {c['detail']}")
    if res['flagged']:
        print(f" Left out ({len(res['flagged'])} flagged): " + ' | '.join(res['flagged']))
    data = {'session': name, 'started': sess.get('started', ''), 'n_loads': len(sess['loads']), 'res': res,
            'quick': bool(sess.get('quick')),
            'const_grams': CONST_GRAMS}
    out = path(name, 'html')
    open(out, 'w').write(PAGE.replace('/*DATA*/null', json.dumps(data)))
    print(f"Page: {os.path.relpath(out)}   (copy to docs/ to share)")
    print(f"Next, the arrow view's model from this run:\n"
          f"  ./run.sh visualization/coinft_sanity_fit.py {name} --name coinA_full\n"
          f"  ./run.sh visualization/coinft_arrows.py --model coinA_full --press-point")


def main():
    ap = argparse.ArgumentParser(description="Guided full sanity check of a CoinFT.")
    ap.add_argument('--session', help="Session name, e.g. coinA_sanity (reuse it to continue)")
    ap.add_argument('--quick', action='store_true',
                    help="~5 min try-out: 1 repeat, 1 level, 30 s empty/constant recordings")
    ap.add_argument('--only', help=f"Some checks only, comma-separated from: {', '.join(MODES)}")
    ap.add_argument('--report', metavar='SESSION', help="Only make the report page")
    ap.add_argument('--model', default='coinA', help="Linear model for the constant-load check (default coinA)")
    ap.add_argument('--port', default=None)
    ap.add_argument('--enter', action='store_true',
                    help="Hand loads wait for Enter (old way) instead of the hands-free countdown")
    args = ap.parse_args()
    if args.enter:
        global HANDS_FREE
        HANDS_FREE = False
    if args.report:
        return report(args.report, args.model)
    if not args.session:
        ap.error("--session is needed (or --report NAME)")
    only = [m.strip() for m in args.only.split(',')] if args.only else None
    if only and set(only) - set(MODES):
        ap.error(f"--only takes: {', '.join(MODES)}")
    sess = (json.load(open(path(args.session))) if os.path.exists(path(args.session)) else
            {'session': args.session, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'plan': {}, 'loads': [], 'long': {},
             'quick': args.quick})
    if sess.get('quick') != args.quick:
        sys.exit(f"Session '{args.session}' was started {'with' if sess.get('quick') else 'without'} --quick. "
                 f"Use the same, or another --session name.")
    if args.quick:
        set_quick()
    print("Answer the prompts HERE in the terminal; the window shows the 12 channels live.\n"
          "The sensor should have been powered for a few minutes (it drifts fast right after power-up).")
    sensor = open_sensor(args.port or find_port(), auto_port=args.port is None)
    guide = Session(sensor, sess, only)
    threading.Thread(target=guide.run, daemon=True).start()
    try:
        live_window(sensor, guide)
    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()
    if sess['loads'] or sess['long']:
        report(args.session, args.model)


if __name__ == '__main__':
    main()

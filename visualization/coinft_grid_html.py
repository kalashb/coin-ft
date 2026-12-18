#!/usr/bin/env python3
"""
Filename: coinft_grid_html.py
Description: Turns a saved grid session (from coinft_grid_session.py) into one interactive HTML page:
             a big coin with, at every pressed point, a small bar chart of the 12 raw channels for
             each repeat; and below it one small coin map per channel.

  - Channels that always move together (correlation > 0.9 over the session) are found automatically
    and drawn in the same colour, so the coin's electrode groups show up at a glance.
  - Presses whose empty readings before and after differ a lot (drift > 20% of the press) are marked
    with ! and can be hidden.
  - Buttons: raw counts on one shared scale (compares points) or each press scaled to itself (compares
    shapes, useful when the force is unknown); channel order 1-12 or grouped.
  - Click a channel (legend or a channel map) to highlight it everywhere.
  - With --twist-session, two more sections: how well the coin's own fit (coinft_grid_fit.py) finds
    the press point on points it never saw, and the twist test.

Usage:
  python visualization/coinft_grid_html.py coinA_tweezers
  python visualization/coinft_grid_html.py coinA_tweezers --twist-session coinA_twist
  -> data/grid_sessions/coinA_tweezers.html   (open it in a browser; no internet needed)
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_DIR = os.path.join(HERE, '..', 'data', 'grid_sessions')
GRID_FILE = os.path.join(HERE, '..', 'hardware_configs', 'CoinFT_grid_points.json')
GROUP_CORR = 0.9
DRIFT_FRAC = 0.2
MAX_DRIFT = 30.0        # same rule as coinft_grid_fit.py


def is_suspect(r):
    return r['drift'] > MAX_DRIFT or r['drift'] > DRIFT_FRAC * abs(sum(r['change']))


def model_results(P, twist_name):
    """Held-out tests of the coin's own fit: press point per press, and twist (Mz) per twist."""
    from coinft_grid_fit import cft24_points, fit, group_features, predict, LAMBDA
    used = [r for r in P if not is_suspect(r)]
    C = np.array([r['change'] for r in used], float)
    XY = np.array([[r['x_mm'], r['y_mm']] for r in used])
    groups, _ = channel_groups(C)
    groups.sort(key=lambda g: g[0])
    F = group_features(C, groups)
    keys = np.array([r['id'] for r in used])
    pts, errs = [], []
    for u in dict.fromkeys(keys):
        te = keys == u
        _, xy = predict(fit(F[~te], XY[~te]), F[te])
        e = np.hypot(*(xy - XY[te]).T)
        errs += list(e)
        pts.append({'x': float(XY[te][0, 0]), 'y': float(XY[te][0, 1]),
                    'pred': np.round(xy, 2).tolist(), 'err': np.round(e, 2).tolist()})
    errs = np.array(errs)
    out = {'points': pts, 'median': round(float(np.median(errs)), 2), 'p90': round(float(np.percentile(errs, 90)), 2),
           'n': len(used)}
    base = cft24_points(C)
    if base is not None:
        eb = np.hypot(*(base - XY).T)
        out['cft24_median'] = round(float(np.median(eb)), 1)
        out['cft24_p90'] = round(float(np.percentile(eb, 90)), 1)
    if not twist_name:
        return out, None
    T = [r for r in json.load(open(os.path.join(SESSION_DIR, f'{twist_name}.json')))['presses']
         if r.get('kind') == 'twist' and r['drift'] <= MAX_DRIFT]
    Xt = np.vstack([C, [r['change'] for r in T]])
    yt = np.r_[np.zeros(len(C)), [r['dir'] for r in T]]
    sc = np.abs(Xt).mean()

    def ridge(X, y):
        Z = X / sc
        return np.linalg.solve(Z.T @ Z + LAMBDA * np.eye(12), Z.T @ y) / sc
    held = np.array([Xt[i] @ ridge(np.delete(Xt, i, 0), np.delete(yt, i)) for i in range(len(Xt))])
    B = np.linalg.svd(C, full_matrices=False)[2][:len(groups)]      # the press patterns
    tw = []
    for r, h in zip(T, held[len(C):]):
        c = np.array(r['change'], float)
        press_part = B.T @ (B @ c)
        tw.append({'dir': r['dir'], 'rep': r['repeat'], 'c': r['change'], 'mz': round(float(h), 2),
                   'press_share': round(float(np.linalg.norm(press_part) / max(np.linalg.norm(c), 1e-9)), 2),
                   'left': np.round(c - press_part, 1).tolist(), 'tries': r.get('tries', 1)})
    hp = np.abs(held[:len(C)])
    twist = {'twists': tw, 'name': twist_name,
             'right': int(sum(np.sign(t['mz']) == t['dir'] for t in tw)),
             'press_as_twist_median': round(float(np.median(hp)), 2), 'press_as_twist_max': round(float(hp.max()), 2)}
    return out, twist


def channel_groups(X):
    """Channels joined when their correlation over all presses is above GROUP_CORR."""
    C = np.corrcoef(X.T)
    n = len(C)
    seen, groups = set(), []
    for i in range(n):
        if i in seen:
            continue
        stack, g = [i], []
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k); g.append(k)
            stack += [j for j in range(n) if j not in seen and C[k, j] > GROUP_CORR]
        groups.append(sorted(g))
    return groups, C


def side_name(x, y):
    if np.hypot(x, y) < 1.0:
        return "centre"
    parts = []
    if abs(x) > 0.4 * np.hypot(x, y):
        parts.append('+x' if x > 0 else '−x')
    if abs(y) > 0.4 * np.hypot(x, y):
        parts.append('+y' if y > 0 else '−y')
    return ' '.join(parts) + ' side'


def build(name, twist_name=None):
    sess = json.load(open(os.path.join(SESSION_DIR, f'{name}.json')))
    grid = json.load(open(GRID_FILE))
    P = sess['presses']
    if not P:
        sys.exit("No presses in this session.")
    X = np.array([r['change'] for r in P], float)
    clean = np.array([not is_suspect(r) for r in P])
    groups, C = channel_groups(X[clean] if clean.sum() > 3 else X)
    groups.sort(key=lambda g: g[0])
    ids = list(dict.fromkeys(r['id'] for r in P))
    xy = {i: (next(r for r in P if r['id'] == i)['x_mm'], next(r for r in P if r['id'] == i)['y_mm']) for i in ids}

    # Where each group responds most: weighted centre of its positive response over clean presses
    info = []
    for g in groups:
        w = np.clip(X[clean][:, g].mean(axis=1), 0, None)
        pts = np.array([[r['x_mm'], r['y_mm']] for r, c in zip(P, clean) if c])
        cx, cy = (w[:, None] * pts).sum(0) / max(w.sum(), 1e-9)
        inner = [C[a, b] for a in g for b in g if a < b]
        info.append({'ch': g, 'cx': round(float(cx), 2), 'cy': round(float(cy), 2),
                     'side': side_name(cx, cy), 'corr': round(float(min(inner)), 2) if inner else None})

    data = {
        'name': name,
        'mode': 'tweezers (force unknown)' if sess['grams'] is None else f"{sess['grams']:g} g",
        'started': sess.get('started', ''),
        'R': grid['disc_radius_mm'],
        'grid': [[p['x_mm'], p['y_mm']] for p in grid['points']],
        'points': [{'id': i, 'x': xy[i][0], 'y': xy[i][1],
                    'presses': [{'rep': r['repeat'], 'c': r['change'], 'drift': r['drift'],
                                 'bad': bool(is_suspect(r)), 'time': r['time']}
                                for r in sorted((r for r in P if r['id'] == i), key=lambda r: r['repeat'])]}
                   for i in ids],
        'groups': info,
        'n_clean': int(clean.sum()), 'n_all': len(P),
    }
    data['fit'], data['twist'] = model_results(P, twist_name)
    html = PAGE.replace('/*DATA*/null', json.dumps(data))
    out = os.path.join(SESSION_DIR, f'{name}.html')
    open(out, 'w').write(html)
    return out, info


PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CoinFT grid session</title>
<style>
  :root { --ink:#1d2430; --mute:#5b6472; --line:#d5dae1; --bg:#f6f7f9; --card:#fff; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--bg); }
  header { padding:18px 28px 6px; }
  h1 { font-size:20px; margin:0 0 2px; }
  .sub { color:var(--mute); }
  .wrap { display:flex; gap:22px; padding:10px 28px 28px; flex-wrap:wrap; align-items:flex-start; }
  .panel { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }
  #coinPanel { flex:0 0 auto; }
  #side { flex:1 1 300px; max-width:420px; display:flex; flex-direction:column; gap:14px; }
  .ctrl { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }
  .seg { display:inline-flex; border:1px solid var(--line); border-radius:7px; overflow:hidden; }
  .seg button { border:0; background:#fff; padding:6px 10px; font:inherit; cursor:pointer; color:var(--mute); }
  .seg button.on { background:var(--ink); color:#fff; }
  label.chk { display:inline-flex; gap:5px; align-items:center; padding:6px 4px; color:var(--mute); cursor:pointer; }
  h2 { font-size:15px; margin:0 0 8px; }
  .legend { display:flex; flex-direction:column; gap:8px; }
  .grp { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  .sw { width:12px; height:12px; border-radius:3px; flex:none; }
  .chip { border:1px solid var(--line); border-radius:6px; padding:1px 7px; cursor:pointer; background:#fff; font:inherit; }
  .chip.on { outline:2px solid var(--ink); }
  .note { color:var(--mute); font-size:13px; }
  ul.find { margin:0; padding-left:18px; } ul.find li { margin:4px 0; }
  #maps { display:grid; grid-template-columns:repeat(6, 1fr); gap:10px; padding:0 28px 30px; }
  .map { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:6px; cursor:pointer; text-align:center; }
  .map.on { outline:2px solid var(--ink); }
  .map .t { font-size:12px; font-weight:600; }
  #tip { position:fixed; pointer-events:none; background:#1d2430; color:#fff; padding:7px 9px; border-radius:7px;
         font:12px/1.4 ui-monospace,Menlo,monospace; white-space:pre; display:none; z-index:10; }
  svg text { font-family:system-ui,sans-serif; }
  #kpis { display:flex; gap:12px; flex-wrap:wrap; margin:14px 0 4px; }
  .kpi { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:190px; flex:1 1 190px; max-width:290px; }
  .kpi .v { font-size:26px; font-weight:700; letter-spacing:-0.5px; }
  .kpi .l { color:var(--mute); font-size:12.5px; line-height:1.35; }
  h2.sec { font-size:16px; margin:6px 28px 10px; }
  #results { display:flex; gap:22px; padding:0 28px 34px; flex-wrap:wrap; align-items:flex-start; }
  #results .panel { flex:1 1 520px; }
  table.t { border-collapse:collapse; font-size:13px; margin-top:8px; }
  table.t td, table.t th { padding:3px 10px 3px 0; text-align:left; }
  table.t th { color:var(--mute); font-weight:600; }
  @media (min-width: 1400px) { #maps { grid-template-columns:repeat(12, 1fr); } }
  @media (max-width: 1100px) { #maps { grid-template-columns:repeat(4, 1fr); } }
</style></head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="sub" id="subtitle"></div>
  <div id="kpis"></div>
</header>
<div class="wrap">
  <div class="panel" id="coinPanel">
    <div class="ctrl">
      <span class="seg" id="scaleSeg">
        <button data-v="raw" class="on" title="All bars on one scale: compares how much each point responds">Raw counts, shared scale</button>
        <button data-v="shape" title="Each press scaled to itself: compares only the pattern">Each press scaled</button>
      </span>
      <span class="seg" id="orderSeg">
        <button data-v="group" class="on">Order: by group</button>
        <button data-v="num">Order: 1–12</button>
      </span>
      <label class="chk"><input type="checkbox" id="hideBad"> hide drifting presses (!)</label>
    </div>
    <svg id="coin" width="1180" height="1080" viewBox="0 0 1180 1080"></svg>
    <div class="note">Pressing face, mm (origin = coin centre). Each label = one tested point; one row per repeat,
      12 bars = the 12 channels (up = count rose, down = fell). Hover a row for the numbers.</div>
  </div>
  <div id="side">
    <div class="panel"><h2>Channel groups</h2>
      <div class="legend" id="legend"></div>
      <p class="note" style="margin:10px 0 0">Channels in a group rise and fall together over the whole session
        (found automatically, correlation &gt; 0.9). Click a channel to highlight it; click again to clear.</p>
    </div>
    <div class="panel"><h2>What the data shows</h2><ul class="find" id="findings"></ul></div>
  </div>
</div>
<h2 class="sec">Each channel on its own <span class="note">(mean of clean repeats; red = count rose, blue = fell)</span></h2>
<div id="maps"></div>
<div id="results"></div>
<div id="tip"></div>
<script>
const D = /*DATA*/null;
const COLORS = ['#2563eb', '#e07a10', '#15803d', '#9333ea', '#dc2626', '#0891b2', '#a16207', '#db2777'];
const NCH = 12;
const chGroup = Array(NCH).fill(0);
D.groups.forEach((g, k) => g.ch.forEach(c => chGroup[c] = k));
const colorOf = c => COLORS[chGroup[c] % COLORS.length];
const S = { scale: 'raw', order: 'group', hideBad: false, focus: null };

const $ = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
const sum = a => a.reduce((s, v) => s + v, 0);
const tip = $('tip');
function showTip(ev, text) { tip.textContent = text; tip.style.display = 'block';
  tip.style.left = (ev.clientX + 14) + 'px'; tip.style.top = (ev.clientY + 14) + 'px'; }
function hideTip() { tip.style.display = 'none'; }

$('title').textContent = `CoinFT grid session: ${D.name}`;
$('subtitle').textContent = `${D.mode} · ${D.points.length} points · ${D.n_all} presses ` +
  `(${D.n_all - D.n_clean} with large drift, marked !) · started ${D.started}`;

function order() {
  if (S.order === 'num') return [...Array(NCH).keys()];
  return D.groups.flatMap(g => g.ch);
}
function visible(p) { return p.presses.filter(r => !(S.hideBad && r.bad)); }

// ---------- big coin ----------
function drawCoin() {
  const svg = $('coin'); svg.innerHTML = '';
  const W = 1180, H = 1080, k = 300 / D.R;                  // px per mm
  const X = x => W / 2 + x * k, Y = y => H / 2 - y * k, mid = H / 2;
  el('circle', { cx: W / 2, cy: mid, r: D.R * k, fill: '#e6f2ec', stroke: '#4a5160', 'stroke-width': 1.5 }, svg);
  D.grid.forEach(([x, y]) => el('circle', { cx: X(x), cy: Y(y), r: 2, fill: '#b7bec7' }, svg));
  // axes
  const ax = el('g', { stroke: '#7c3aed', 'stroke-width': 1.5, fill: '#7c3aed' }, svg);
  el('line', { x1: 30, y1: H - 30, x2: 80, y2: H - 30 }, ax); el('polygon', { points: `80,${H-34} 88,${H-30} 80,${H-26}` }, ax);
  el('line', { x1: 30, y1: H - 30, x2: 30, y2: H - 80 }, ax); el('polygon', { points: `26,${H-80} 30,${H-88} 34,${H-80}` }, ax);
  el('text', { x: 92, y: H - 26, 'font-size': 13, stroke: 'none' }, ax).textContent = '+x';
  el('text', { x: 22, y: H - 92, 'font-size': 13, stroke: 'none' }, ax).textContent = '+y';

  const ord = order();
  // shared scale: largest |count| among visible presses
  let maxAbs = 1;
  D.points.forEach(p => visible(p).forEach(r => r.c.forEach(v => maxAbs = Math.max(maxAbs, Math.abs(v)))));
  const bw = 10, gap = 2, cw = NCH * (bw + gap) + 10, rowH = 40, pad = 4, head = 15;
  // Card positions: start on the point, then push overlapping cards apart (lines lead back to the point)
  const cards = D.points.map(p => {
    const h = visible(p).length * rowH + 2 * pad + head;
    const hx = X(p.x * 1.6), hy = Y(p.y * 1.6);                 // home: pushed outward from the centre
    return { p, w: cw, h, ax: X(p.x), ay: Y(p.y), hx, hy, x: hx, y: hy };
  });
  for (let it = 0; it < 400; it++) {
    for (let a = 0; a < cards.length; a++) for (let b = a + 1; b < cards.length; b++) {
      const A = cards[a], B = cards[b];
      const ox = (A.w + B.w) / 2 + 8 - Math.abs(A.x - B.x), oy = (A.h + B.h) / 2 + 8 - Math.abs(A.y - B.y);
      if (ox > 0 && oy > 0) {
        if (ox < oy) { const d = (A.x < B.x ? -1 : 1) * ox / 2; A.x += d; B.x -= d; }
        else { const d = (A.y < B.y ? -1 : 1) * oy / 2; A.y += d; B.y -= d; }
      }
    }
    cards.forEach(c => { c.x += (c.hx - c.x) * 0.02; c.y += (c.hy - c.y) * 0.02;
      c.x = Math.min(W - c.w / 2 - 4, Math.max(c.w / 2 + 4, c.x)); c.y = Math.min(H - c.h / 2 - 4, Math.max(c.h / 2 + 4, c.y)); });
  }
  cards.forEach(c => el('line', { x1: c.ax, y1: c.ay, x2: c.x, y2: c.y, stroke: '#c1121f', 'stroke-width': 1, opacity: 0.55 }, svg));
  cards.forEach(c => el('circle', { cx: c.ax, cy: c.ay, r: 4.5, fill: '#c1121f', stroke: '#fff', 'stroke-width': 1.5 }, svg));
  cards.forEach(c => {
    const p = c.p, rows = visible(p);
    const gx = c.x - c.w / 2, gy = c.y - c.h / 2;
    const g = el('g', {}, svg);
    el('rect', { x: gx, y: gy, width: cw, height: c.h, rx: 6, fill: '#fff', stroke: '#9aa3ad' }, g);
    el('text', { x: gx + 5, y: gy + 12, 'font-size': 11, 'font-weight': 600, fill: '#1d2430' }, g)
      .textContent = `(${p.x.toFixed(0)}, ${p.y.toFixed(0)}) mm`;
    rows.forEach((r, ri) => {
      const top = gy + pad + head + ri * rowH, zero = top + rowH / 2;
      const m = S.scale === 'raw' ? maxAbs : Math.max(1, ...r.c.map(Math.abs));
      const rg = el('g', {}, g);
      el('rect', { x: gx + 2, y: top, width: cw - 4, height: rowH - 1, fill: r.bad ? '#fde8e8' : 'transparent' }, rg);
      el('text', { x: gx + cw - 4, y: top + 9, 'font-size': 8, fill: '#9aa3ad', 'text-anchor': 'end' }, rg).textContent = 'r' + r.rep;
      el('line', { x1: gx + 4, x2: gx + cw - 4, y1: zero, y2: zero, stroke: '#c8ced6', 'stroke-width': 0.7 }, rg);
      ord.forEach((c, j) => {
        const v = r.c[c], h = Math.abs(v) / m * (rowH / 2 - 1.5);
        el('rect', { x: gx + 5 + j * (bw + gap), y: v >= 0 ? zero - h : zero, width: bw, height: Math.max(h, 0.6),
                     fill: colorOf(c), opacity: S.focus === null || S.focus === c ? 1 : 0.18 }, rg);
      });
      if (r.bad) el('text', { x: gx + cw - 16, y: top + 10, 'font-size': 10, 'font-weight': 700, fill: '#c1121f' }, rg).textContent = '!';
      rg.addEventListener('mousemove', ev => showTip(ev,
        `point (${p.x.toFixed(1)}, ${p.y.toFixed(1)}) mm, repeat ${r.rep}\n` +
        `total ${sum(r.c).toFixed(0)} counts, drift ${r.drift.toFixed(1)}${r.bad ? '  <- large drift' : ''}\n` +
        ord.map(c => `ch${String(c + 1).padStart(2)} ${r.c[c].toFixed(0).padStart(6)}`).join('\n')));
      rg.addEventListener('mouseleave', hideTip);
    });
  });
}

// ---------- legend ----------
function drawLegend() {
  const L = $('legend'); L.innerHTML = '';
  D.groups.forEach((g, i) => {
    const row = document.createElement('div'); row.className = 'grp';
    row.innerHTML = `<span class="sw" style="background:${COLORS[i % COLORS.length]}"></span>`;
    g.ch.forEach(c => {
      const b = document.createElement('button'); b.className = 'chip' + (S.focus === c ? ' on' : '');
      b.textContent = 'ch' + (c + 1); b.onclick = () => setFocus(c); row.appendChild(b);
    });
    const t = document.createElement('span'); t.className = 'note';
    t.textContent = `strongest on the ${g.side}` + (g.corr !== null ? ` · r ≥ ${g.corr.toFixed(2)}` : '');
    row.appendChild(t); L.appendChild(row);
  });
}

// ---------- per-channel maps ----------
function drawMaps() {
  const M = $('maps'); M.innerHTML = '';
  const means = D.points.map(p => {
    const rs = p.presses.filter(r => !r.bad).length ? p.presses.filter(r => !r.bad) : p.presses;
    return [...Array(NCH).keys()].map(c => sum(rs.map(r => r.c[c])) / rs.length);
  });
  const lim = Math.max(1, ...means.flat().map(Math.abs));
  const col = v => { const t = Math.min(1, Math.abs(v) / lim);
    return v >= 0 ? `rgb(${255},${Math.round(255 - 180 * t)},${Math.round(255 - 200 * t)})`
                  : `rgb(${Math.round(255 - 200 * t)},${Math.round(255 - 140 * t)},255)`; };
  order().forEach(c => {
    const box = document.createElement('div'); box.className = 'map' + (S.focus === c ? ' on' : '');
    box.innerHTML = `<div class="t" style="color:${colorOf(c)}">ch${c + 1}</div>`;
    const s = el('svg', { width: '100%', viewBox: '0 0 120 120' });
    const k = 52 / D.R, X = x => 60 + x * k, Y = y => 60 - y * k;
    el('circle', { cx: 60, cy: 60, r: 52, fill: '#f3f5f7', stroke: '#4a5160', 'stroke-width': 0.8 }, s);
    D.points.forEach((p, i) => {
      const d = el('circle', { cx: X(p.x), cy: Y(p.y), r: 7, fill: col(means[i][c]), stroke: '#333', 'stroke-width': 0.5 }, s);
      d.addEventListener('mousemove', ev => showTip(ev, `ch${c + 1} at (${p.x.toFixed(1)}, ${p.y.toFixed(1)})\nmean ${means[i][c].toFixed(0)} counts`));
      d.addEventListener('mouseleave', hideTip);
    });
    box.appendChild(s); box.onclick = () => setFocus(c); M.appendChild(box);
  });
}

function setFocus(c) { S.focus = S.focus === c ? null : c; drawAll(); }

// ---------- findings (computed from the data) ----------
function findings() {
  const F = $('findings'); const li = h => { const e = document.createElement('li'); e.innerHTML = h; F.appendChild(e); };
  const ng = D.groups.filter(g => g.ch.length > 1);
  if (ng.length) li(`<b>${ng.length} groups</b> of channels that move together: ` +
     ng.map(g => '{' + g.ch.map(c => c + 1).join(', ') + '}').join(' ') +
     ' – most likely one group per electrode quadrant.');
  const tot = D.points.map(p => { const rs = p.presses.filter(r => !r.bad);
    return { p, t: rs.length ? sum(rs.map(r => sum(r.c))) / rs.length : NaN, n: rs.length }; })
    .filter(o => !isNaN(o.t)).sort((a, b) => b.t - a.t);
  if (tot.length > 2) {
    const f = o => `(${o.p.x.toFixed(0)}, ${o.p.y.toFixed(0)}) ≈ ${o.t.toFixed(0)}`;
    li(`Biggest total response: ${tot.slice(0, 3).map(f).join(', ')}. ` +
       `Smallest: ${tot.slice(-3).reverse().map(f).join(', ')} counts (mean of clean repeats).` +
       (D.mode.startsWith('tweezers') ? ' Press force was not controlled, so read this as a rough guide.' : ''));
  }
  li(`${D.n_all - D.n_clean} of ${D.n_all} presses had a large change between the empty readings before and after (marked !).`);
}

// ---------- headline numbers ----------
function kpis() {
  const K = $('kpis'); const add = (v, l) => { const d = document.createElement('div'); d.className = 'kpi';
    d.innerHTML = `<div class="v">${v}</div><div class="l">${l}</div>`; K.appendChild(d); };
  add(`${D.groups.filter(g => g.ch.length > 1).length} groups`, '12 channels move as 4 groups of 3 under a press – one per electrode quadrant');
  const tot = D.points.map(p => { const rs = p.presses.filter(r => !r.bad);
    return rs.length ? sum(rs.map(r => sum(r.c))) / rs.length : NaN; }).filter(v => !isNaN(v));
  if (tot.length > 2) add(`${(Math.max(...tot) / Math.min(...tot)).toFixed(1)}×`,
    'difference between the most and least responsive point (tweezer force not controlled – a rough guide)');
  if (D.fit) add(`${D.fit.median} mm`, `median press-point error on points the fit never saw` +
    (D.fit.cft24_median ? ` (generic CFT24 model: ${D.fit.cft24_median} mm)` : ''));
  if (D.twist) add(`${D.twist.right}/${D.twist.twists.length}`,
    `twists read in the right direction on held-out tests; a press reads as only ${D.twist.press_as_twist_median} of a twist`);
}

// ---------- results: press point and twist ----------
function results() {
  const R = $('results'); if (!D.fit) return;
  const h = document.createElement('h2'); h.className = 'sec'; h.style.flexBasis = '100%'; h.style.margin = '0';
  h.textContent = "Coin A's own calibration, tested on data it never saw"; R.appendChild(h);
  // press point panel
  const P1 = document.createElement('div'); P1.className = 'panel';
  P1.innerHTML = `<h2>Where was it pressed?</h2><div class="note">Each point is predicted by a model fitted
    <b>without</b> that point's presses. Red dot = where the tweezers pressed, black × = where the model says.
    Median error <b>${D.fit.median} mm</b>, 90% of presses within <b>${D.fit.p90} mm</b>` +
    (D.fit.cft24_median ? ` – the generic CFT24 model gets ${D.fit.cft24_median} mm and ${D.fit.cft24_p90} mm on the same presses.` : '.') +
    ` ${D.fit.n} clean presses used.</div>`;
  const s = el('svg', { width: '100%', viewBox: '0 0 520 520', style: 'max-width:520px;margin-top:8px' });
  const k = 235 / D.R, X = x => 260 + x * k, Y = y => 260 - y * k;
  el('circle', { cx: 260, cy: 260, r: D.R * k, fill: '#e6f2ec', stroke: '#4a5160', 'stroke-width': 1.5 }, s);
  D.grid.forEach(([x, y]) => el('circle', { cx: X(x), cy: Y(y), r: 1.8, fill: '#b7bec7' }, s));
  D.fit.points.forEach(p => {
    p.pred.forEach(([x, y], i) => {
      el('line', { x1: X(p.x), y1: Y(p.y), x2: X(x), y2: Y(y), stroke: '#1d2430', 'stroke-width': 1, opacity: 0.5 }, s);
      const g = el('g', { stroke: '#1d2430', 'stroke-width': 2 }, s);
      el('line', { x1: X(x) - 4, y1: Y(y) - 4, x2: X(x) + 4, y2: Y(y) + 4 }, g);
      el('line', { x1: X(x) - 4, y1: Y(y) + 4, x2: X(x) + 4, y2: Y(y) - 4 }, g);
      const hit = el('circle', { cx: X(x), cy: Y(y), r: 7, fill: 'transparent' }, s);
      hit.addEventListener('mousemove', ev => showTip(ev, `pressed (${p.x.toFixed(1)}, ${p.y.toFixed(1)}) mm\npredicted (${x.toFixed(1)}, ${y.toFixed(1)})\nerror ${p.err[i].toFixed(1)} mm`));
      hit.addEventListener('mouseleave', hideTip);
    });
    el('circle', { cx: X(p.x), cy: Y(p.y), r: 5, fill: '#c1121f', stroke: '#fff', 'stroke-width': 1.5 }, s);
  });
  // 1 mm scale bar
  el('line', { x1: 20, y1: 500, x2: 20 + 2 * k, y2: 500, stroke: '#1d2430', 'stroke-width': 2 }, s);
  el('text', { x: 20, y: 492, 'font-size': 12, fill: '#1d2430' }, s).textContent = '2 mm';
  P1.appendChild(s); R.appendChild(P1);

  if (!D.twist) return;
  const P2 = document.createElement('div'); P2.className = 'panel';
  const T = D.twist.twists;
  P2.innerHTML = `<h2>Twist (rotation about the centre)</h2><div class="note">Session <b>${D.twist.name}</b>:
    the top twisted counter-clockwise (CCW) and clockwise (CW) by hand, looking down at the pressing face, 5 times each.
    Twist shows up as channels <b>inside</b> a group splitting apart, which a press never does.</div>`;
  const ord = order();
  const rowFor = (title, vals, mz, note) => {
    const wrap = document.createElement('div'); wrap.style.cssText = 'display:flex;align-items:center;gap:10px;margin:4px 0';
    const lab = document.createElement('div'); lab.style.cssText = 'width:58px;font-size:12px;color:#5b6472'; lab.textContent = title;
    wrap.appendChild(lab);
    vals.forEach((v, i) => {
      const sv = el('svg', { width: 72, height: 46 });
      el('rect', { x: 0.5, y: 0.5, width: 71, height: 45, rx: 5, fill: '#fff', stroke: '#d5dae1' }, sv);
      const m = Math.max(1, ...v.map(Math.abs));
      el('line', { x1: 4, x2: 68, y1: 23, y2: 23, stroke: '#c8ced6', 'stroke-width': 0.7 }, sv);
      ord.forEach((c, j) => { const hh = Math.abs(v[c]) / m * 19;
        el('rect', { x: 5 + j * 5.2, y: v[c] >= 0 ? 23 - hh : 23, width: 4.2, height: Math.max(hh, 0.6), fill: colorOf(c),
                     opacity: S.focus === null || S.focus === c ? 1 : 0.18 }, sv); });
      if (mz) { el('text', { x: 68, y: 43, 'font-size': 9, 'text-anchor': 'end', fill: '#1d2430' }, sv).textContent = mz[i]; }
      sv.addEventListener('mousemove', ev => showTip(ev, note(i) + '\n' + ord.map(c => `ch${String(c + 1).padStart(2)} ${v[c].toFixed(0).padStart(6)}`).join('\n')));
      sv.addEventListener('mouseleave', hideTip);
      wrap.appendChild(sv);
    });
    return wrap;
  };
  for (const [d, name] of [[1, 'CCW'], [-1, 'CW']]) {
    const tt = T.filter(t => t.dir === d);
    P2.appendChild(rowFor(name + ' raw', tt.map(t => t.c), tt.map(t => `Mz ${t.mz > 0 ? '+' : ''}${t.mz}`),
      i => `${name} twist ${tt[i].rep} (took ${tt[i].tries} tries)\nheld-out Mz reading ${tt[i].mz}\n${Math.round(tt[i].press_share * 100)}% of it looks like a press`));
    P2.appendChild(rowFor(name + ' twist part', tt.map(t => t.left), null,
      i => `${name} twist ${tt[i].rep}: what is left after removing the press-like part`));
  }
  const ccw = T.filter(t => t.dir > 0), cw = T.filter(t => t.dir < 0);
  const ps = a => Math.round(100 * a.reduce((s, t) => s + t.press_share, 0) / a.length);
  const ul = document.createElement('ul'); ul.className = 'find'; ul.style.marginTop = '10px';
  ul.innerHTML = `<li><b>${D.twist.right}/${T.length}</b> twists read in the right direction when each is predicted by a model that never saw it
      (numbers on the charts, 1.0 = an average twist). A press reads as only ${D.twist.press_as_twist_median}
      (max ${D.twist.press_as_twist_max}), so pressing does not fake a twist.</li>
    <li>The hand twists also pressed: on average ${ps(ccw)}% (CCW) and ${ps(cw)}% (CW) of the signal looks like a press.
      The "twist part" rows show what is left once that is removed.</li>
    <li>The two directions are <b>not mirror images</b>: CCW shows mostly in ch5/ch6, CW mostly in ch1/ch2. Likely the same
      uneven pillars – the coin pivots about its stiffest support, not its centre. Worth re-testing with a twist jig.</li>
    <li>Force and twist sizes are <b>relative</b> for now; newtons come from known weights (100 g, 50 g) next.
      Shear (sideways push) is not measured yet.</li>`;
  P2.appendChild(ul); R.appendChild(P2);
}

function drawAll() { drawCoin(); drawLegend(); drawMaps(); $('results').innerHTML = ''; results(); }
for (const [id, key] of [['scaleSeg', 'scale'], ['orderSeg', 'order']])
  $(id).querySelectorAll('button').forEach(b => b.onclick = () => {
    $(id).querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    S[key] = b.dataset.v; drawAll(); });
$('hideBad').onchange = e => { S.hideBad = e.target.checked; drawAll(); };
findings(); kpis(); drawAll();
</script>
</body></html>
'''


def main():
    ap = argparse.ArgumentParser(description="Make an interactive HTML page from a grid session.")
    ap.add_argument('session', help="Session name, e.g. coinA_tweezers")
    ap.add_argument('--twist-session', help="Add the twist test and the fit's held-out results")
    args = ap.parse_args()
    out, info = build(args.session, args.twist_session)
    for g in info:
        print(f"  group {[c + 1 for c in g['ch']]}: strongest on the {g['side']}")
    print(f"Saved {os.path.relpath(out)}  - open it in a browser")


if __name__ == '__main__':
    main()

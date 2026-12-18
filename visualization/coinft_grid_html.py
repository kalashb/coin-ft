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

Usage:
  python visualization/coinft_grid_html.py coinA_tweezers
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


def is_suspect(r):
    return r['drift'] > DRIFT_FRAC * abs(sum(r['change']))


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


def build(name):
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
  @media (max-width: 1100px) { #maps { grid-template-columns:repeat(4, 1fr); } }
</style></head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="sub" id="subtitle"></div>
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
<div id="maps"></div>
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

function drawAll() { drawCoin(); drawLegend(); drawMaps(); }
for (const [id, key] of [['scaleSeg', 'scale'], ['orderSeg', 'order']])
  $(id).querySelectorAll('button').forEach(b => b.onclick = () => {
    $(id).querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    S[key] = b.dataset.v; drawAll(); });
$('hideBad').onchange = e => { S.hideBad = e.target.checked; drawAll(); };
findings(); drawAll();
</script>
</body></html>
'''


def main():
    ap = argparse.ArgumentParser(description="Make an interactive HTML page from a grid session.")
    ap.add_argument('session', help="Session name, e.g. coinA_tweezers")
    args = ap.parse_args()
    out, info = build(args.session)
    for g in info:
        print(f"  group {[c + 1 for c in g['ch']]}: strongest on the {g['side']}")
    print(f"Saved {os.path.relpath(out)}  - open it in a browser")


if __name__ == '__main__':
    main()

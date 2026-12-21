#!/usr/bin/env node
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('/home/linuxuser/evo-machines/swarm_dashboard/node_modules/playwright');

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SPACE_DIR = __dirname;
const LIVE_DATA = path.join(SPACE_DIR, 'data', 'index.json');
const SAMPLE_DATA = path.join(SPACE_DIR, 'data', 'sample_index.json');
const OUT_PNG = path.join(SPACE_DIR, 'og.png');

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function trackColor(t) {
  if (t === 'A') return '#0f766e';
  if (t === 'B') return '#1d4ed8';
  return '#c2410c';
}

function trackSoft(t) {
  if (t === 'A') return '#e6f5f3';
  if (t === 'B') return '#eaf0fd';
  return '#fdf0e7';
}

function fmtCost(v) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  const n = Number(v);
  if (n < 1) return `$${n.toFixed(2)}`;
  if (n < 10) return `$${n.toFixed(2)}`;
  return `$${n.toFixed(1)}`;
}

function buildParetoSvg(systems) {
  const W = 500;
  const H = 320;
  const pad = { top: 22, right: 24, bottom: 44, left: 46 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const pts = systems
    .map((s) => ({
      id: s.system_id,
      name: s.name.length > 20 ? s.name.slice(0, 18) + '…' : s.name,
      track: s.track,
      x: s.efficiency?.cost_per_100_usd,
      y: s.scores?.full,
    }))
    .filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.y));

  if (!pts.length) {
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"></svg>`;
  }

  const logMin = Math.floor(Math.log10(Math.min(...pts.map((p) => p.x))) * 2) / 2 - 0.15;
  const logMax = Math.ceil(Math.log10(Math.max(...pts.map((p) => p.x))) * 2) / 2 + 0.2;
  const yMin = Math.max(0, Math.floor((Math.min(...pts.map((p) => p.y)) - 4) / 5) * 5);
  const yMax = Math.min(100, Math.ceil((Math.max(...pts.map((p) => p.y)) + 4) / 5) * 5);

  const sx = (v) => pad.left + ((Math.log10(v) - logMin) / (logMax - logMin)) * pw;
  const sy = (v) => pad.top + ph - ((v - yMin) / (yMax - yMin)) * ph;

  const sorted = [...pts].sort((a, b) => (a.x !== b.x ? a.x - b.x : b.y - a.y));
  const frontier = [];
  let bestY = -Infinity;
  for (const p of sorted) {
    if (p.y > bestY) {
      frontier.push(p);
      bestY = p.y;
    }
  }
  const fSet = new Set(frontier.map((p) => p.id));

  const out = [];
  // Horizontal grid
  for (let y = yMin; y <= yMax; y += 5) {
    const py = sy(y);
    out.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#ebe8df" stroke-width="1"/>`);
    if ((y - yMin) % 10 === 0 || y === yMax) {
      out.push(`<text x="${pad.left - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" fill="#7d796f">${y}</text>`);
    }
  }

  // X ticks
  for (const tick of [0.05, 0.2, 1, 5, 20]) {
    const lt = Math.log10(tick);
    if (lt >= logMin && lt <= logMax) {
      const px = sx(tick);
      out.push(`<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + ph}" stroke="#ebe8df" stroke-width="1" stroke-dasharray="2,3"/>`);
      out.push(`<text x="${px.toFixed(1)}" y="${pad.top + ph + 18}" text-anchor="middle" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" fill="#7d796f">$${tick < 1 ? tick.toFixed(2) : tick}</text>`);
    }
  }

  out.push(`<line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="#cfc9ba" stroke-width="1.3"/>`);
  out.push(`<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="#cfc9ba" stroke-width="1.3"/>`);
  out.push(`<text x="${pad.left + pw / 2}" y="${H - 6}" text-anchor="middle" font-family="Inter, system-ui, sans-serif" font-size="11.5" font-weight="600" fill="#524f47">Cost ($ / 100 traces, log scale)</text>`);
  out.push(`<text x="14" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90 14 ${pad.top + ph / 2})" font-family="Inter, system-ui, sans-serif" font-size="11.5" font-weight="600" fill="#524f47">Full Score</text>`);

  if (frontier.length >= 2) {
    const d = frontier.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(' ');
    out.push(`<path d="${d}" fill="none" stroke="#141413" stroke-width="2" stroke-dasharray="6,4" opacity="0.75"/>`);
  }

  for (const p of pts) {
    const cx = sx(p.x);
    const cy = sy(p.y);
    const col = trackColor(p.track);
    const isF = fSet.has(p.id);
    if (isF) {
      out.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="${col}" opacity="0.16"/>`);
    }
    out.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isF ? 7.5 : 5.5}" fill="${col}" stroke="#ffffff" stroke-width="2"/>`);
  }

  const placedOg = [];
  frontier.forEach((p) => {
    const cx = sx(p.x);
    const cy = sy(p.y);
    const shortLbl = p.name.length > 20 ? p.name.slice(0, 19) + '…' : p.name;
    const approxW = shortLbl.length * 6.8 + 14;
    const cands = cx > W - 190
      ? [{ dx: -12, dy: -13, right: true }, { dx: -12, dy: 21, right: true }, { dx: -12, dy: -28, right: true }, { dx: -12, dy: 36, right: true }]
      : [{ dx: 12, dy: -13, right: false }, { dx: 12, dy: 21, right: false }, { dx: -12, dy: 21, right: true }, { dx: -12, dy: -13, right: true }, { dx: 12, dy: -28, right: false }, { dx: 12, dy: 36, right: false }];
    let chosen = null;
    for (const c of cands) {
      const tx = cx + c.dx;
      const ty = cy + c.dy;
      const box = { x1: c.right ? tx - approxW : tx, x2: c.right ? tx : tx + approxW, y1: ty - 14, y2: ty + 6 };
      const ok = box.x1 >= pad.left && box.x2 <= W - pad.right && ty >= pad.top + 10 && ty <= pad.top + ph - 4;
      const clash = placedOg.some((b) => !(box.x2 < b.x1 || box.x1 > b.x2 || box.y2 < b.y1 || box.y1 > b.y2));
      if (ok && !clash) { chosen = c; placedOg.push(box); break; }
    }
    if (!chosen) return;
    const lx = cx + chosen.dx;
    const ly = cy + chosen.dy;
    out.push(`<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${chosen.right ? 'end' : 'start'}" font-family="Inter, system-ui, sans-serif" font-size="11" font-weight="650" fill="#141413">${esc(shortLbl)}</text>`);
  });

  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg">${out.join('')}</svg>`;
}

function buildOgHtml(data) {
  const systems = [...(data.systems || [])].sort((a, b) => (b.scores?.full || 0) - (a.scores?.full || 0));
  const top5 = systems.slice(0, 5);
  const privCount = (data.suite?.private_same?.trajectories || 0) + (data.suite?.private_unseen?.trajectories || 0);
  const lhCount = data.suite?.long_horizon?.trajectories || 0;
  const ed = data.edition || { id: 'v0.1', date: '2026-12-21' };

  const rowsHtml = top5
    .map(
      (s, i) => `
      <tr>
        <td class="rank">#${i + 1}</td>
        <td>
          <div class="sname">${esc(s.name)}</div>
          <div class="sorg">${esc(s.org)}</div>
        </td>
        <td><span class="tpill" style="background:${trackSoft(s.track)};color:${trackColor(s.track)}">Track ${esc(s.track)}</span></td>
        <td class="num bold">${(s.scores?.full ?? 0).toFixed(1)}</td>
        <td class="num muted">${fmtCost(s.efficiency?.cost_per_100_usd)}</td>
      </tr>`
    )
    .join('');

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    width: 1200px; height: 630px; overflow: hidden;
    background: #faf9f5; color: #141413;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .card {
    width: 1200px; height: 630px;
    padding: 40px 48px 34px;
    display: flex; flex-direction: column; justify-content: space-between;
    border: 1px solid #e5e2d9;
  }
  .top {
    display: flex; align-items: flex-start; justify-content: space-between; gap: 24px;
  }
  .brand-row {
    display: flex; align-items: center; gap: 12px; margin-bottom: 10px;
  }
  .mark {
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 34px; border-radius: 8px;
    background: #141413; color: #faf9f5;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-weight: 700; font-size: 13px;
  }
  .kicker {
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 13px; color: #7d796f; text-transform: uppercase; letter-spacing: 0.07em;
  }
  h1 {
    margin: 0 0 6px; font-size: 38px; line-height: 1.08; letter-spacing: -0.03em; font-weight: 750;
  }
  .sub {
    margin: 0; font-size: 16px; color: #524f47; max-width: 740px;
  }
  .stats {
    display: flex; gap: 12px; flex-shrink: 0;
  }
  .stat {
    background: #ffffff; border: 1px solid #e5e2d9; border-radius: 10px;
    padding: 10px 14px; min-width: 118px;
  }
  .stat-k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #7d796f; font-weight: 650; }
  .stat-v { font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 22px; font-weight: 700; margin-top: 2px; }
  .grid {
    display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 24px; align-items: stretch;
  }
  .box {
    background: #ffffff; border: 1px solid #e5e2d9; border-radius: 12px; padding: 18px 20px;
  }
  .box-title {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #524f47;
    margin-bottom: 12px;
  }
  table { width: 100%; border-collapse: collapse; }
  th {
    text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #7d796f;
    padding: 0 6px 8px; border-bottom: 1px solid #e5e2d9;
  }
  th.num, td.num { text-align: right; font-family: "JetBrains Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; }
  td { padding: 9px 6px; border-bottom: 1px solid #f0ede4; vertical-align: middle; }
  tr:last-child td { border-bottom: none; }
  .rank { font-family: "JetBrains Mono", ui-monospace, monospace; font-weight: 700; color: #7d796f; width: 36px; }
  .sname { font-weight: 650; font-size: 14.5px; color: #141413; }
  .sorg { font-size: 12px; color: #7d796f; }
  .tpill {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 11px; font-weight: 700;
  }
  .bold { font-weight: 750; font-size: 15.5px; }
  .muted { color: #524f47; font-size: 13.5px; }
  .foot {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 13px; color: #7d796f;
    border-top: 1px solid #e5e2d9; padding-top: 12px;
  }
  .legend { display: flex; align-items: center; gap: 16px; font-weight: 550; color: #524f47; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; margin-right: 6px; }
</style>
</head>
<body>
  <div class="card">
    <div class="top">
      <div>
        <div class="brand-row">
          <span class="mark">TAI</span>
          <span class="kicker">Evolving Machines · Edition ${esc(ed.id)} · ${esc(ed.date || '')}</span>
        </div>
        <h1>Trajectory Analysis Index</h1>
        <p class="sub">Three-track benchmark for AI agent trajectory auditing: Decision Models, Fixed-Harness LLMs &amp; Open Agents.</p>
      </div>
      <div class="stats">
        <div class="stat"><div class="stat-k">Entrants</div><div class="stat-v">${systems.length}</div></div>
        <div class="stat"><div class="stat-k">Private Core</div><div class="stat-v">${privCount}</div></div>
        <div class="stat"><div class="stat-k">Long-Horizon</div><div class="stat-v">${lhCount}</div></div>
      </div>
    </div>

    <div class="grid">
      <div class="box">
        <div class="box-title"><span>Core Horizon Leaders (≤128K · 5 Pillars)</span><span style="font-family:JetBrains Mono,monospace">60/40 Split</span></div>
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>System</th>
              <th>Track</th>
              <th class="num">Full</th>
              <th class="num">$/100</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>

      <div class="box">
        <div class="box-title"><span>Pareto Frontier (Score vs. Cost)</span><span style="font-family:JetBrains Mono,monospace">Upper-Left = Better</span></div>
        ${buildParetoSvg(systems)}
      </div>
    </div>

    <div class="foot">
      <div class="legend">
        <span><span class="dot" style="background:#0f766e"></span>Track A · Decision Models</span>
        <span><span class="dot" style="background:#1d4ed8"></span>Track B · Fixed-Harness LLMs</span>
        <span><span class="dot" style="background:#c2410c"></span>Track C · Open Agents</span>
      </div>
      <div style="font-family:JetBrains Mono,monospace">Public Dev Weight: 0% · Equated via Stock Anchors</div>
    </div>
  </div>
</body>
</html>`;
}

async function main() {
  const dataPath = fs.existsSync(LIVE_DATA) ? LIVE_DATA : SAMPLE_DATA;
  const data = JSON.parse(fs.readFileSync(dataPath, 'utf8'));
  const html = buildOgHtml(data);

  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(html);
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();

  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
    await page.waitForTimeout(150);
    await page.screenshot({ path: OUT_PNG, type: 'png' });
    console.log(`Rendered ${OUT_PNG} (1200x630) from ${path.basename(dataPath)}`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

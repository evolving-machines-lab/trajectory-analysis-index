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
  if (t === 'A') return '#0F8A5F';
  if (t === 'B') return '#2563EB';
  return '#E85D04';
}

function trackSoft(t) {
  if (t === 'A') return '#DDF5EB';
  if (t === 'B') return '#E0EAFF';
  return '#FFE8D9';
}

function shortName(name, max = 21) {
  const c = String(name || '')
    .replace('TraceWatch SQL+CoLFA (Haiku 5.5)', 'TraceWatch Haiku')
    .replace('Two-Stage (Edith 1.1 -> TraceWatch Haiku)', '2-Stage Edith→TW');
  return c.length > max ? c.slice(0, max - 1) + '…' : c;
}

function fmtCost(v) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  const n = Number(v);
  if (n < 10) return `$${n.toFixed(2)}`;
  return `$${n.toFixed(1)}`;
}

function buildParetoSvg(systems) {
  const W = 500;
  const H = 308;
  const pad = { top: 20, right: 20, bottom: 42, left: 46 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const pts = systems
    .map((s) => ({
      id: s.system_id,
      name: shortName(s.name, 18),
      track: s.track,
      x: s.efficiency?.cost_per_100_usd,
      y: s.scores?.full,
    }))
    .filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.y));

  if (!pts.length) return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"></svg>`;

  const logMin = Math.floor(Math.log10(Math.min(...pts.map((p) => p.x))) * 2) / 2 - 0.15;
  const logMax = Math.ceil(Math.log10(Math.max(...pts.map((p) => p.x))) * 2) / 2 + 0.18;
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
  for (let y = yMin; y <= yMax; y += 10) {
    const py = sy(y);
    out.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#DDD7C9" stroke-width="1"/>`);
    out.push(`<text x="${pad.left - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, ui-monospace, monospace" font-size="11" font-weight="600" fill="#55524B">${y}</text>`);
  }

  for (const tick of [0.03, 0.1, 0.3, 1]) {
    const lt = Math.log10(tick);
    if (lt >= logMin && lt <= logMax) {
      const px = sx(tick);
      out.push(`<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + ph}" stroke="#DDD7C9" stroke-width="1" stroke-dasharray="3,3"/>`);
      out.push(`<text x="${px.toFixed(1)}" y="${pad.top + ph + 17}" text-anchor="middle" font-family="IBM Plex Mono, ui-monospace, monospace" font-size="11" font-weight="600" fill="#55524B">$${tick < 1 ? tick.toFixed(2) : tick}</text>`);
    }
  }

  out.push(`<line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="#232323" stroke-width="2"/>`);
  out.push(`<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="#232323" stroke-width="2"/>`);
  out.push(`<text x="${pad.left + pw / 2}" y="${H - 6}" text-anchor="middle" font-family="Space Grotesk, Inter, sans-serif" font-size="11.5" font-weight="700" fill="#232323">Cost ($ / 100 traces, log)</text>`);
  out.push(`<text x="14" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90 14 ${pad.top + ph / 2})" font-family="Space Grotesk, Inter, sans-serif" font-size="11.5" font-weight="700" fill="#232323">Full Score</text>`);

  if (frontier.length >= 2) {
    const d = frontier.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(' ');
    out.push(`<path d="${d}" fill="none" stroke="#232323" stroke-width="2.2" stroke-dasharray="6,4"/>`);
  }

  for (const p of pts) {
    const cx = sx(p.x);
    const cy = sy(p.y);
    const col = trackColor(p.track);
    const isF = fSet.has(p.id);
    if (isF) {
      out.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="${col}" opacity="0.22"/>`);
    }
    out.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isF ? 8 : 5.8}" fill="${col}" stroke="#232323" stroke-width="2"/>`);
  }

  const labelTargets = [...frontier].sort((a, b) => b.y - a.y);
  for (const tr of ['A', 'B', 'C']) {
    const best = pts.filter((p) => p.track === tr).sort((a, b) => b.y - a.y)[0];
    if (best && !labelTargets.some((t) => t.id === best.id)) labelTargets.push(best);
  }
  const placed = pts.map((p) => {
    const px = sx(p.x), py = sy(p.y);
    return { x1: px - 10, x2: px + 10, y1: py - 10, y2: py + 10 };
  });
  labelTargets.forEach((p) => {
    const cx = sx(p.x);
    const cy = sy(p.y);
    const approxW = p.name.length * 6.5 + 8;
    const cands = cx > W - 180
      ? [
          { dx: -13, dy: -12, anchor: 'end' },
          { dx: 0, dy: -16, anchor: 'middle' },
          { dx: -13, dy: 21, anchor: 'end' },
          { dx: 0, dy: 24, anchor: 'middle' },
          { dx: -13, dy: 4, anchor: 'end' }
        ]
      : [
          { dx: 0, dy: -16, anchor: 'middle' },
          { dx: 13, dy: -12, anchor: 'start' },
          { dx: -13, dy: 4, anchor: 'end' },
          { dx: 13, dy: 21, anchor: 'start' },
          { dx: -13, dy: 21, anchor: 'end' },
          { dx: 0, dy: 24, anchor: 'middle' }
        ];
    let chosen = null;
    for (const c of cands) {
      const tx = cx + c.dx;
      const ty = cy + c.dy;
      const x1 = c.anchor === 'end' ? tx - approxW : (c.anchor === 'middle' ? tx - approxW / 2 : tx);
      const x2 = c.anchor === 'end' ? tx : (c.anchor === 'middle' ? tx + approxW / 2 : tx + approxW);
      const box = { x1, x2, y1: ty - 12, y2: ty + 4 };
      const ok = box.x1 >= pad.left + 2 && box.x2 <= W - pad.right - 2 && box.y1 >= pad.top - 2 && box.y2 <= pad.top + ph - 2;
      const clash = placed.some((b) => !(box.x2 < b.x1 || box.x1 > b.x2 || box.y2 < b.y1 || box.y1 > b.y2));
      if (ok && !clash) { chosen = c; placed.push(box); break; }
    }
    if (!chosen) return;
    out.push(`<text x="${(cx + chosen.dx).toFixed(1)}" y="${(cy + chosen.dy).toFixed(1)}" text-anchor="${chosen.anchor}" font-family="Inter, sans-serif" font-size="10.8" font-weight="700" fill="#232323" stroke="#FBF8F1" stroke-width="3.5" paint-order="stroke">${esc(p.name)}</text>`);
  });

  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg">${out.join('')}</svg>`;
}

function buildOgHtml(data) {
  // Same order as the board: systems without a Long-Horizon score come last, unranked.
  const coreOnly = (s) => s.scores?.blend === 'core_only';
  const systems = [...(data.systems || [])].sort((a, b) => coreOnly(a) - coreOnly(b) || (b.scores?.full || 0) - (a.scores?.full || 0));
  const top5 = systems.slice(0, 5);
  const leader = systems[0];
  const privCount = (data.suite?.private_same?.trajectories || 0) + (data.suite?.private_unseen?.trajectories || 0);
  const lhCount = data.suite?.long_horizon?.trajectories || 0;
  const ed = data.edition || { id: 'v0.1', date: '2026-12-21' };

  const rowsHtml = top5
    .map((s, i) => {
      const score = s.scores?.full ?? 0;
      const col = trackColor(s.track);
      return `
      <tr>
        <td class="rank">${coreOnly(s) ? '—' : '#' + (i + 1)}</td>
        <td>
          <div class="sname">${esc(shortName(s.name, 26))}</div>
          <div class="sorg">${esc(s.org)}${coreOnly(s) ? ' · Core only' : ''}</div>
        </td>
        <td><span class="tbadge" style="background:${trackSoft(s.track)};color:${col};border-color:${col}">${esc(s.track)}</span></td>
        <td class="num">
          <div class="sval">${score.toFixed(1)}</div>
          <div class="sbar"><div class="sfill" style="width:${Math.min(100, score).toFixed(0)}%;background:${col}"></div></div>
        </td>
        <td class="num cost">${fmtCost(s.efficiency?.cost_per_100_usd)}</td>
      </tr>`;
    })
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
    background-color: #E9E6DD;
    background-image: radial-gradient(#D8D3C8 1.2px, transparent 1.2px);
    background-size: 20px 20px;
    color: #232323;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .canvas {
    width: 1200px; height: 630px;
    padding: 32px 42px 26px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .top {
    display: flex; align-items: center; justify-content: space-between; gap: 24px;
  }
  .brand-row {
    display: flex; align-items: center; gap: 10px; margin-bottom: 8px;
  }
  .stamp {
    display: inline-flex; align-items: center; justify-content: center;
    padding: 3px 9px; border-radius: 7px;
    background: #FFD21E; color: #232323;
    border: 2px solid #232323; box-shadow: 2px 2px 0 #232323;
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-weight: 700; font-size: 12px;
  }
  .ed {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 12px; font-weight: 700; color: #55524B;
    background: #FBF8F1; border: 2px solid #232323; border-radius: 999px;
    padding: 2px 10px;
  }
  h1 {
    margin: 0 0 6px; font-size: 40px; line-height: 1.05; letter-spacing: -0.035em; font-weight: 800;
  }
  h1 mark {
    background: #FFD21E; color: #232323;
    padding: 0 11px 2px; border-radius: 9px;
    border: 2px solid #232323; box-shadow: 3px 3px 0 #232323;
  }
  .sub {
    margin: 0; font-size: 15px; font-weight: 600; color: #55524B;
  }
  .kpis { display: flex; gap: 12px; flex-shrink: 0; }
  .kpi {
    background: #FBF8F1; border: 2px solid #232323; border-radius: 12px;
    box-shadow: 4px 4px 0 #232323; padding: 10px 14px; min-width: 126px;
  }
  .kpi.y { background: #FFD21E; }
  .kpi-k { font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 10px; font-weight: 700; text-transform: uppercase; color: #55524B; }
  .kpi.y .kpi-k { color: #232323; }
  .kpi-v { font-size: 26px; font-weight: 800; line-height: 1.1; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi-s { font-size: 11px; font-weight: 600; color: #55524B; margin-top: 1px; white-space: nowrap; }
  .kpi.y .kpi-s { color: #232323; }

  .grid {
    display: grid; grid-template-columns: 1.06fr 0.94fr; gap: 22px; align-items: stretch;
  }
  .card {
    background: #FBF8F1; border: 2px solid #232323; border-radius: 12px;
    box-shadow: 4px 4px 0 #232323; overflow: hidden; display: flex; flex-direction: column;
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; background: #F2EDE1; border-bottom: 2px solid #232323;
    font-size: 13px; font-weight: 800; letter-spacing: -0.01em;
  }
  .pill {
    font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 10.5px; font-weight: 700;
    padding: 2px 8px; border-radius: 6px; border: 1.5px solid #232323; background: #FBF8F1;
  }
  .card-body { padding: 8px 14px 10px; flex: 1; display: flex; align-items: center; }

  table { width: 100%; border-collapse: collapse; }
  th {
    text-align: left; font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 10px; font-weight: 700; text-transform: uppercase; color: #55524B;
    padding: 4px 6px 8px; border-bottom: 2px solid #232323;
  }
  th.num, td.num { text-align: right; font-family: "IBM Plex Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; }
  td { padding: 8px 6px; border-bottom: 1.5px solid #E2DDD0; vertical-align: middle; }
  tr:last-child td { border-bottom: none; }
  .rank { font-family: "IBM Plex Mono", ui-monospace, monospace; font-weight: 700; font-size: 12.5px; white-space: nowrap; }
  .tp { font-size: 9.5px; padding: 1px 4px; border-radius: 4px; border: 1.5px solid #232323; background: #F2EDE1; }
  .tp.t1 { background: #FFD21E; }
  .sname { font-weight: 700; font-size: 13.5px; color: #232323; }
  .sorg { font-size: 11px; color: #55524B; }
  .tbadge {
    display: inline-block; padding: 1px 6px; border-radius: 5px; border: 1.5px solid;
    font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 10.5px; font-weight: 700;
  }
  .sval { font-weight: 800; font-size: 14.5px; }
  .sbar { width: 78px; height: 6px; background: #ECE7DA; border: 1px solid #232323; border-radius: 4px; overflow: hidden; margin-left: auto; margin-top: 3px; }
  .sfill { height: 100%; }
  .cost { font-size: 12.5px; font-weight: 600; color: #55524B; }

  .foot {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 16px; background: #FBF8F1;
    border: 2px solid #232323; border-radius: 12px; box-shadow: 3px 3px 0 #232323;
    font-size: 12.5px; font-weight: 700;
  }
  .legend { display: flex; align-items: center; gap: 16px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; border: 1.5px solid #232323; display: inline-block; margin-right: 6px; vertical-align: middle; }
</style>
</head>
<body>
  <div class="canvas">
    <div class="top">
      <div>
        <div class="brand-row">
          <span class="stamp">TAI</span>
          <span class="ed">${esc(ed.id)} · ${esc(ed.date || '')}</span>
          <span class="ed">Evolving Machines</span>
        </div>
        <h1>Trajectory Analysis <mark>Index</mark></h1>
        <p class="sub">Blind evaluation of AI trajectory auditors · Decision Models vs. LLMs vs. Agents</p>
      </div>
      <div class="kpis">
        <div class="kpi y">
          <div class="kpi-k">#1 Leader</div>
          <div class="kpi-v">${leader ? (leader.scores?.full ?? 0).toFixed(1) : '—'}</div>
          <div class="kpi-s">${leader ? esc(shortName(leader.name, 16)) : '—'}</div>
        </div>
        <div class="kpi">
          <div class="kpi-k">Systems</div>
          <div class="kpi-v">${systems.length}</div>
          <div class="kpi-s">3 Tracks</div>
        </div>
        <div class="kpi">
          <div class="kpi-k">Blind Traces</div>
          <div class="kpi-v">${privCount + lhCount}</div>
          <div class="kpi-s">${privCount} Core · ${lhCount} LH</div>
        </div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-head">
          <span>TAI Full Leaderboard</span>
          <span class="pill">75% Core · 25% Long-Horizon</span>
        </div>
        <div class="card-body">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>System</th>
                <th>Trk</th>
                <th class="num">Full</th>
                <th class="num">$/100</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span>Pareto Frontier (Score vs. Cost)</span>
          <span class="pill">↖ Upper-Left Wins</span>
        </div>
        <div class="card-body" style="justify-content:center">
          ${buildParetoSvg(systems)}
        </div>
      </div>
    </div>

    <div class="foot">
      <div class="legend">
        <span><span class="dot" style="background:#0F8A5F"></span>Decision Models</span>
        <span><span class="dot" style="background:#2563EB"></span>Fixed-Harness LLMs</span>
        <span><span class="dot" style="background:#E85D04"></span>Open Agents</span>
      </div>
      <div style="font-family:IBM Plex Mono,monospace;font-size:12px;color:#55524B">Public Dev: 0% · Equated via Stock Anchors</div>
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

  const browser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu', '--no-zygote', '--single-process', '--num-raster-threads=1', '--disable-audio-output'],
  });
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

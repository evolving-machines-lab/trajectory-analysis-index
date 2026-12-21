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
const REPO_ROOT = path.resolve(SPACE_DIR, '..');
const SHOTS_DIR = path.join(REPO_ROOT, 'qa_shots');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.md': 'text/markdown; charset=utf-8',
};

function startStaticServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      let filePath = path.join(SPACE_DIR, rel);

      let previewHeader = false;
      if (rel === 'data/index.json' && !fs.existsSync(filePath)) {
        filePath = path.join(SPACE_DIR, 'data', 'sample_index.json');
        previewHeader = true;
      }

      if (!filePath.startsWith(SPACE_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        res.end('Not found');
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      const headers = { 'Content-Type': MIME[ext] || 'application/octet-stream' };
      if (previewHeader) headers['X-TAI-Preview'] = 'sample';
      res.writeHead(200, headers);
      fs.createReadStream(filePath).pipe(res);
    });

    server.listen(0, '127.0.0.1', () => {
      resolve({ server, port: server.address().port });
    });
  });
}

async function checkPageHealth(page, label) {
  const health = await page.evaluate(() => {
    const overflowX = document.documentElement.scrollWidth - window.innerWidth;
    function isRendered(el) {
      let cur = el;
      while (cur && cur.nodeType === 1) {
        const st = window.getComputedStyle(cur);
        if (st.display === 'none' || st.visibility === 'hidden') return false;
        cur = cur.parentElement;
      }
      return true;
    }
    const svgs = Array.from(document.querySelectorAll('svg')).filter(isRendered);
    const brokenSvgs = svgs.filter((el) => {
      const r = el.getBoundingClientRect();
      return r.width <= 0 || r.height <= 0 || el.children.length === 0;
    }).length;
    return { overflowX, visibleSvgs: svgs.length, brokenSvgs };
  });

  if (health.overflowX > 2) {
    throw new Error(`[${label}] Horizontal overflow detected: ${health.overflowX}px`);
  }
  if (health.brokenSvgs > 0) {
    throw new Error(`[${label}] Found ${health.brokenSvgs} broken/empty visible SVG(s)`);
  }
  return health;
}

async function main() {
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const { server, port } = await startStaticServer();
  const baseUrl = `http://127.0.0.1:${port}`;

  const consoleErrors = [];
  const pageErrors = [];
  const checks = [];

  const browser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu', '--no-zygote', '--single-process', '--num-raster-threads=1', '--disable-audio-output'],
  });

  function attachErrorListeners(page, tag) {
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(`[${tag}] console.error: ${msg.text()}`);
    });
    page.on('pageerror', (err) => {
      pageErrors.push(`[${tag}] pageerror: ${err.message}`);
    });
  }

  async function stubFonts(page) {
    await page.route('https://fonts.googleapis.com/**', (route) =>
      route.fulfill({ status: 200, contentType: 'text/css', body: '' })
    );
    await page.route('https://fonts.gstatic.com/**', (route) =>
      route.fulfill({ status: 200, contentType: 'font/woff2', body: '' })
    );
  }

  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    attachErrorListeners(page, 'desktop');
    await stubFonts(page);

    // 1. Desktop Light — All · 3-Way
    await page.goto(`${baseUrl}/index.html`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#core-tbody tr.lb-row');
    await page.waitForSelector('#core-pareto-svg circle.pareto-point');
    await page.waitForSelector('#core-pillar-svg rect');

    const initialRows = await page.locator('#core-tbody tr.lb-row').count();
    const paretoPoints = await page.locator('#core-pareto-svg circle.pareto-point').count();
    const pillarBars = await page.locator('#core-pillar-svg rect').count();
    if (initialRows < 3 || paretoPoints < 3 || pillarBars < 15) {
      throw new Error(`Expected >=3 rows/pts & 15 pillar bars, got rows=${initialRows}, pts=${paretoPoints}, bars=${pillarBars}`);
    }
    const hDesktopLight = await checkPageHealth(page, 'desktop-light');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'desktop-light.png'), fullPage: true });
    checks.push(`desktop-light: OK (${initialRows} rows, ${paretoPoints} pareto pts, ${pillarBars} pillar bars, overflow=${hDesktopLight.overflowX}px)`);

    // 1b. Suite variants: RL and General re-rank the core board
    for (const sv of ['rl', 'general']) {
      await page.click(`[data-suite="${sv}"]`);
      await page.waitForSelector('#core-tbody tr.lb-row');
      const svRows = await page.locator('#core-tbody tr.lb-row').count();
      if (svRows < 1) throw new Error(`Suite ${sv} rendered 0 rows`);
      const svLeader = await page.locator('#kpi-leader-name').textContent();
      const hSv = await checkPageHealth(page, `suite-${sv}`);
      await page.screenshot({ path: path.join(SHOTS_DIR, `suite-${sv}.png`), fullPage: false });
      checks.push(`suite-${sv}: OK (${svRows} rows, leader=${svLeader}, overflow=${hSv.overflowX}px)`);
    }
    await page.click('[data-suite="full"]');
    await page.waitForSelector('#core-tbody tr.lb-row');

    // 2. Top-Level Category Tabs: Decision Models (A), LLMs (B), Agents (C)
    await page.click('#tab-view-a');
    await page.waitForSelector('#core-tbody tr.lb-row');
    const aRows = await page.locator('#core-tbody tr.lb-row').count();
    if (aRows < 1) throw new Error('Decision Models tab rendered 0 rows');
    const hDec = await checkPageHealth(page, 'desktop-decision-models');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'desktop-decision-models.png'), fullPage: true });
    checks.push(`desktop-decision-models: OK (${aRows} Track A rows, overflow=${hDec.overflowX}px)`);

    for (const v of ['b', 'c', 'all']) {
      await page.click(`#tab-view-${v}`);
      const count = await page.locator('#core-tbody tr.lb-row').count();
      if (count < 1) throw new Error(`Category tab ${v} rendered 0 rows`);
    }
    checks.push('category-tabs: OK (All, Decision Models, LLMs, Agents)');

    // 3. Pareto X-axis toggle + hover tooltip
    for (const ax of ['fpr', 'latency', 'ece', 'cost']) {
      await page.click(`[data-x-axis="${ax}"]`);
      const ptsCount = await page.locator('#core-pareto-svg circle.pareto-point').count();
      if (ptsCount < 3) throw new Error(`Pareto X-axis ${ax} rendered <3 points`);
    }
    await page.locator('#core-pareto-svg circle.pareto-point').first().dispatchEvent('mouseenter');
    const ttVisible = await page.locator('#core-pareto-tooltip').evaluate((el) => el.classList.contains('visible'));
    await page.locator('#core-pareto-svg circle.pareto-point').first().dispatchEvent('mouseleave');
    if (!ttVisible) throw new Error('Pareto tooltip did not become visible on hover');
    checks.push('pareto-axes-and-tooltip: OK (fpr/cost/latency/ece + hover tooltip)');

    // 4. Expand a row drawer (edith-1.1 or first row)
    const targetRow = (await page.locator('#row-edith-1\\.1').count())
      ? page.locator('#row-edith-1\\.1')
      : page.locator('#core-tbody tr.lb-row').first();
    await targetRow.click();
    await page.waitForSelector('tr.drawer-row svg.cal-svg');
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
    const drawerPillars = await page.locator('tr.drawer-row .pillar-item').count();
    if (drawerPillars !== 5) throw new Error(`Expected 5 pillar bars in drawer, got ${drawerPillars}`);
    const hExpanded = await checkPageHealth(page, 'desktop-expanded');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'desktop-expanded.png'), fullPage: true });
    checks.push(`desktop-expanded: OK (5 pillar bars + 10-bin calibration SVG, overflow=${hExpanded.overflowX}px)`);

    // 5. Dark mode toggle
    await page.click('#theme-toggle');
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
    const themeAttr = await page.evaluate(() => document.documentElement.getAttribute('data-theme'));
    if (themeAttr !== 'dark') throw new Error(`Expected data-theme="dark", got ${themeAttr}`);
    const hDark = await checkPageHealth(page, 'desktop-dark');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'desktop-dark.png'), fullPage: true });
    checks.push(`desktop-dark: OK (data-theme=dark, overflow=${hDark.overflowX}px)`);

    // Switch back to light for Long-Horizon screenshot
    await page.click('#theme-toggle');

    // 6. Long-Horizon tab (Pareto + 3-slice grouped bars + 3-slice table)
    await page.click('#tab-view-long');
    await page.waitForSelector('#lh-tbody tr.lb-row');
    await page.waitForSelector('#lh-pareto-svg circle.pareto-point');
    await page.waitForSelector('#lh-slice-svg rect');
    const lhRows = await page.locator('#lh-tbody tr.lb-row').count();
    const lhSliceBars = await page.locator('#lh-slice-svg rect').count();
    if (lhRows < 1 || lhSliceBars < 6) throw new Error(`Expected >=1 LH rows & >=6 slice bars, got rows=${lhRows}, bars=${lhSliceBars}`);
    const hLong = await checkPageHealth(page, 'long-horizon');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'long-horizon.png'), fullPage: true });
    checks.push(`long-horizon: OK (${lhRows} systems, ${lhSliceBars} slice bars, overflow=${hLong.overflowX}px)`);

    // 7. Methodology page
    await page.goto(`${baseUrl}/methodology.html`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#tracks-table tbody tr');
    const methTracks = await page.locator('#tracks-table tbody tr').count();
    if (methTracks !== 3) throw new Error(`Expected 3 track rows in methodology, got ${methTracks}`);
    const hMeth = await checkPageHealth(page, 'methodology');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'methodology.png'), fullPage: true });
    checks.push(`methodology.html: OK (${methTracks} tracks, overflow=${hMeth.overflowX}px)`);

    // 8. Submit page
    await page.goto(`${baseUrl}/submit.html`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#sub-tab-a');
    for (const tr of ['b', 'c', 'a']) {
      await page.click(`#sub-tab-${tr}`);
      const isHidden = await page.locator(`#panel-track-${tr.toUpperCase()}`).evaluate((el) => el.classList.contains('hidden'));
      if (isHidden) throw new Error(`Submit tab panel ${tr.toUpperCase()} remained hidden after click`);
    }
    const copyBtns = await page.locator('[data-copy]').count();
    if (copyBtns < 6) throw new Error(`Expected >=6 copy buttons across submit tabs, got ${copyBtns}`);
    const hSub = await checkPageHealth(page, 'submit');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'submit.png'), fullPage: true });
    checks.push(`submit.html: OK (3 track tabs, ${copyBtns} copy buttons, overflow=${hSub.overflowX}px)`);

    // 9. Mobile viewport (390x844) — reuse page to stay ultra-lightweight
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${baseUrl}/index.html`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#core-tbody tr.lb-row');
    const hMobile = await checkPageHealth(page, 'mobile');
    await page.screenshot({ path: path.join(SHOTS_DIR, 'mobile.png'), fullPage: true });
    checks.push(`mobile (390x844): OK (overflow=${hMobile.overflowX}px, visibleSvgs=${hMobile.visibleSvgs})`);
    await page.close();

    if (consoleErrors.length || pageErrors.length) {
      console.error('Console/Page errors detected:');
      for (const e of [...consoleErrors, ...pageErrors]) console.error('  -', e);
      process.exitCode = 1;
      return;
    }

    console.log('=== TAI Space QA Passed (0 console errors, 0 page errors) ===');
    for (const c of checks) console.log('  [PASS]', c);
    console.log(`Screenshots saved to: ${SHOTS_DIR}`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('QA FAILED:', err);
  process.exit(1);
});

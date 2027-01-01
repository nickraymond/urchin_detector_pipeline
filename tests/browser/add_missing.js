// Add missing (tests/test_phone_missing.py): real touches on a phone-size page. Prints one line of JSON.
const { chromium, devices } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext(devices['iPhone 13']);
  const pg = await ctx.newPage(), out = { errors: [], sent: false };
  pg.on('pageerror', (e) => out.errors.push(e.message));
  pg.on('request', (r) => { if ((r.postData() || '').includes('"send"')) out.sent = true; });
  await pg.goto(process.argv[2]);
  const cdp = await ctx.newCDPSession(pg);
  const at = (x, y) => pg.evaluate(([x, y]) => { const q = new DOMPoint(x, y).matrixTransform(document.getElementById('draw').getScreenCTM()); return { x: q.x, y: q.y }; }, [x, y]);
  const touch = (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map((p, id) => ({ ...p, id })) });
  const mine = () => pg.evaluate(() => document.querySelectorAll('#mine > *').length);
  const width = () => pg.evaluate(() => document.getElementById('draw').viewBox.baseVal.width);
  const drag = async (x0, y0, x1, y1) => {
    const p = await at(x0, y0), q = await at(x1, y1);
    await touch('touchStart', [p]); await touch('touchMove', [{ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 }]); await touch('touchMove', [q]); await touch('touchEnd', []);
  };
  out.whole = await width();
  const c = await at(253, 150);
  const two = (d) => [{ x: c.x - d, y: c.y }, { x: c.x + d, y: c.y }];
  await touch('touchStart', two(15).slice(0, 1)); await touch('touchStart', two(15));
  for (const d of [20, 25, 30]) await touch('touchMove', two(d));
  await touch('touchEnd', []);
  out.zoomed = await width();
  await pg.waitForTimeout(200); out.after_pinch = await mine();
  await drag(244, 94, 262, 206);
  await pg.waitForTimeout(400);
  out.box = await pg.evaluate(() => { const r = document.querySelector('#mine rect'); return ['x', 'y'].map((k) => +r.getAttribute(k)).concat([+r.getAttribute('x') + +r.getAttribute('width'), +r.getAttribute('y') + +r.getAttribute('height')]); });
  for (let i = 0; i < 6; i++) await pg.tap('#out');
  await drag(120, 10, 160, 50); await drag(170, 10, 210, 50);          // right after each other
  await pg.waitForTimeout(500); out.quick = await mine();
  await pg.tap('#undo'); await pg.waitForTimeout(400); out.undone = await mine();
  const t = await at(140, 30); await pg.touchscreen.tap(t.x, t.y);
  out.selected = await pg.textContent('#undo');
  await pg.tap('#undo'); await pg.waitForTimeout(400); out.removed = await mine();
  out.fits = await pg.evaluate(() => document.querySelector('.go').getBoundingClientRect().bottom <= document.querySelector('.tabs').getBoundingClientRect().top + 1);
  out.covered = await pg.evaluate(() => [...document.querySelectorAll('.go button:enabled, .pickc button, #back')].filter((e) => {
    const r = e.getBoundingClientRect(), x = document.elementFromPoint(r.x + r.width / 2, r.bottom - 2); return !(x && (x === e || e.contains(x))); }).map((e) => e.textContent));
  if (process.env.SHOT) await pg.screenshot({ path: process.env.SHOT });
  await pg.tap('#next'); await pg.waitForFunction(() => document.getElementById('told').textContent.startsWith('2'));
  out.next = (await pg.textContent('#told')).trim();
  console.log(JSON.stringify(out));
  await b.close();
})().catch((e) => { console.error(e); process.exit(1); });

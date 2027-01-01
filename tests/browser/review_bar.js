// The laptop's Review on a small window (tests/test_phone_card_fit_browser.py): which buttons are covered or out of view.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const pg = await (await b.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
  await pg.goto(process.argv[2]);
  await pg.waitForLoadState('load');
  const covered = await pg.evaluate(() => [...document.querySelectorAll('.an-rv-side button, #an-back')].filter((e) => {
    const r = e.getBoundingClientRect(), x = document.elementFromPoint(r.x + r.width / 2, r.bottom - 2); return !(x && (x === e || e.contains(x))); }).map((e) => e.textContent.trim()));
  if (process.env.SHOT) await pg.screenshot({ path: process.env.SHOT });
  console.log(JSON.stringify({ covered, buttons: await pg.locator('.an-rv-side button, #an-back').count() }));
  await b.close();
})().catch((e) => { console.error(e); process.exit(1); });

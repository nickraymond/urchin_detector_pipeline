const { chromium, devices } = require('playwright');
(async () => {
  const b = await chromium.launch();
  for (const [name, dev] of [['iPhone 13', devices['iPhone 13']], ['iPhone 13 landscape', devices['iPhone 13 landscape']], ['iPhone SE', devices['iPhone SE']]]) {
    const c = await b.newContext(dev); const p = await c.newPage();
    await p.goto(process.argv[2]); await p.waitForTimeout(500);
    const before = await p.evaluate(() => document.querySelectorAll('.act .n')[0]?.textContent);
    await p.locator('.grid label:not([hidden])').first().click(); await p.waitForTimeout(300);
    const r = await p.evaluate(() => {
      const vis = [...document.querySelectorAll('.grid label')].filter(l => !l.hidden && l.offsetParent);
      const g = document.querySelector('.grid').getBoundingClientRect();
      const full = vis.filter(l => { const r = l.getBoundingClientRect(); return r.bottom <= g.bottom + 0.5 && r.bottom <= innerHeight; });
      const yes = +document.querySelectorAll('.act .n')[0].textContent;
      return { visible: vis.length, fully_on_screen: full.length, yes: yes + 1, tappedRow: getComputedStyle(document.getElementById('tapped')).visibility };
    });
    r.device = name; r.before = before;
    await p.screenshot({ path: `${process.env.SHOTS || require("os").tmpdir()}/card_fit_${name.replace(/ /g,"_")}.png` });
    console.log(JSON.stringify(r)); await c.close();
  }
  await b.close();
})();

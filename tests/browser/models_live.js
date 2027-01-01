// The Models list while a model trains (Nick, 2026-12-30: "the toggle ... keeps closing on me"): what is open stays open, the
// numbers go on, and the page is never loaded again. Argument: the phone's page, then the laptop's. One JSON line each.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  for (const [name, at, view] of [['phone', process.argv[2], { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }], ['laptop', process.argv[3], {}]]) {
    const p = await (await b.newContext(view)).newPage(), errors = [];
    p.on('pageerror', e => errors.push(String(e)));
    await p.goto(at);
    await p.evaluate(() => { window.same = true; });
    const list = () => p.evaluate(() => document.querySelector('.st.run, .st.runn').textContent.trim());
    const open = () => p.evaluate(() => Array.from(document.querySelectorAll('#models details.fold'), d => d.open));
    const first = await list(), seen = [];
    if (name === 'phone') {
      await p.locator('#models details.fold > summary', { hasText: 'Instance' }).tap();                  // the type that starts closed
      await p.waitForTimeout(6500); seen.push(await open());
      if ((await open())[2]) await p.locator('#models details.fold details.fold > summary').last().tap();
    }
    await p.waitForTimeout(6500); seen.push(await open());
    await p.waitForFunction(was => document.querySelector('.st.run, .st.runn').textContent.trim() !== was, first, { timeout: 30000 }).catch(() => {});
    const typed = p.locator('#models input[name=name], input[name=name]').last();
    if (await typed.isVisible()) { await typed.fill('kelp'); await typed.evaluate(e => e.blur()); }
    const before = await list();                                                                   // a name not saved doesn't stop the numbers
    const on = await p.waitForFunction(was => document.querySelector('.st.run, .st.runn').textContent.trim() !== was, before, { timeout: 30000 }).then(() => true, () => false);
    const same = await p.evaluate(() => !!window.same);
    let saved = null;
    if (name === 'phone') { await p.locator('#models button', { hasText: 'Save' }).last().tap(); await p.waitForLoadState(); await p.waitForTimeout(500); saved = await open(); }
    console.log(JSON.stringify({ name, seen, moved: (await list()) !== first, same, saved, on,
      typed: await typed.isVisible() ? await typed.inputValue() : null, errors }));
    if (name === 'laptop') {                                                                      // an action closes the "⋯" menu
      p.on('dialog', d => d.accept());
      await p.locator('form[action$="/cancel"] button').last().click(); await p.waitForTimeout(1000);
      await p.goto(at + '?stopped=1'); await p.locator('details.more > summary').first().click();
      await p.locator('input[name=name]').last().press('Enter'); await p.waitForTimeout(1500);
      console.log(JSON.stringify({ name: 'menu', open: await p.locator('details.more[open]').count(), menus: await p.locator('details.more').count() }));
    }
    if (process.argv[4]) await p.screenshot({ path: `${process.argv[4]}_${name}.png` });
  }
  await b.close();
})();

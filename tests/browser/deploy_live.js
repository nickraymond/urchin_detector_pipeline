// Deploy while a model builds. Step 3: a tick not sent yet is still there. Step 4: what is open stays open, what is typed stays,
// the page is never loaded again, and the end of the work shows by itself. On the laptop the window is hidden
// meanwhile: it goes on asking, shows nothing, and shows the end once it is looked at. Arguments: step 4, step 3, "phone" or
// "laptop". One JSON line.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(), a = process.argv;
  const [four, three, name] = a.slice(2), view = name === 'phone' ? { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true } : {};
  const p = await (await b.newContext(view)).newPage(), errors = [];
  p.on('pageerror', e => errors.push(String(e)));
  await p.goto(three);
  const tick = p.locator('input[name=models]').first(), was = await tick.isChecked();
  await tick.evaluate(e => e.click());
  await p.waitForTimeout(6500);
  const kept = (await tick.isChecked()) !== was;
  await p.goto(four);
  await p.evaluate(() => { window.same = true; });
  const fold = p.locator(name === 'phone' ? '#step-live details.fold' : '#station').first(), text = () => p.locator('#step-live').innerText();
  if (!await fold.evaluate(d => d.open)) await fold.locator('summary').click();
  const host = p.locator('input[name=host]');
  if (name === 'laptop') { await host.fill('pi@reef.local'); await host.evaluate(e => e.blur()); }
  const first = await text();
  await p.waitForFunction(was => document.getElementById('step-live').innerText !== was, first, { timeout: 20000 }).catch(() => {});
  const moved = (await text()) !== first, open = [await fold.evaluate(d => d.open)];
  let hidden = null;
  if (name === 'laptop') {
    const hide = on => p.evaluate(v => Object.defineProperty(document, 'hidden', { value: v, configurable: true }), on), was = await text();
    let asked = 0;
    p.on('request', r => { if (r.url().includes('step=4')) asked++; });
    await hide(true); await p.waitForTimeout(30000);
    hidden = [asked, (await text()) === was];
    await hide(false);
  }
  await p.waitForFunction(() => !document.getElementById('step-live').hasAttribute('data-active'), null, { timeout: 60000 }).catch(() => {});
  open.push(await fold.evaluate(d => d.open));
  const got = { name, moved, open, hidden, same: await p.evaluate(() => !!window.same), typed: name === 'laptop' ? await host.inputValue() : null,
    install: await p.locator('#step-live button', { hasText: 'Install' }).count() };
  console.log(JSON.stringify({ ...got, tick: kept, errors }));
  await b.close();
})();

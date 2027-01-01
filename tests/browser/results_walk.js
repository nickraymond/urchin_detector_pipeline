// The Results pages walked as a person does (D264): node results_walk.js <studio address> <model id> <phone|laptop>
const {chromium, devices} = require("playwright");
const [at, mid, name] = process.argv.slice(2);
(async () => {
  const b = await chromium.launch(), ctx = await b.newContext(name === "phone" ? devices["iPhone 13"] : {viewport: {width: 1280, height: 900}});
  const p = await ctx.newPage(), bad = [];
  p.on("pageerror", e => bad.push(e.message));
  p.on("response", r => { if (r.status() >= 400) bad.push(r.status() + " " + r.url()); });
  const say = (step, o) => console.log(JSON.stringify({step, ...o})), h1 = () => p.locator("main").innerText();
  const wide = () => p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  await p.goto(at + "models");
  if (name === "phone") await p.locator("#models details details summary").first().click();
  await p.click("text=Results");
  await p.click("text=Make results");
  const running = {back: await p.locator("a:has-text('← Models')").count()};
  await p.waitForSelector("#rs", {timeout: 90000});                       // by itself, without a reload
  await p.waitForTimeout(500);
  say("made", {...running, wide: await wide(), names: await p.locator(".rs-l button").allInnerTexts()});
  const dot = async () => {
    const c = p.locator(".rs-map canvas"); await c.scrollIntoViewIfNeeded();
    const q = await c.evaluate(async c => {                               // the middle of the densest dots, from the page's own data
      const r = document.getElementById("rs"), d = await (await fetch(r.dataset.src + "/data?model=" + r.dataset.model)).json(), x = d.p.find(x => x[4] === 1);
      const s = Math.min(c.clientWidth, c.clientHeight - 30) * 0.92 / 10000;
      return [(x[0] - 5000) * s + c.clientWidth / 2, (x[1] - 5000) * s + c.clientHeight / 2 + 10];
    });
    await c.click({position: {x: q[0], y: q[1]}}); await p.waitForSelector(".rs-b:not([hidden]) .rs-h");
  };
  await dot();
  const words = await p.locator(".rs-h").innerText();
  await p.click(".rs-ed"); await p.click(".rs-a >> text=purple urchin"); await p.waitForSelector(".rs-h >> text=Agreed"); await p.waitForTimeout(400);
  const after = await p.locator(".rs-f button").allInnerTexts();
  await p.click(".rs-h >> text=Undo"); await p.waitForSelector(".rs-h >> text=Other class"); await p.waitForTimeout(400);
  say("dot", {words, after, undone: await p.locator(".rs-f button").allInnerTexts()});
  await p.locator(".rs-f button", {hasText: "Agreed"}).click(); await p.locator(".rs-t button[data-k=missed]").first().click();
  say("filter", {on: await p.locator("#rs button.on").count(), box: await p.locator(".rs-b").isHidden()});
  await p.click("text=/^Review \\d+/");
  await p.locator(".rs-g label").first().click();
  const count = await p.locator(".rv-yes .n").innerText();
  await p.click(".rv-yes"); await p.waitForLoadState();
  say("group", {count, left: await p.locator(".rs-g label").count(), wide: await wide()});
  await p.click("button:has-text('Undo')"); await p.waitForLoadState();
  say("group undone", {left: await p.locator(".rs-g label").count()});
  await p.click("text=One at a time"); await p.locator(".rs-d").nth(1).click(); await p.waitForLoadState();
  const second = await p.locator(".rs-d.on").innerText();
  await p.click("button:has-text('None of these')"); await p.waitForLoadState();
  say("still", {second, on: await p.locator(".rs-d.on").innerText(), wide: await wide()});
  await p.click("a:has-text('← Results')"); await p.waitForSelector("#rs");
  await p.click("a:has-text('← Models')"); await p.waitForSelector("#models");
  say("end", {at: p.url().split("/").pop(), bad});
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });

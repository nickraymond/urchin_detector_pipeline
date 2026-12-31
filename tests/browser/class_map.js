// The class map with one mask, in the middle: tap the dot, Edit, pick a class. Prints one JSON line per page.
const { chromium } = require("playwright");
(async () => {
  const b = await chromium.launch();
  for (const url of process.argv.slice(2)) {
    const p = await b.newPage({ viewport: url.includes("/a/") ? { width: 390, height: 800 } : { width: 1280, height: 800 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(String(e)));
    const loaded = p.waitForResponse((r) => r.url().includes("/cleanup/map?"));
    await p.goto(url);
    await loaded;
    await p.waitForSelector(".cm-n");
    const c = p.locator(".cm canvas");
    await c.scrollIntoViewIfNeeded();
    const r = await c.boundingBox();
    const dot = () => c.evaluate((e) => Array.from(e.getContext("2d").getImageData(Math.floor(e.width / 2), Math.round((e.height / e.clientHeight) * (e.clientHeight / 2 + 10)), 1, 1).data.slice(0, 3)));
    const name = await p.locator(".cm-n").evaluate((e) => ({ text: e.textContent, border: getComputedStyle(e).borderTopWidth }));
    await p.mouse.click(r.x + r.width / 2, r.y + r.height / 2 + 10);
    await p.waitForSelector(".cm-e");
    const hidden = await p.locator(".cm-a").isHidden();
    const before = await dot();
    await p.locator(".cm-e").click();
    await p.locator(".cm-a .cls").nth(2).click();
    await p.waitForSelector(".cm-a .cls.on");
    await p.waitForTimeout(500);
    console.log(JSON.stringify({ name, hidden, before, after: await dot(), on: await p.locator(".cm-a .on").allTextContents(),
      now: await p.locator(".cm-n").allTextContents(), row: await p.locator("[data-live] tbody").last().innerText(), errors }));
    await p.close();
  }
  await b.close();
})();

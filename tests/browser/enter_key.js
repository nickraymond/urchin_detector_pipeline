// Enter on a group: a square is focused (tapped once), then Enter. Prints one JSON line per page: did the page change,
// and does "container" stay on one line in its button.
const { chromium } = require("playwright");
(async () => {
  const b = await chromium.launch();
  for (const url of process.argv.slice(2)) {
    const p = await b.newPage({ viewport: url.includes("/m/") ? { width: 320, height: 568 } : { width: 1280, height: 800 } });
    const posts = [];
    p.on("request", (r) => { if (r.method() === "POST") posts.push(r.postData() || ""); });
    await p.goto(url);
    const yes = await p.locator("#yes").count();
    await p.locator(".rv-g label").nth(1).click();
    await p.keyboard.press("Enter");
    await p.waitForTimeout(400);
    const lines = await p.evaluate(() => {
      const e = Array.from(document.querySelectorAll(".rv-b button")).find((x) => x.textContent.startsWith("container"));
      if (!e) return 0;
      const r = document.createRange();
      r.setStart(e.firstChild, 0); r.setEnd(e.firstChild, "container".length);
      return r.getClientRects().length;
    });
    console.log(JSON.stringify({ url, yes, posts, lines }));
    await p.close();
  }
  await b.close();
})();

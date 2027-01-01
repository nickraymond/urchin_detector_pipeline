// Train new: tick a size on the second tab, open Models, press the browser's Back: the page is as it was left.
// node train_back.js <phone .../studio/> <laptop .../studio/>
const { chromium } = require("playwright");
(async () => {
  const b = await chromium.launch();
  for (const [name, at] of [["phone", process.argv[2]], ["laptop", process.argv[3]]]) {
    const c = await b.newContext({ viewport: name === "phone" ? { width: 390, height: 844 } : { width: 1280, height: 900 } });
    const p = await c.newPage();
    const look = () => p.evaluate(() => ({
      tab: document.querySelector('input[name="tab"]:checked').value,
      shown: [...document.querySelectorAll(".arch-pick")].filter(t => !t.hidden).map(t => t.dataset.tab).join(),
      go: (document.getElementById("go") || document.getElementById("train-go")).textContent.trim(),
      off: (document.getElementById("go") || document.getElementById("train-go")).disabled,
    }));
    await p.goto(at + "new");
    await p.locator('input[name="tab"][value="outlines"]').check({ force: true });
    await p.locator('.arch-pick[data-tab="outlines"] input').first().check();
    const before = await look();
    await p.goto(at + "models");
    await p.goBack({ waitUntil: "load" });
    await p.waitForTimeout(300);
    console.log(JSON.stringify({ name, before, after: await look() }));
  }
  await b.close();
})();

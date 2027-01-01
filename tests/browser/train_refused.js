// Train new refused while a model trains: the picks are still there. node train_refused.js <phone studio address> <laptop studio address>
const {chromium, devices} = require("playwright");
(async () => {
  const b = await chromium.launch();
  for (const [name, at] of [["phone", process.argv[2]], ["laptop", process.argv[3]]]) {
    const p = await (await b.newContext(name === "phone" ? devices["iPhone 13"] : {viewport: {width: 1280, height: 900}})).newPage(), errors = [];
    p.on("pageerror", e => errors.push(e.message));
    await p.goto(at + "new");
    await p.locator(".arch-pick[data-tab=boxes] input").first().check(); await p.click("text=Instance segmentation"); await p.locator(".arch-pick[data-tab=outlines] input").first().check();
    await p.locator("input[name=classes]:enabled").first().uncheck();
    const now = () => p.evaluate(() => ({tab: document.querySelector("input[name=tab]:checked").value, go: (document.getElementById("go") || document.getElementById("train-go")).textContent,
      models: [...document.querySelectorAll("input[name=models]:checked")].map(e => e.value), classes: [...document.querySelectorAll("input[name=classes]:checked:enabled")].map(e => e.value)}));
    const before = await now();
    await p.click("button:has-text('Train 2 models')"); await p.waitForSelector("text=still training");
    const after = await now();
    await p.goto(at + "new");
    console.log(JSON.stringify({name, before, after, fresh: await now(), errors}));
  }
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });

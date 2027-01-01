// Is Models ever wider than its window? node models_fit.js <laptop's Models address>: the first row filled with the longest texts
// its cells can have, and a dataset with four classes (the Mac, 2027-01-01: 1240 px in a 1024 px window, which two classes did not show).
// Once as it is and once in a browser with a smallest text size of its own.
const {chromium} = require("playwright");
const dev = n => `<span class="dev on">${n}</span>`, icon = '<form class="inline"><button class="icon"><svg viewBox="0 0 16 16"></svg></button></form>';
const LONG = {arch: "RF-DETR", size: "2XLarge", date: "2027-01-01", score: '<span class="score">0.84</span><span class="pm">±0.07</span>', part: '<span class="score">0.84</span>',
              set: "RF-DETR Reef Check first training Dec 31", devices: dev("Pi Zero 2W") + dev("N6") + dev("AE3"), status: '<span class="st runn">Training 45 %</span>',
              actions: `<span class="job-actions">${icon}${icon}</span>`};
(async () => {
  for (const args of [[], ["--blink-settings=minimumFontSize=13"]]) {
  const b = await chromium.launch({args}), p = await b.newPage();
  await p.goto(process.argv[2]);
  await p.evaluate(v => {
    const c = document.querySelector("table.studio-models tbody tr").cells;
    [[2, v.arch], [3, v.size], [4, v.date], [5, v.score], [6, v.part], [7, v.part], [8, v.set], [9, v.devices], [10, v.status], [11, v.actions]].forEach(([i, t]) => c[i].innerHTML = t);
    for (const r of document.querySelector(".held-t table").rows) {
      while (r.cells.length > 4) r.deleteCell(-1);
      for (const n of ["purple urchin", "sea star", "strawberry anemone", "fish"]) { const d = r.cells[1].cloneNode(); d.innerHTML = r.rowIndex ? "5,998" : n + "<br>masks"; r.append(d); }
    }
  }, LONG);
  for (const width of [1024, 1152, 1280, 1440]) {
    await p.setViewportSize({width, height: 800});
    console.log(JSON.stringify({width, over: await p.evaluate(() => document.documentElement.scrollWidth - innerWidth),
                                held: await p.evaluate(() => { const d = document.querySelector(".held-t"); return d.scrollWidth - d.clientWidth; })}));
  }
  await b.close();
  }
})();

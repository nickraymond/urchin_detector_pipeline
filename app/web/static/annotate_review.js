// Annotate, Review (sprint AN, D182): filter by source, the Columns picker (kept in this browser), × / ↺ on a still,
// and a click on a still opens it full screen (viewer.js).
(function () {
  "use strict";
  const COLS = JSON.parse(document.getElementById("an-columns").textContent);   // [key, label, width, on, right]
  const ACT = JSON.parse(document.getElementById("an-act").textContent);
  const KEY = "annotate.review.columns";
  let cols;
  try { cols = JSON.parse(localStorage.getItem(KEY)); } catch (e) { cols = null; }
  const known = new Set(COLS.map(c => c[0]));
  if (!Array.isArray(cols) || cols.length !== COLS.length || !cols.every(c => known.has(c.key))) {
    cols = COLS.map(c => ({key: c[0], on: c[3]}));
  }
  const byKey = Object.fromEntries(COLS.map(c => [c[0], c]));

  function apply() {
    const shown = cols.filter(c => c.on);
    const tpl = "22px " + shown.map(c => byKey[c.key][2]).join(" ");
    document.querySelectorAll(".an-row").forEach(row => {
      row.style.gridTemplateColumns = tpl;
      row.querySelectorAll("[data-col]").forEach(cell => {
        const i = shown.findIndex(c => c.key === cell.dataset.col);
        cell.hidden = i < 0;
        cell.style.display = i < 0 ? "none" : "";
        cell.style.order = String(i + 1);
      });
    });
    localStorage.setItem(KEY, JSON.stringify(cols));
    drawPanel();
  }

  const panel = document.getElementById("an-cols");
  const btn = document.getElementById("an-cols-btn");
  function drawPanel() {
    panel.innerHTML = "";
    cols.forEach((c, i) => {
      const row = document.createElement("div");
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = c.on;
      box.addEventListener("change", () => { c.on = box.checked; apply(); });
      label.append(box, byKey[c.key][1]);
      const up = document.createElement("button");
      up.type = "button"; up.textContent = "↑"; up.setAttribute("aria-label", "Move up");
      up.addEventListener("click", () => move(i, -1));
      const down = document.createElement("button");
      down.type = "button"; down.textContent = "↓"; down.setAttribute("aria-label", "Move down");
      down.addEventListener("click", () => move(i, 1));
      row.append(label, up, down);
      panel.append(row);
    });
  }
  function move(i, d) {
    const j = i + d;
    if (j < 0 || j >= cols.length) return;
    [cols[i], cols[j]] = [cols[j], cols[i]];
    apply();
  }
  btn.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    btn.setAttribute("aria-expanded", String(!panel.hidden));
  });
  document.addEventListener("click", e => {
    if (!panel.hidden && !e.target.closest(".cols")) { panel.hidden = true; btn.setAttribute("aria-expanded", "false"); }
  });

  // filter: All / Nereus Vision / This computer; the big numbers follow what is shown
  function totals() {
    let kept = 0, out = 0;
    document.querySelectorAll(".an-fold").forEach(f => {
      if (f.hidden) return;
      f.querySelectorAll(".an-tile").forEach(t => (t.classList.contains("out") ? out++ : kept++));
    });
    document.getElementById("an-kept").textContent = kept;
    document.getElementById("an-out").textContent = out;
  }
  // UI review PR 320: the subtitle and the Review step say the same kept number as the box, at once. They count the
  // whole project (older frames too, QC nit), so a click moves them by one rather than recounting the tiles.
  function shift(d) {
    const sub = document.querySelector(".an .sub");
    const m = sub && sub.textContent.match(/^(\d+) stills · (\d+) kept$/);
    if (!m) return;
    const kept = Number(m[2]) + d;
    sub.textContent = m[1] + " stills · " + kept + " kept";
    const step = document.querySelector('.an-steps a[aria-current="step"] .est');
    if (step) step.textContent = kept + " kept";
  }
  document.querySelectorAll("[data-filter]").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll("[data-filter]").forEach(x => x.classList.toggle("on", x === b));
    document.querySelectorAll(".an-fold").forEach(f => {
      f.hidden = b.dataset.filter !== "all" && f.dataset.k !== b.dataset.filter;
    });
    totals();
  }));

  // × leaves a still out, ↺ keeps it again; a click on the picture opens it full screen
  document.querySelectorAll(".an-fold").forEach(fold => {
    const list = JSON.parse(fold.querySelector(".an-stills").textContent);
    fold.addEventListener("click", async e => {
      const tile = e.target.closest(".an-tile");
      if (!tile) return;
      if (e.target.closest(".pic")) { window.openViewer(list, Number(tile.dataset.i)); return; }
      const b = e.target.closest(".bar button");
      if (!b) return;
      const out = tile.classList.contains("out");
      b.disabled = true;
      try {
        const r = await fetch(ACT, {method: "POST", headers: {"Content-Type": "application/json"},
                                    body: JSON.stringify({file: tile.dataset.file, key: out ? "K" : "D"})});
        if (!r.ok) throw new Error(r.status);
        tile.classList.toggle("out", !out);
        b.textContent = out ? "×" : "↺";
        b.setAttribute("aria-label", out ? "Leave out" : "Keep");
        const n = fold.querySelectorAll(".an-tile").length, gone = fold.querySelectorAll(".an-tile.out").length;
        fold.querySelector(".c-kept").textContent = n - gone;
        fold.querySelector(".c-out").textContent = gone;
        totals();
        shift(out ? 1 : -1);
      } finally {
        b.disabled = false;
      }
    });
  });
  apply();
})();

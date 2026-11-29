// Suggest clips panel (sprint SC bite 2, D102): the screen's classes (name, prompts, a threshold slider
// each) and their suggested clips. The server applies the clip rule (app/screen/suggest.py); every change
// is saved and answered with "N clips, M min" per class and this video's suggestions, which are drawn
// on the timeline in their own colour, under the hand-marked bands.
(function () {
  "use strict";
  const table = document.getElementById("suggest-classes");
  const dataEl = document.getElementById("suggest-data");
  if (!table || !dataEl) return;
  const body = table.querySelector("tbody");
  const msg = document.getElementById("suggest-msg");
  const missingEl = document.getElementById("suggest-missing");
  const timeline = document.getElementById("timeline");
  const clipData = document.getElementById("clip-data");
  const duration = clipData ? JSON.parse(clipData.textContent).duration : 0;
  let rows = JSON.parse(dataEl.textContent).classes;
  let answer = [];
  let timer = null;
  let asked = 0;

  const mins = s => s < 90 ? Math.round(s) + " s" : (s / 60).toFixed(1) + " min";
  const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");

  function bands() {
    if (!timeline || !duration) return;
    timeline.querySelectorAll(".sband").forEach(b => b.remove());
    answer.forEach(c => c.here.forEach(s => {
      const b = document.createElement("div");
      b.className = "sband";
      b.style.left = (100 * s.start_s / duration) + "%";
      b.style.width = (100 * (s.end_s - s.start_s) / duration) + "%";
      b.title = "suggested: " + c.name + " " + s.score.toFixed(2) + " · " + fmt(s.start_s) + "–" + fmt(s.end_s);
      timeline.appendChild(b);
    }));
  }

  function counts() {
    body.querySelectorAll("tr").forEach((tr, i) => {
      const c = answer[i];
      tr.querySelector(".n").textContent = !c ? "" : c.n + " clip" + (c.n === 1 ? "" : "s") + ", " +
        mins(c.seconds) + (c.missing ? " · " + c.missing + " video" + (c.missing === 1 ? "" : "s") +
        " need Re-screen" : "");
    });
    missingEl.hidden = !answer.some(c => c.missing);
    bands();
  }

  function cell(tr, html) { const td = document.createElement("td"); td.innerHTML = html; tr.appendChild(td); return td; }

  function draw() {
    body.innerHTML = "";
    rows.forEach((r, i) => {
      const tr = document.createElement("tr");
      cell(tr, "<input class='name' size='16' maxlength='60'>").firstChild.value = r.name;
      cell(tr, "<input class='prompts' size='36'>").firstChild.value = r.prompts.join(", ");
      cell(tr, "<input class='thr' type='range' min='0.05' max='1' step='0.01'> <output></output>");
      cell(tr, "<span class='n hint'></span>");
      cell(tr, "<button type='button' class='del' title='Remove this class'>Remove</button>");
      const thr = tr.querySelector(".thr");
      thr.value = r.threshold;
      tr.querySelector("output").textContent = Number(r.threshold).toFixed(2);
      thr.addEventListener("input", () => {
        r.threshold = Number(thr.value);
        tr.querySelector("output").textContent = r.threshold.toFixed(2);
        later(150);
      });
      tr.querySelector(".name").addEventListener("change", e => { r.name = e.target.value; later(0); });
      tr.querySelector(".prompts").addEventListener("change", e => {
        r.prompts = e.target.value.split(",").map(s => s.trim()).filter(Boolean);
        later(0);
      });
      tr.querySelector(".del").addEventListener("click", () => { rows.splice(i, 1); draw(); later(0); });
      body.appendChild(tr);
    });
    counts();
  }

  function later(ms) { clearTimeout(timer); timer = setTimeout(save, ms); }

  async function save() {
    const n = ++asked;
    try {
      const r = await fetch(table.dataset.save, {method: "POST", headers: {"Content-Type": "application/json"},
                                                 body: JSON.stringify({classes: rows})});
      const a = await r.json();
      if (n !== asked) return;               // a newer change is on its way
      if (!r.ok) { msg.textContent = a.error || "Not saved."; msg.className = "error"; return; }
      msg.textContent = "Saved."; msg.className = "hint";
      answer = a.classes;
      counts();
    } catch (e) { msg.textContent = "Not saved: the app did not answer."; msg.className = "error"; }
  }

  document.getElementById("suggest-add").addEventListener("click", () => {
    rows.push({name: "new class " + (rows.length + 1), prompts: [], threshold: 0.24});
    draw();
    const last = body.querySelector("tr:last-child .prompts");
    if (last) last.focus();
  });

  draw();
  fetch(table.dataset.url).then(async r => {
    const a = await r.json();
    if (!r.ok) { msg.textContent = a.error || "Cannot read the classes."; msg.className = "error"; return; }
    answer = a.classes;
    counts();
  }).catch(() => {});
})();

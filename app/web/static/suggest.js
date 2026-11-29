// Suggest clips panel (sprint SC bite 2, D102): the screen's classes (name, prompts, a threshold slider
// each) and their suggested clips. The server applies the clip rule (app/screen/suggest.py); every change
// is saved and answered with "N clips, M min" per class and this video's suggestions, which are drawn
// on the timeline in their own colour, under the hand-marked bands.
// Bite 3: click a suggestion to select it; I / O trim it to the video's time, A accepts it (it becomes a
// clip with the note "auto: <class> <score>"), X rejects it; "Accept all" per class.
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
  let sel = null;                     // {name, start_s, end_s, score}: the selected suggestion
  const video = document.getElementById("video");
  const code = clipData ? JSON.parse(clipData.textContent).video : "";
  const info = document.createElement("p");
  info.className = "hint";
  info.id = "suggest-selected";
  if (timeline) timeline.after(info);

  const mins = s => s < 90 ? Math.round(s) + " s" : (s / 60).toFixed(1) + " min";
  const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");

  // one lane per class in the timeline's lower half, so overlapping classes can each be clicked
  function band(s, name, cls) {
    const b = document.createElement("div");
    const lanes = Math.max(1, answer.length), lane = Math.max(0, answer.findIndex(c => c.name === name));
    b.className = cls;
    b.style.height = (48 / lanes) + "%";
    b.style.bottom = (lane * 48 / lanes) + "%";
    b.style.left = (100 * s.start_s / duration) + "%";
    b.style.width = (100 * (s.end_s - s.start_s) / duration) + "%";
    b.title = "suggested: " + name + " " + s.score.toFixed(2) + " · " + fmt(s.start_s) + "–" + fmt(s.end_s);
    timeline.appendChild(b);
    return b;
  }

  function bands() {
    if (!timeline || !duration) return;
    timeline.querySelectorAll(".sband").forEach(b => b.remove());
    answer.forEach(c => c.here.forEach(s => {
      band(s, c.name, "sband").addEventListener("click", () => {
        sel = {name: c.name, start_s: s.start_s, end_s: s.end_s, score: s.score, of_start_s: s.start_s,
               of_end_s: s.end_s};
        bands();
      });
    }));
    if (sel) band(sel, sel.name, "sband chosen");
    info.textContent = sel ? "Suggested " + sel.name + " " + sel.score.toFixed(2) + ", " + fmt(sel.start_s) +
      "–" + fmt(sel.end_s) + " · A accept · X reject · I / O trim to the video's time · Esc let go" : "";
  }

  async function decide(decision) {
    const s = sel;
    const r = await fetch(table.dataset.decide, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({video: code, class: s.name, start_s: s.start_s, end_s: s.end_s, score: s.score,
                            of_start_s: s.of_start_s, of_end_s: s.of_end_s, decision: decision})});
    const a = await r.json();
    if (!r.ok) { info.textContent = a.error || "Not saved."; info.className = "error"; return; }
    info.className = "hint";
    sel = null;
    if (decision === "accept") { location.reload(); return; }   // the clip list shows the new clip
    answer = a.classes;
    counts();
  }

  // capture phase: while a suggestion is selected, I / O trim it instead of marking a new clip
  window.addEventListener("keydown", e => {
    if (!sel || !video) return;
    const typing = e.target instanceof Element && e.target.matches("input, textarea");
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase(), now = Number(video.currentTime.toFixed(2));
    if (k === "i") sel.start_s = Math.min(now, sel.end_s - 0.5);
    else if (k === "o") sel.end_s = Math.max(now, sel.start_s + 0.5);
    else if (k === "a") decide("accept");
    else if (k === "x") decide("reject");
    else if (k === "escape") sel = null;
    else return;
    e.preventDefault();
    e.stopImmediatePropagation();
    bands();
  }, true);

  function counts() {
    body.querySelectorAll("tr").forEach((tr, i) => {
      const c = answer[i];
      tr.querySelector(".n").textContent = !c ? "" : c.n + " clip" + (c.n === 1 ? "" : "s") + ", " +
        mins(c.seconds) + (c.open < c.n ? " · " + c.open + " not yet decided" : "") +
        (c.missing ? " · " + c.missing + " video" + (c.missing === 1 ? "" : "s") + " need Re-screen" : "");
      const all = tr.querySelector(".all");
      all.disabled = !c || !c.open;
      // bite 4 (D103): the threshold that keeps 90 % of the accepted stills, one click to apply
      const off = tr.querySelector(".offer");
      off.hidden = !c || !c.offer || Math.abs(c.offer.threshold - rows[i].threshold) < 0.005;
      if (c && c.offer) {
        off.querySelector("span").textContent = "From your choices: " + c.offer.threshold.toFixed(2) + " keeps 90 % of " +
          c.offer.accepted + " accepted stills (and " + c.offer.rejected_kept + " of " + c.offer.rejected + " rejected)";
        off.querySelector("button").onclick = () => { rows[i].threshold = c.offer.threshold; draw(); later(0); };
      }
    });
    missingEl.hidden = !answer.some(c => c.missing);
    bands();
  }

  function cell(tr, html) { const td = document.createElement("td"); td.innerHTML = html; tr.appendChild(td); return td; }

  function draw() {
    body.innerHTML = "";
    rows.forEach((r, i) => {
      const r0 = r;
      const tr = document.createElement("tr");
      cell(tr, "<input class='name' size='16' maxlength='60'>").firstChild.value = r.name;
      cell(tr, "<input class='prompts' size='36'>").firstChild.value = r.prompts.join(", ");
      cell(tr, "<input class='thr' type='range' min='0.05' max='1' step='0.01'> <output></output>");
      cell(tr, "<span class='n hint'></span><div class='offer' hidden><span class='hint'></span> " +
               "<button type='button'>Apply</button></div>");
      cell(tr, "<button type='button' class='all' title='Accept every suggestion of this class in every video'>" +
               "Accept all</button> <button type='button' class='del' title='Remove this class'>Remove</button>");
      tr.querySelector(".all").addEventListener("click", async () => {
        const r = await fetch(table.dataset.all, {method: "POST", headers: {"Content-Type": "application/json"},
                                                  body: JSON.stringify({class: r0.name})});
        const a = await r.json();
        if (!r.ok) { msg.textContent = a.error || "Not done."; msg.className = "error"; return; }
        location.reload();
      });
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

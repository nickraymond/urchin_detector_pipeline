// The review grid (templates/_review_grid.html), one script for Review boxes (OWL) and Review masks + labels (SAM).
// A click opens the page's detailed view (window.reviewOpen(i), set by the page's viewer script); × drops one tile;
// select several (Shift: a range) and X drops them; Z undoes the last drop, only that tile's own drop (QE nit on 248).
// The Undo stack survives a reload, per tab (QE nit on 247). The only difference between the pages is the drop call:
//   boxes: POST <base>still?code=&t= {drop: true} / {uncheck: true}   (D125i: also rejects the still's frame)
//   masks: POST <base>review/act {file, key: "D" / "Z"}               (Review frames' D: moved to rejected/)
// window.reviewGrid.mark(key, done) lets a viewer's Accept update its tile and the "N of M frames" line.
// Accept all (Nick 2026-12-03: "accept all that are not marked for deletion … to fast approve everything else"): every
// tile shown that is not dropped or done is accepted as its viewer's Accept would (boxes: the boxes OWL found at or above
// the score, as the viewer starts; masks: the frame's accept, its untagged urchins tagged purple in the same step,
// Nick 2026-12-03: "Yes, tag them purple"); Undo takes the whole batch back (boxes: back to check; masks: the frame's
// own last step undone, tags included).
(function () {
  "use strict";
  const grid = document.querySelector(".rgrid");
  if (!grid) return;
  const $ = id => document.getElementById(id);
  const kind = grid.dataset.kind, base = grid.dataset.base;
  const tagRest = grid.dataset.tagRest != null ? Number(grid.dataset.tagRest) : null;
  const tagName = grid.dataset.tagRestName || "";   // QE 14 on 279: the type used, not always "purple"
  if (tagName) $("rg-accept-all").title = $("rg-accept-all").title.replace("the first urchin type", tagName);
  const word = {done: grid.dataset.done, todo: grid.dataset.todo};
  const tiles = () => Array.from(grid.querySelectorAll(".tile"));
  const selected = () => tiles().filter(t => t.classList.contains("selected"));
  const byKey = key => grid.querySelector('.tile[data-file="' + CSS.escape(key) + '"]');
  const KEY = "reviewgrid-drops:" + location.pathname;
  let drops = [], lastSel = -1;
  try { drops = JSON.parse(sessionStorage.getItem(KEY) || "[]"); } catch (e) { drops = []; }
  const keep = () => { try { sessionStorage.setItem(KEY, JSON.stringify(drops)); } catch (e) {} };

  async function post(url, body) {
    const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    if (!r.ok) return false;
    try { return !(await r.json()).error; } catch (e) { return false; }   // "Nothing to undo." is a 200 with an error
  }
  function still(key) {
    const cut = key.lastIndexOf("|");
    return base + "still?code=" + encodeURIComponent(key.slice(0, cut)) + "&t=" + encodeURIComponent(key.slice(cut + 1));
  }
  // on: accept (returns what was saved, for the undo's check, or false); off: take that accept back, unless the item
  // changed since (QE 14 on 275: never undo a later edit): returns "kept" then
  async function accept(key, on, saved) {
    if (kind === "boxes") {
      const r = await fetch(still(key), {cache: "no-store"});
      if (!r.ok) return false;
      const d = await r.json();
      if (!on) return JSON.stringify(d.boxes) !== JSON.stringify(saved) ? "kept" : post(still(key), {uncheck: true});
      if (d.checked || !await post(still(key), {boxes: d.boxes})) return false;
      const after = await fetch(still(key), {cache: "no-store"});   // the server's own form of what it saved
      return after.ok ? (await after.json()).boxes : false;
    }
    if (!on) {
      const v = await fetch(base + "labels/frame/" + encodeURIComponent(key), {cache: "no-store"});
      if (!v.ok || (await v.json()).last_step !== "accept") return "kept";
    }
    const r = await fetch(base + "labels/act/" + encodeURIComponent(key), {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(on ? (tagRest != null ? {action: "accept", tag_rest: tagRest} : {action: "accept"}) : {action: "undo"})});
    let d = {};
    try { d = await r.json(); } catch (e) { return false; }
    const n = on && r.ok && /(\d+) untagged urchins? tagged/.exec(d.note || "");
    if (n) tagged += Number(n[1]);
    return r.ok && !d.error;
  }
  function call(key, drop) {
    if (kind === "boxes") {
      const cut = key.lastIndexOf("|");
      const q = "still?code=" + encodeURIComponent(key.slice(0, cut)) + "&t=" + encodeURIComponent(key.slice(cut + 1));
      return post(base + q, drop ? {drop: true} : {uncheck: true});
    }
    return post(base + "review/act", {file: key, key: drop ? "D" : "Z"});
  }

  function line() {   // "N of M frames": N left to do among the tiles shown, M the tiles not dropped
    const live = tiles().filter(t => !t.classList.contains("dropped"));
    const todo = live.filter(t => !t.classList.contains("done")).length;
    $("todo-count").textContent = todo;
    $("rg-total").textContent = live.length;
    $("rg-next").disabled = !todo;
  }
  function setState(t, state) {   // state: "done" | "todo" | "dropped"
    t.classList.remove("done", "todo", "dropped", "selected");
    t.classList.add(state);
    t.querySelector(".sel input").checked = false;
    const st = t.querySelector(".st");
    st.textContent = state === "dropped" ? "dropped" : word[state];
    st.classList.toggle("done", state === "done");
  }
  function show(note) {
    $("rg-sel").textContent = note || selected().length + " selected";
    $("rg-accept-all").disabled = !tiles().some(t => t.classList.contains("todo"));
    $("rg-drop-sel").disabled = !selected().length;
    $("rg-undo").disabled = !drops.length;
    line();
  }

  async function drop(list) {
    const done = [];
    for (const t of list) if (await call(t.dataset.file, true)) { setState(t, "dropped"); done.push(t.dataset.file); }
    if (done.length) drops.push(done);
    keep(); show();
  }
  let tagged = 0;
  async function acceptAll() {
    const todo = tiles().filter(t => t.classList.contains("todo"));
    const done = [];
    let left = 0;
    tagged = 0;
    $("rg-accept-all").disabled = true;
    const saved = {};
    for (const [k, t] of todo.entries()) {
      show("accepting " + (k + 1) + " of " + todo.length + "…");
      const got = await accept(t.dataset.file, true);
      if (got) { setState(t, "done"); t.dataset.was = "done"; done.push(t.dataset.file); saved[t.dataset.file] = got; }
      else left++;
    }
    if (done.length) drops.push({accept: done, saved});
    keep(); show(done.length + " accepted" + (tagged ? " · " + tagged + " untagged urchins tagged " + tagName : "") +
                 (left ? " · " + left + " not accepted" : ""));
  }
  async function undo() {
    const last = drops.pop();
    keep();
    if (!last) return show();
    if (last.accept) {   // an Accept all: each frame back to do, except one changed since
      let kept = 0;
      for (const key of last.accept.slice().reverse()) {
        const got = await accept(key, false, (last.saved || {})[key]);
        if (got === "kept") { kept++; continue; }
        const t = byKey(key);
        if (got && t) { setState(t, "todo"); t.dataset.was = "todo"; }
      }
      return show(kept ? kept + " changed since: kept" : "");
    }
    let gone = false;
    for (const key of last.slice().reverse()) if (await call(key, false)) {
      const t = byKey(key);
      if (t) setState(t, kind === "boxes" ? "todo" : (t.dataset.was === "done" ? "done" : "todo"));
      else gone = true;   // dropped before a reload: not on this page, so reload to show it again
    }
    if (gone) location.reload(); else show();
  }
  tiles().forEach(t => { t.dataset.was = t.classList.contains("done") ? "done" : "todo"; });

  function open(i) {
    if (window.reviewOpen) window.reviewOpen(i);
  }
  grid.addEventListener("click", e => {
    const t = e.target instanceof Element && e.target.closest(".tile");
    if (!t) return;
    const i = Number(t.dataset.i);
    if (e.target.closest(".x")) { e.preventDefault(); drop([t]); return; }
    if (e.target.closest(".sel")) {
      const on = t.querySelector(".sel input").checked;
      if (e.shiftKey && lastSel >= 0) tiles().slice(Math.min(lastSel, i), Math.max(lastSel, i) + 1)
        .forEach(x => { if (!x.classList.contains("dropped")) { x.classList.toggle("selected", on); x.querySelector(".sel input").checked = on; } });
      else t.classList.toggle("selected", on);
      lastSel = i; show(); return;
    }
    if (t.classList.contains("dropped")) return;
    e.preventDefault(); open(i);
  });
  $("rg-drop-sel").addEventListener("click", () => drop(selected()));
  $("rg-undo").addEventListener("click", undo);
  $("rg-accept-all").addEventListener("click", e => { e.currentTarget.blur(); acceptAll(); });
  $("rg-next").addEventListener("click", () => {
    const all = tiles(), i = all.findIndex(t => t.classList.contains("todo"));
    if (i >= 0) open(Number(all[i].dataset.i));
  });
  document.addEventListener("keydown", e => {
    const v = $("viewer");
    if ((v && !v.hidden) || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target instanceof Element && e.target.closest("input:not([type=checkbox]), select, textarea")) return;
    if ((e.key === "x" || e.key === "X") && selected().length) { e.preventDefault(); drop(selected()); }
    else if ((e.key === "z" || e.key === "Z") && drops.length) { e.preventDefault(); undo(); }
  });
  // D125t (Nick 2026-12-03: "give me a way to toggle the display on and off"): the SAM ≠ OWL marks (the viewer's dotted
  // boxes, the tiles' counts) on or off, M or the Diff marks box; remembered per viewer (this browser)
  const MARKS = "review-marks";
  let marks = true;
  try { marks = localStorage.getItem(MARKS) !== "off"; } catch (e) {}
  function setMarks(on) {
    marks = on;
    try { localStorage.setItem(MARKS, on ? "on" : "off"); } catch (e) {}
    document.body.classList.toggle("no-marks", !on);
    if ($("rg-marks")) $("rg-marks").checked = on;
    document.dispatchEvent(new CustomEvent("reviewmarks"));
  }
  if ($("rg-marks")) {
    $("rg-marks").addEventListener("change", e => { e.target.blur(); setMarks(e.target.checked); });
    document.addEventListener("keydown", e => {
      const v = $("viewer");
      if ((v && !v.hidden) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.target instanceof Element && e.target.closest("input:not([type=checkbox]), select, textarea")) return;
      if (e.key === "m" || e.key === "M") { e.preventDefault(); setMarks(!marks); }
    });
    setMarks(marks);
  }
  window.reviewMarks = {on: () => marks, toggle: () => setMarks(!marks)};
  window.reviewGrid = {
    mark(key, done) {
      const t = byKey(key);
      if (!t || t.classList.contains("dropped")) return;
      setState(t, done ? "done" : "todo"); t.dataset.was = done ? "done" : "todo";
      line();
    },
  };
  show();
})();

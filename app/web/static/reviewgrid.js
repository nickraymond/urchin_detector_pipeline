// The review grid (templates/_review_grid.html), one script for Review boxes (OWL) and Review masks + labels (SAM).
// A click opens the page's detailed view (window.reviewOpen(i), set by the page's viewer script); × drops one tile;
// select several (Shift: a range) and X drops them; Z undoes the last drop, only that tile's own drop (QE nit on 248).
// The Undo stack survives a reload, per tab (QE nit on 247). The only difference between the pages is the drop call:
//   boxes: POST <base>still?code=&t= {drop: true} / {uncheck: true}   (D125i: also rejects the still's frame)
//   masks: POST <base>review/act {file, key: "D" / "Z"}               (Review frames' D: moved to rejected/)
// window.reviewGrid.mark(key, done) lets a viewer's Accept update its tile and the "N of M frames" line.
(function () {
  "use strict";
  const grid = document.querySelector(".rgrid");
  if (!grid) return;
  const $ = id => document.getElementById(id);
  const kind = grid.dataset.kind, base = grid.dataset.base;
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
  function show() {
    $("rg-sel").textContent = selected().length + " selected";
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
  async function undo() {
    const last = drops.pop();
    keep();
    if (!last) return show();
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

// Review masks + labels opens on thumbnails (flow mock v5): a click opens the detailed viewer (the list's Open);
// × drops a frame (Review frames' D: moved to rejected/, never erased); select several + X; Z undoes the drops.
(function () {
  "use strict";
  const grid = document.getElementById("label-grid");
  if (!grid) return;
  const $ = id => document.getElementById(id);
  const base = location.pathname.replace(/\/labels$/, "");
  const tiles = () => Array.from(grid.querySelectorAll(".tile"));
  const selected = () => tiles().filter(t => t.classList.contains("selected"));
  // QE nit on 247: the Undo stack (file names) survives a reload, per tab, so Z still brings back the last drops
  const KEY = "labelgrid-drops:" + location.pathname;
  let drops = [];
  try { drops = JSON.parse(sessionStorage.getItem(KEY) || "[]"); } catch (e) { drops = []; }
  function keep() { try { sessionStorage.setItem(KEY, JSON.stringify(drops)); } catch (e) {} }
  let lastSel = -1;
  function show() {
    $("lg-sel").textContent = selected().length + " selected";
    $("lg-drop-sel").disabled = !selected().length;
    $("lg-undo").disabled = !drops.length;
  }
  async function act(file, key) {
    const r = await fetch(base + "/review/act", {method: "POST", headers: {"Content-Type": "application/json"},
                                                  body: JSON.stringify({file, key})});
    if (!r.ok) return false;
    try { return !(await r.json()).error; } catch (e) { return false; }   // "Nothing to undo." is a 200 with an error
  }
  async function drop(list) {
    const done = [];
    for (const t of list) if (await act(t.dataset.file, "D")) {
      t.classList.add("dropped"); t.classList.remove("selected");
      t.querySelector(".sel input").checked = false; t.querySelector(".st").textContent = "dropped";
      done.push(t.dataset.file);
    }
    if (done.length) drops.push(done);
    keep(); show();
  }
  async function undo() {
    const last = drops.pop();
    keep();
    if (!last) return show();
    let gone = false;
    // QE nit on 248: undo this frame's own drop, never the newest review action of any frame
    for (const f of last.slice().reverse()) if (await act(f, "Z")) {
      const t = grid.querySelector('.tile[data-file="' + CSS.escape(f) + '"]');
      if (t) { t.classList.remove("dropped"); t.querySelector(".st").textContent = t.classList.contains("done") ? "accepted" : "to do"; }
      else gone = true;   // dropped before a reload: not on this page, so reload to show it again
    }
    if (gone) location.reload(); else show();
  }
  grid.addEventListener("click", e => {
    const t = e.target instanceof Element && e.target.closest(".tile");
    if (!t) return;
    const i = Number(t.dataset.i);
    if (e.target.closest(".x")) { drop([t]); return; }
    if (e.target.closest(".sel")) {
      const on = t.querySelector(".sel input").checked;
      if (e.shiftKey && lastSel >= 0) tiles().slice(Math.min(lastSel, i), Math.max(lastSel, i) + 1)
        .forEach(x => { x.classList.toggle("selected", on); x.querySelector(".sel input").checked = on; });
      else t.classList.toggle("selected", on);
      lastSel = i; show(); return;
    }
    if (t.classList.contains("dropped")) return;
    const open = document.querySelector('#label-frames button[data-i="' + i + '"]');
    if (open) open.click();
  });
  $("lg-drop-sel").addEventListener("click", () => drop(selected()));
  $("lg-undo").addEventListener("click", undo);
  show();
  document.addEventListener("keydown", e => {
    const v = document.getElementById("viewer");
    if ((v && !v.hidden) || e.metaKey || e.ctrlKey) return;
    if (e.target instanceof Element && e.target.closest("input:not([type=checkbox]), select, textarea")) return;
    if ((e.key === "x" || e.key === "X") && selected().length) { e.preventDefault(); drop(selected()); }
    else if ((e.key === "z" || e.key === "Z") && drops.length) { e.preventDefault(); undo(); }
  });
})();

// Annotate, Label (sprint AN, D183): the classes table (prompts, Add, Min score, remove, new class), the class set,
// Image / All N, Segment with SAM (kept in this browser), the boxes of the picked class shown with their scores.
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("an-lb").textContent);
  const err = document.getElementById("an-cls-err");
  let rows = D.rows.map(r => ({id: r.id, name: r.name, kind: r.kind, prompts: r.prompts.slice(), group: r.group,
                               seg_as: r.seg_as, colour: r.colour, min: r.min}));

  async function save() {
    // The whole list as it now stands, in the classes.yaml keys; the page reloads to show what was saved
    const body = {classes: rows.map(r => {
      const c = {name: r.name, kind: r.kind, prompts: r.prompts, colour: r.colour, min_score: Number(r.min)};
      if (r.id !== undefined) c.id = r.id;
      if (r.group) c.sam_group = r.group;
      if (r.seg_as) c.seg_as = r.seg_as;
      return c;
    })};
    const res = await fetch(D.classes, {method: "POST", headers: {"Content-Type": "application/json"},
                                        body: JSON.stringify(body)});
    const got = await res.json().catch(() => ({error: "Reload the page."}));
    if (got.error) { err.textContent = got.error; err.hidden = false; return; }
    location.reload();
  }
  function rowOf(el) {
    const tr = el.closest("tr[data-id]");
    return tr && rows.find(r => String(r.id) === tr.dataset.id);
  }
  function setPrompts(r, list) {   // a sam_group shares one SAM run, so its classes share their prompts
    rows.forEach(x => { if (x === r || (r.group && x.group === r.group)) x.prompts = list.slice(); });
  }

  const table = document.getElementById("an-classes");
  table.addEventListener("click", e => {
    const r = rowOf(e.target);
    if (e.target.closest(".rm-p") && r) {
      const p = e.target.closest(".rm-p").dataset.p;
      if (r.prompts.length < 2) return;          // a class keeps at least one prompt
      setPrompts(r, r.prompts.filter(x => x !== p));
      save();
    } else if (e.target.closest(".add-p") && r) {
      const chips = e.target.closest("tr").querySelector(".chips");
      if (chips.querySelector("input")) return;
      const box = document.createElement("input");
      box.setAttribute("aria-label", "New prompt");
      box.className = "newp";
      chips.append(box);
      box.focus();
      box.addEventListener("keydown", k => {
        if (k.key === "Escape") box.remove();
        if (k.key !== "Enter") return;
        const v = box.value.trim();
        if (v && !r.prompts.includes(v)) { setPrompts(r, r.prompts.concat([v])); save(); }
      });
    } else if (e.target.closest(".rm-c") && r) {
      rows = rows.filter(x => x !== r);
      save();
    } else if (r && !e.target.closest("input, button")) {
      pick(r.id);
    }
  });
  table.addEventListener("change", e => {
    const r = rowOf(e.target);
    if (r && e.target.classList.contains("min")) {
      const v = Number(e.target.value);
      if (!(v >= 0 && v <= 1)) { e.target.value = r.min; return; }
      r.min = v.toFixed(2);
      save();
    }
  });
  const newName = document.getElementById("an-new");
  function addClass() {
    const v = newName.value.trim();
    if (!v) return;
    rows.push({name: v, kind: "object", prompts: [v], min: "0.30"});
    save();
  }
  document.getElementById("an-add").addEventListener("click", addClass);
  newName.addEventListener("keydown", k => { if (k.key === "Enter") addClass(); });

  // the picked class: its row marked, its boxes drawn fully with their tags, the others faint
  function pick(id) {
    table.querySelectorAll("tr[data-id]").forEach(tr => tr.classList.toggle("on", tr.dataset.id === String(id)));
    document.querySelectorAll(".an-lb-pic .bx").forEach(b => b.classList.toggle("on", b.dataset.id === String(id)));
  }
  if (rows.length) pick(rows[0].id);

  // Class set: choosing one loads it; Save as set asks for a name in the same place, a second press saves
  const setForm = document.getElementById("an-set");
  const setPick = document.getElementById("an-set-pick"), setName = document.getElementById("an-set-name");
  setPick.addEventListener("change", () => { if (setPick.value) setForm.submit(); });
  document.getElementById("an-save-set").addEventListener("click", () => {
    if (setName.hidden) {
      setPick.hidden = true; setPick.disabled = true;
      setName.hidden = false; setName.disabled = false;
      setName.focus(); setName.select();
      return;
    }
    if (!setName.value.trim()) return;
    document.getElementById("an-set-save").value = "1";
    setForm.submit();
  });
  setName.addEventListener("keydown", k => {
    if (k.key === "Enter") { k.preventDefault(); document.getElementById("an-save-set").click(); }
  });

  // Image / All N and Segment with SAM: the button's words and its time follow them
  const KEY = "annotate.label";
  let st;
  try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
  const sam = document.getElementById("an-sam");
  if (typeof st.sam === "boolean") sam.checked = st.sam;
  let mode = st.mode === "all" ? "all" : "image";
  function show() {
    document.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("on", b.dataset.mode === mode));
    document.getElementById("an-mode").value = mode;
    document.getElementById("an-go").textContent = mode === "all" ? "Label all" : "Label image";
    if (!D.running) {
      document.getElementById("an-est").textContent =
        D.est[(mode === "all" ? "all" : "one") + (sam.checked ? "_sam" : "")];
    }
    const img = document.querySelector(".an-lb-pic img");   // masks only while Segment with SAM is ticked
    if (img && img.dataset.masks) img.src = sam.checked ? img.dataset.masks : img.dataset.plain;
    localStorage.setItem(KEY, JSON.stringify({mode: mode, sam: sam.checked}));
  }
  document.querySelectorAll("[data-mode]").forEach(b => b.addEventListener("click", () => { mode = b.dataset.mode; show(); }));
  sam.addEventListener("change", show);
  show();

  // ‹ › keys walk the stills, as the buttons do
  document.addEventListener("keydown", k => {
    if (k.target.closest("input, select, textarea")) return;
    const to = k.key === "ArrowLeft" ? "Previous" : k.key === "ArrowRight" ? "Next" : "";
    const a = to && document.querySelector('.an-lb-strip a[aria-label="' + to + '"]');
    if (a) location.href = a.href;
  });
  if (document.querySelector("[data-running]")) setTimeout(() => location.reload(), 4000);
})();

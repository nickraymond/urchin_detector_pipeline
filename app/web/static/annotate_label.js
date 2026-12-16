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
    document.getElementById("an-go").textContent = D.running ? "Labeling…" : mode === "all" ? "Label all" : "Label image";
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

  // Walking the stills (Nick, 2026-12-16): ‹ › on the picture's sides, the arrow keys and the tiles change only the
  // picture, its caption and the Found column; the page does not reload or jump. The URL follows (?i=k).
  let busy = false;
  async function goTo(url) {
    if (busy) return;
    busy = true;
    try {
      const res = await fetch(url, {cache: "no-store"});
      if (!res.ok) { location.href = url; return; }
      const doc = new DOMParser().parseFromString(await res.text(), "text/html");
      const swap = (sel) => { const a = document.querySelector(sel), b = doc.querySelector(sel); if (a && b) a.replaceWith(b); };
      swap("#an-cap");
      const pic = document.getElementById("an-pic"), npic = doc.getElementById("an-pic");
      if (pic && npic) {
        pic.querySelectorAll(".an-side").forEach(a => a.remove());
        npic.querySelectorAll(".an-side").forEach(a => pic.insertBefore(document.importNode(a, true), pic.firstChild));
        const z = document.getElementById("an-zoom"), nz = doc.getElementById("an-zoom");
        z.setAttribute("style", nz.getAttribute("style") || "");
        z.innerHTML = nz.innerHTML;
        if (window.anZoomReset) window.anZoomReset();
      }
      document.querySelectorAll("#an-classes tr[data-id]").forEach(tr => {
        const n = doc.querySelector('#an-classes tr[data-id="' + tr.dataset.id + '"]');
        if (n) tr.cells[7].textContent = n.cells[7].textContent;
      });
      const ni = doc.querySelector('#an-run input[name="i"]'), i = document.querySelector('#an-run input[name="i"]');
      if (ni && i) i.value = ni.value;
      const k = ni ? ni.value : "";
      document.querySelectorAll(".an-lb-folds .an-tile").forEach(t => t.classList.toggle("on", t.dataset.k === k));
      const on = document.querySelector('.an-lb-folds .an-tile[data-k="' + k + '"]');
      if (on) on.closest("details").open = true;
      history.replaceState(null, "", url);
      show();
    } finally { busy = false; }
  }
  document.addEventListener("click", e => {
    const a = e.target.closest("#an-pic .an-side, .an-lb-folds a.an-tile");
    if (!a || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    goTo(a.href);
  });
  document.addEventListener("pointerdown", e => { if (e.target.closest(".an-side")) e.stopPropagation(); }, true);
  document.addEventListener("keydown", k => {
    if (k.target.closest("input, select, textarea")) return;
    const to = k.key === "ArrowLeft" ? "an-prev" : k.key === "ArrowRight" ? "an-next" : "";
    const a = to && document.getElementById(to);
    if (a) { k.preventDefault(); goTo(a.href); }
  });
  // Running (Nick, 2026-12-15): the button says so at once, and the line and bar under it follow the job every 2 s
  // without reloading the page (the old 4 s reload made the picture flicker); one reload when it ends
  const go = document.getElementById("an-go"), est = document.getElementById("an-est"), bar = document.getElementById("an-bar");
  document.getElementById("an-run").addEventListener("submit", () => {
    go.disabled = true;
    go.textContent = "Labeling…";
    est.textContent = "Starting · " + est.textContent;
    bar.hidden = false;
  });
  function poll() {
    fetch(D.status, {cache: "no-store"}).then(r => r.json()).then(j => {
      if (!j.text) { location.reload(); return; }
      est.textContent = j.text;
      bar.firstElementChild.style.width = (j.pct || 0) + "%";
      setTimeout(poll, 2000);
    }).catch(() => setTimeout(poll, 4000));
  }
  if (document.querySelector("[data-running]")) setTimeout(poll, 2000);

  // Zoom and pan on the picture, as on the review pages: scroll or pinch zooms at the pointer, drag pans,
  // double-click or 0 goes back to fit, + / - zoom. The boxes zoom with the picture.
  const pic = document.getElementById("an-pic"), zoom = document.getElementById("an-zoom");
  if (pic && zoom) {
    let s = 1, x = 0, y = 0, drag = null;
    const apply = () => {
      const W = pic.clientWidth, H = pic.clientHeight;
      x = Math.min(0, Math.max(W - W * s, x));
      y = Math.min(0, Math.max(H - H * s, y));
      zoom.style.transform = "translate(" + x + "px," + y + "px) scale(" + s + ")";
      pic.classList.toggle("zoomed", s > 1.001);
      zoom.querySelectorAll(".bx span").forEach(t => { t.style.transform = "scale(" + (1 / s) + ")"; });
      zoom.querySelectorAll(".bx").forEach(b => { b.style.borderWidth = (2 / s) + "px"; });
    };
    const at = (f, px, py) => {
      const n = Math.min(12, Math.max(1, s * f));
      x = px - (px - x) * n / s;
      y = py - (py - y) * n / s;
      s = n;
      apply();
    };
    pic.addEventListener("wheel", e => {
      e.preventDefault();
      const r = pic.getBoundingClientRect();
      at(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    }, {passive: false});
    pic.addEventListener("pointerdown", e => { if (s > 1) { drag = [e.clientX - x, e.clientY - y]; pic.setPointerCapture(e.pointerId); } });
    pic.addEventListener("pointermove", e => { if (drag) { x = e.clientX - drag[0]; y = e.clientY - drag[1]; apply(); } });
    pic.addEventListener("pointerup", () => { drag = null; });
    pic.addEventListener("dblclick", e => { if (!e.target.closest(".an-side")) { s = 1; x = y = 0; apply(); } });
    window.anZoomReset = () => { s = 1; x = y = 0; drag = null; apply(); };
    document.addEventListener("keydown", k => {
      if (k.target.closest("input, select, textarea")) return;
      const c = [pic.clientWidth / 2, pic.clientHeight / 2];
      if (k.key === "+" || k.key === "=") at(1.25, c[0], c[1]);
      else if (k.key === "-") at(0.8, c[0], c[1]);
      else if (k.key === "0") { s = 1; x = y = 0; apply(); }
    });
  }
})();

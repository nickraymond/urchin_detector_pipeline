// Label review (S5 bite 3a, spec §6): the frames open in S2's large viewer (viewer.js, reused);
// the picture is drawn by the server from the frame's final masks, with the selected mask in
// white. A click on the picture selects the mask under it (window.viewerPick); the class box,
// X, Enter and Z act on the server, which answers the frame's new state. Nothing is kept in
// the page that the server does not have.
// The viewer and its side panel are the review module's (reviewpanel.js, D125r): keys, fold, close-up zoom, Space,
// the score slider and the legend are shared with Review boxes; this script is the masks' data.
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("review-data").textContent);
  const base = JSON.parse(document.getElementById("frame-list").textContent).base;
  const viewer = document.getElementById("viewer");
  const img = viewer.querySelector("img");
  const $ = id => document.getElementById(id);
  const frames = data.frames.map(f => ({file: f.file, accepted: f.accepted, src: "", caption: f.name || f.file}));
  let at = -1, view = null, sel = null, mode = "all", version = 0;
  let queue = [];   // boxes and clicks waiting for SAM on this frame (add mode, below)
  let masksOff = false, cz = 0, ui = null, thr = Number(document.getElementById("rv-thr").value);
  // where Tab goes on from when nothing is selected because the selected mask was deleted: its old
  // place in reading order, so Tab moves on instead of back to the start (Nick, 2026-11-30)
  let place = null;   // Space: the raw frame; [ ]: close-up zoom (Nick, 2026-11-30)
  const ZOOMS = [1, 2, 4, 8];

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function msg(text, ok) { ui.msg(text, ok); }
  function picture() {
    const q = new URLSearchParams({mode: masksOff ? "none" : mode, v: String(++version)});
    if (sel != null) q.set("sel", String(sel));
    q.set("min", String(thr));   // the score slider hides masks under it (D125r)
    if (!marksOn()) q.set("marks", "0");   // D125t: Diff marks off, every box solid
    if (off.size) q.set("hide", [...off].join(","));
    return base + encodeURIComponent(frames[at].file) + "?" + q;
  }
  const marksOn = () => !window.reviewMarks || window.reviewMarks.on();
  function selected() { return view && view.masks.find(m => m.id === sel); }
  // the score slider (D125r): objects SAM scored under it are hidden, and deleted on Accept (Undo brings them back);
  // areas and masks added by hand always show
  function hidden(id) {
    const m = view && view.masks.find(k => k.id === id);
    return !!m && m.kind === "object" && !m.added && m.score != null && m.score < thr;
  }
  // Nick 2026-12-03: a class's legend chip shows or hides its masks and boxes on the picture (u: untagged urchins);
  // a hidden class is not picked by a click nor visited by Tab. Kept while the page is open
  const off = new Set();
  const keyOf = m => (m.class_id == null ? "u" : String(m.class_id));
  const offId = id => { const m = view && view.masks.find(k => k.id === id); return !!m && off.has(keyOf(m)); };
  const order = () => (view ? view.order.filter(id => !hidden(id) && !offId(id)) : []);
  const untagged = () => (view ? view.untagged.filter(id => !hidden(id)) : []);
  function colourOf(id) {
    return data.colours[id] || "#888";
  }
  // Tab (bite 4b): the next untagged urchin after the selected mask in reading order, wrapping
  // Tab: untagged urchins and, on frames made from OWL stills, masks SAM and OWL disagree on (one source only; D125)
  function pending() { return view ? untagged().concat((view.to_check || []).filter(id => !hidden(id))).filter(id => !offId(id)) : []; }
  function nextUntagged() {
    if (!view || !pending().length) return null;
    const ord = order();
    const start = sel != null ? ord.indexOf(sel) : place != null ? place - 1 : -1;
    for (let k = 1; k <= ord.length; k++) {
      const id = ord[(start + k + ord.length) % ord.length];
      if (pending().includes(id)) return id;
    }
    return null;
  }
  // Tab / Shift+Tab (Nick, 2026-11-30): the next untagged urchin while there is one; otherwise the next or previous
  // object in reading order. Only the close-up follows (Nick 2026-12-03: the big picture keeps its zoom)
  function goNext(back) {
    if (!view) return;
    const next = back ? null : nextUntagged();
    if (next != null) { sel = next; place = null; render(); redraw(); return; }
    const ord = order();
    if (!ord.length) { msg("No objects on this frame.", true); return; }
    const k = ord.indexOf(sel), n = ord.length;
    if (k >= 0) sel = ord[(k + (back ? -1 : 1) + n) % n];
    else if (place != null) sel = ord[((back ? place - 1 : place) % n + n) % n];   // the masks after it moved up one
    else sel = ord[back ? n - 1 : 0];
    place = null;
    render();
    redraw();
  }

  function render() {
    const m = selected();
    const n = m ? order().indexOf(m.id) : -1;
    $("rv-selected").textContent = m
      ? (n >= 0 ? (n + 1) + " of " + order().length + " · " : "") + m.name + (m.score != null ? " · " + m.score.toFixed(2) : "") + (m.flag ? " · overlaps" : "") +
        (m.added ? " · added" : "") + (m.to_check ? " · " + (m.source === "box" ? "OWL" : "SAM") + " only" : "")
      : "";
    const box = $("rv-class");
    box.disabled = !m;
    box.value = "";
    const list = $("rv-classes");
    list.replaceChildren(...data.class_info.filter(c => m && c.kind === m.kind)
      .map(c => { const o = el("option"); o.value = c.name; return o; }));
    $("rv-delete").disabled = !m;
    const types = view.types || [];
    $("rv-types").replaceChildren(...types.map(t => {
      const b = el("button", "rv-type");
      b.type = "button"; b.dataset.type = t.id; b.disabled = !(m && m.urchin);
      const sw = el("span", "swatch"); sw.style.background = colourOf(t.id);
      b.append(sw, t.name);
      if (t.key) b.append(el("kbd", null, t.key));
      b.title = "Tag the selected urchin " + t.name;
      return b;
    }));
    const all = $("rv-tag-all");
    all.hidden = !types.length;
    if (types.length) {
      all.textContent = "Tag rest " + types[0].name + " (" + untagged().length + ")";
      all.dataset.type = types[0].id;
      all.disabled = !untagged().length;
    }
    const cu = $("rv-closeup");
    if (m) {
      cu.src = data.project + "/closeup/" + encodeURIComponent(view.frame) + "?mask=" + m.id +
        "&zoom=" + ZOOMS[cz] + "&v=" + version;
      cu.hidden = false;
      $("rv-noobj").hidden = true;
    } else clearCloseup(view.masks.some(k => k.kind === "object") ? "Click a mask or press Tab" : "No objects on this frame");
    const st = view.state;
    $("rv-accept").hidden = st.accepted || queue.length > 0;
    $("rv-reopen").hidden = !st.accepted || queue.length > 0;
    ui.drops(st.accepted ? 0 : view.masks.filter(k => hidden(k.id)).length,
             st.accepted ? 0 : view.masks.filter(k => !hidden(k.id) && offId(k.id)).length);
    const check = (view.to_check || []).filter(id => !hidden(id)).length;
    ui.status((st.accepted ? "Accepted" : "To do") + (untagged().length ? " · " + untagged().length + " untagged" : "") +
              (check ? " · " + check + " SAM ≠ OWL" : ""), st.accepted);
    // legend: this frame's masks shown, per class; each chip shows or hides its class (the counts stay)
    const counts = {};
    view.masks.filter(k => !hidden(k.id)).forEach(k => {
      const key = keyOf(k);
      counts[key] = counts[key] || {name: k.name, colour: k.colour, n: 0};
      counts[key].n++;
    });
    ui.legend(Object.entries(counts).sort((a, b) => a[1].name.localeCompare(b[1].name))
      .map(([key, c]) => ({name: c.name, colour: c.colour, n: c.n, off: off.has(key), toggle: () => {
        off.has(key) ? off.delete(key) : off.add(key);
        if (sel != null && offId(sel)) sel = null;
        render(); redraw();
      }}))
      // D125u: the SAM ≠ OWL row's chip is the Diff marks toggle (M)
      .concat(check ? [{name: "SAM ≠ OWL", dots: true, n: check, off: !marksOn(),
                        toggle: () => window.reviewMarks && window.reviewMarks.toggle()}] : []));
    viewer.querySelectorAll('input[name="rv-split"]').forEach(r => {
      r.checked = r.value === (st.split_ok == null ? "" : st.split_ok ? "yes" : "no");
    });
    $("rv-checked").replaceChildren(...data.class_info.map(c => {
      const l = el("label");
      const cb = el("input");
      cb.type = "checkbox"; cb.dataset.cid = c.id; cb.checked = st.checked.includes(c.id);
      l.append(cb, " " + c.name);
      return l;
    }));
    const row = document.querySelector('#label-frames tr[data-file="' + CSS.escape(view.frame) + '"]');
    if (row) row.querySelector(".st").textContent = st.accepted ? "accepted" : "to do";
    // Nick 2026-12-03: the thumbnail tile and the "N of M frames" line follow (one call for both review pages)
    frames[at].accepted = st.accepted;
    if (window.reviewGrid) window.reviewGrid.mark(view.frame, st.accepted);
  }
  // never show a mask of another frame (Nick, 2026-11-30): the close-up is emptied first
  function clearCloseup(text) {
    const cu = $("rv-closeup");
    cu.hidden = true;
    cu.removeAttribute("src");
    $("rv-noobj").textContent = text || "";
    $("rv-noobj").hidden = !text;
  }
  // the first object to review on a frame: an untagged urchin first, else the first in reading order
  function firstObject() {
    if (!view) return null;
    return nextUntagged() ?? (order().length ? order()[0] : null);
  }
  function redraw() {
    frames[at].src = picture();
    window.viewerShow(at, true);
  }
  async function load(i, keepSel) {
    at = i;
    if (!keepSel) { sel = null; place = null; view = null; clearCloseup(" "); }
    const file = frames[i].file;
    document.querySelectorAll("#label-frames tr").forEach(r =>
      r.classList.toggle("current", r.dataset.file === file));
    const r = await fetch(data.project + "/frame/" + encodeURIComponent(file), {cache: "no-store"});
    const d = await r.json();
    if (at < 0 || frames[at].file !== file) return;   // moved on meanwhile: that frame loads itself
    if (!r.ok) { msg(d.error || "cannot load this frame"); return; }
    view = d;
    msg("");
    if (!keepSel) {   // a new frame: its first object, drawn fitted (not at the last frame's zoom)
      sel = firstObject();
      if (sel != null) { frames[at].src = picture(); window.viewerShow(at); }
    }
    render();
  }
  function showTotals(totals) {
    (totals || []).forEach(t => {
      const row = document.querySelector('#label-totals tr[data-id="' + t.id + '"]');
      if (!row) return;
      row.querySelector(".n-obj").textContent = t.objects;
      row.querySelector(".n-fr").textContent = t.frames;
      row.querySelector("progress").value = Math.min(t.objects, 150);
      row.querySelector(".n-no").textContent = t.split_no;
    });
  }
  async function act(body, advance) {
    if (at < 0) return;
    const was = view && sel != null ? order().indexOf(sel) : -1;
    const r = await fetch(data.project + "/act/" + encodeURIComponent(frames[at].file), {
      method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) { msg(d.error || "not done"); return; }
    view = d;
    if (!selected()) { if (was >= 0) place = was; sel = null; }
    msg(d.note, true);
    showTotals(d.totals);
    if (advance && untagged().length) { sel = nextUntagged(); render(); redraw(); return; }
    render();
    redraw();
  }
  function open(i) {
    at = i; sel = null;
    ui.sizePanel();
    frames.forEach(f => { f.src = ""; });   // a frame not drawn yet is drawn on arrival
    frames[i].src = picture();
    window.openViewer(frames, i);
    load(i);
  }

  // viewer.js tells us which frame it shows; on a new one (arrows, < >) draw it and load its masks
  document.addEventListener("viewer:show", e => {
    if (e.detail.i === at) return;
    at = e.detail.i; sel = null;
    redraw();
    load(at);
  });
  // Add missed objects (bite 5b, D46; Nick 2026-12-09: queue several, then one run). In add mode each click or dragged
  // box joins this frame's queue (dashed, its class's colour); Run SAM (Enter) sends them all as one job, so SAM loads
  // once. A click on a queued one selects it and X / Delete drops it (else the last one); Esc drops them all. The viewer stays on this frame while any are queued.
  let adding = false, qsel = -1;   // qsel: the queued box or click selected (-1: none)
  const qsvg = $("rv-queue");
  function placeQueue() {   // the SVG covers the picture exactly, wherever viewer.js put it
    const r = img.getBoundingClientRect(), v = viewer.getBoundingClientRect();
    Object.assign(qsvg.style, {left: r.left - v.left + "px", top: r.top - v.top + "px",
                               width: r.width + "px", height: r.height + "px"});
  }
  new MutationObserver(placeQueue).observe(img, {attributes: true, attributeFilter: ["style"]});
  window.addEventListener("resize", placeQueue);
  function drawQueue() {
    const W = img.naturalWidth || 1, H = img.naturalHeight || 1;
    qsvg.setAttribute("viewBox", "0 0 " + W + " " + H);
    qsvg.innerHTML = queue.map((q, k) => {
      const c = colourOf(q.class_id), n = k + 1, sw = k === qsel ? 4 : 2;
      if (q.point) {
        const [x, y] = q.point;
        return `<circle cx="${x}" cy="${y}" r="6" fill="none" stroke="${c}" stroke-width="${sw}" vector-effect="non-scaling-stroke"/>` +
          `<text x="${x + 8}" y="${y - 8}" fill="${c}" font-size="${W / 60}" font-family="monospace">${n}</text>`;
      }
      const [x0, y0, x1, y1] = q.box;
      return `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="${k === qsel ? "rgba(255,255,255,.15)" : "none"}" stroke="${c}" stroke-width="${sw}" ` +
        `stroke-dasharray="6 4" vector-effect="non-scaling-stroke"/>` +
        `<text x="${x0}" y="${y0 - 4}" fill="${c}" font-size="${W / 60}" font-family="monospace">${n}</text>`;
    }).join("");
    placeQueue();
    const run = $("rv-run");
    run.hidden = !queue.length;
    const done = !!(view && view.state.accepted);   // one main button: Run SAM while boxes wait
    $("rv-accept").hidden = !!queue.length || done;
    $("rv-reopen").hidden = !!queue.length || !done;
    run.innerHTML = "Run SAM · " + queue.length + " <kbd>Enter</kbd>";
  }
  function setAdding(on) {
    adding = on;
    window.viewerBoxMode = on;
    if (!on) queue = [];
    qsel = -1;
    $("rv-add").classList.toggle("on", on);
    $("rv-add").innerHTML = on ? "Click or drag · Esc cancels" : "+ Object <kbd>A</kbd>";
    drawQueue();
  }
  window.viewerHold = () => {
    if (!queue.length) return false;
    msg("Run SAM or Esc first: " + queue.length + " queued.");
    return true;
  };
  function queuedAt(x, y) {   // the newest queued box around (x, y), or click within 12 screen px
    const tol = 12 * img.naturalWidth / (img.getBoundingClientRect().width || 1);
    for (let k = queue.length - 1; k >= 0; k--) {
      const q = queue[k];
      if (q.box ? x >= q.box[0] && x <= q.box[2] && y >= q.box[1] && y <= q.box[3]
                : Math.hypot(x - q.point[0], y - q.point[1]) <= tol) return k;
    }
    return -1;
  }
  function enqueue(q) {
    qsel = -1;
    q.class_id = Number($("rv-add-class").value);
    queue.push(q);
    drawQueue();
  }
  async function runQueue() {
    const frame = frames[at].file;
    const scale = view.width / img.naturalWidth;
    const px = v => Math.max(0, Math.round(v * scale));
    const items = queue.map(q => q.point ? {class_id: q.class_id, point: q.point.map(px)}
      : {class_id: q.class_id, box: [px(q.box[0]), px(q.box[1]), Math.min(view.width, px(q.box[2])),
                                     Math.min(view.height, px(q.box[3]))]});
    const r = await fetch(data.project + "/add/" + encodeURIComponent(frame), {
      method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify({items})});
    const d = await r.json();
    if (!r.ok) { msg(d.error || "not added"); return; }
    setAdding(false);
    msg("SAM: queued", true);
    let seen = null;
    for (;;) {
      await new Promise(res => setTimeout(res, 1500));
      const j = await (await fetch(data.project + "/job/" + d.job_id, {cache: "no-store"})).json();
      const end = ["done", "failed", "cancelled"].includes(j.state);
      const here = frames[at] && frames[at].file === frame;
      if (here && (end || j.line !== seen)) {   // each mask shows as soon as it is saved
        seen = j.line;
        const before = new Set(view.masks.map(m => m.id));
        await load(at, true);
        const added = view.masks.find(m => !before.has(m.id));
        if (added) { sel = added.id; render(); }
        redraw();
      }
      if (end) {
        msg((j.state === "done" ? "" : j.state + ": ") + (j.message || j.line), j.state === "done");
        return;
      }
      if (here && j.line) msg("SAM: " + j.state + " · " + j.line, true);
    }
  }
  window.viewerBox = (x0, y0, x1, y1, i) => {
    if (adding && view && i === at) enqueue({box: [x0, y0, x1, y1]});
  };
  $("rv-run").addEventListener("click", e => { e.currentTarget.blur(); if (queue.length) runQueue(); });
  window.addEventListener("keydown", e => {   // before viewer.js, which closes the viewer on Esc
    if (!adding || viewer.hidden || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target instanceof Element && e.target.closest("input:not([type=range]), select, textarea")) return;
    if (e.key === "Escape") setAdding(false);
    else if (e.key === "Enter" && queue.length) runQueue();
    else if (["x", "X", "Delete", "Backspace"].includes(e.key) && queue.length) {
      queue.splice(qsel >= 0 ? qsel : queue.length - 1, 1);
      qsel = -1;
      drawQueue();
    }
    else return;
    e.stopImmediatePropagation(); e.preventDefault();
  }, true);

  window.viewerPick = (x, y, i) => {
    if (!view || i !== at || !img.naturalWidth) return false;
    if (adding) {
      const k = queuedAt(x, y);
      if (k >= 0) { qsel = qsel === k ? -1 : k; drawQueue(); } else enqueue({point: [x, y]});
      return true;
    }
    const fx = Math.floor(x * view.width / img.naturalWidth), fy = Math.floor(y * view.height / img.naturalHeight);
    fetch(data.project + "/at/" + encodeURIComponent(frames[at].file) + "?x=" + fx + "&y=" + fy + "&min=" + thr +
          "&hide=" + [...off].join(","), {cache: "no-store"})
      .then(r => r.json()).then(d => {
        sel = d.mask_id == null ? null : d.mask_id;
        place = null;
        render();
        redraw();
      });
    return true;
  };

  document.querySelectorAll('#label-frames button[data-i]').forEach(b =>
    b.addEventListener("click", () => open(Number(b.dataset.i))));
  function nextTodo() {
    const i = frames.findIndex((f, k) => !f.accepted && k > at);
    return i >= 0 ? i : frames.findIndex(f => !f.accepted);
  }
  window.reviewOpen = open;   // the grid (reviewgrid.js) opens a frame here: a tile click or Review next
  // Enter (Nick, 2026-11-30, option B): accept; on an accepted frame, fully checked for every class;
  // when that is done too, the next frame to do
  async function enter() {
    if (!view) return;
    const st = view.state;
    if (!st.accepted) {
      await act({action: "accept", below: thr});   // D125r: masks under the score slider are deleted with it
      if (view.state.accepted) msg(view.note.replace("frame accepted", "Accepted") + " · Enter again only if the whole frame is checked: ticks every class, areas too", true);
    } else if (data.class_info.some(c => !st.checked.includes(c.id))) {
      await act({action: "checked_all"});
      msg("Fully checked · Enter: next frame", true);
    } else {
      const j = nextTodo();
      if (j >= 0) window.viewerShow(j); else msg("Every frame is accepted.", true);
    }
  }
  function toggleMasks(on) {
    masksOff = !on;
    if (at >= 0) redraw();
  }
  let scoreWait = null;
  ui = window.reviewPanel({
    addKey: "a",
    next: goNext,
    del() { if (sel != null) act({action: "delete", mask_ids: [sel]}); },
    accept: enter,
    undo() { act({action: "undo"}); },
    add() { setAdding(!adding); },
    show: toggleMasks,
    score(v) {   // the picture follows once the slider rests (each picture is drawn by the server)
      thr = v;
      if (!view) return;
      if (sel != null && hidden(sel)) sel = null;
      render();
      clearTimeout(scoreWait);
      scoreWait = setTimeout(redraw, 150);
    },
    zoom(i) { cz = i; if (view) render(); },
    key(e) {   // P / R / B tag the selected urchin (bite 4b); M: Diff marks on / off (D125t)
      const k = e.key.toLowerCase();
      if (k === "m" && window.reviewMarks) { window.reviewMarks.toggle(); return true; }
      const type = view && (view.types || []).find(t => t.key && t.key.toLowerCase() === k);
      if (!type) return false;
      const m = selected();
      if (m && m.urchin) act({action: "tag", mask_ids: [sel], class_id: type.id}, true);
      else msg("Select an urchin first (click it, or Tab).");
      return true;
    },
  });
  document.addEventListener("reviewmarks", () => { if (view) { render(); redraw(); } });
  viewer.querySelectorAll('input[name="rv-mode"]').forEach(r => r.addEventListener("change", () => {
    mode = r.value; r.blur(); redraw();
  }));
  // a ticked box or radio gives the keys back at once, so Space hides the masks instead of ticking it again
  viewer.querySelectorAll('input[name="rv-split"]').forEach(r => r.addEventListener("change", () => {
    r.blur();
    act({action: "split", ok: r.value === "" ? null : r.value === "yes"});
  }));
  $("rv-checked").addEventListener("change", e => {
    const cb = e.target;
    if (cb.blur) cb.blur();
    if (cb.dataset && cb.dataset.cid) act({action: "checked", class_id: Number(cb.dataset.cid), checked: cb.checked});
  });
  $("rv-class").addEventListener("change", e => {
    const c = data.class_info.find(c => c.name.toLowerCase() === e.target.value.trim().toLowerCase());
    if (!c) { msg("No class named " + JSON.stringify(e.target.value) + "."); return; }
    if (sel != null) act({action: "class", mask_ids: [sel], class_id: c.id});
  });
  $("rv-types").addEventListener("click", e => {
    const b = e.target instanceof Element && e.target.closest("[data-type]");
    if (b) b.blur();
    if (b && sel != null) act({action: "tag", mask_ids: [sel], class_id: Number(b.dataset.type)}, true);
  });
  $("rv-tag-all").addEventListener("click", e => {
    e.currentTarget.blur();
    act({action: "tag_all", class_id: Number(e.currentTarget.dataset.type)});
  });
  $("rv-reopen").addEventListener("click", e => { e.currentTarget.blur(); act({action: "reopen"}); });
  // Clean up's Fix (Nick, 2026-12-16): the page lists only the stills to fix; open the first one at once
  if (new URLSearchParams(location.search).get("fix") && frames.length) open(0);
})();

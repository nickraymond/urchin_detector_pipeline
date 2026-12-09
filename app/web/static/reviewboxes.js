// Review boxes (OWL_FLOW_SPEC step 4, D125): OWL's boxes on a still. The viewer and its side panel are the review
// module's (reviewpanel.js: keys, fold, close-up zoom, show, score, legend; D125r); this script is the boxes' data.
// viewer.js does the picture, zoom and pan; boxes are fractions of the picture, drawn in an SVG laid over it.
// Tab / Shift+Tab next / previous box (the close-up shows it; the big picture keeps its zoom) · X delete · B draw a box
// · Space boxes on/off · [ ] close-up zoom · Enter accept (then the next still to check) · Z undo · ` fold the panel.
// Accept saves the boxes shown (under the score slider = dropped); nothing is saved before it.
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("rb-data").textContent);
  const viewer = document.getElementById("viewer");
  if (!viewer || !window.openViewer || !window.reviewPanel) return;
  const $ = id => document.getElementById(id);
  const img = viewer.querySelector("img"), svg = $("rb-svg");
  const stills = data.stills;
  const url = (what, s) => data.base + what + "?code=" + s.code + "&t=" + s.t;
  const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  const list = stills.map(s => ({src: url("image", s), caption: s.video + " · " + fmt(s.t)}));
  const CZ = [3, 2, 1.4, 1.1];   // close-up: the box's longer side × this
  // items: {p, s, xy, owl}: owl = from OWL (hidden under the score slider), else kept or drawn (always shown)
  let at = -1, items = [], thr = 0.3, sel = -1, show = true, undo = [], checked = false;
  // after a delete, where the deleted box stood among those shown: Tab goes on from there, not back to the first box
  // (Nick, 2026-12-08: "it starts be back at the start of the loop"; Review masks has had this since #217, and this
  // page's own next() never got it when the two pages became one module, #266)
  let gap = -1;
  let ui = null;

  const colour = p => data.colours[p] || "#ffcc00";
  const name = p => ($("rv-class").querySelector('option[value="' + CSS.escape(p) + '"]') || {}).textContent || p;
  const shown = () => items.map((b, i) => [b, i]).filter(([b]) => !b.owl || b.s >= thr);
  function snap() { undo.push(JSON.stringify({items, thr})); }

  function place() {   // the SVG covers the picture exactly, wherever viewer.js put it
    const r = img.getBoundingClientRect(), v = viewer.getBoundingClientRect();
    Object.assign(svg.style, {left: r.left - v.left + "px", top: r.top - v.top + "px",
                              width: r.width + "px", height: r.height + "px"});
  }
  new MutationObserver(place).observe(img, {attributes: true, attributeFilter: ["style"]});
  window.addEventListener("resize", place);

  function draw() {
    const vis = shown();
    if (sel >= 0 && !vis.some(([, i]) => i === sel)) sel = -1;
    svg.style.display = show ? "" : "none";
    svg.innerHTML = vis.map(([b, i]) => {
      const [x0, y0, x1, y1] = b.xy;
      return `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" stroke="${colour(b.p)}" ` +
        `vector-effect="non-scaling-stroke" stroke-width="${i === sel ? 4 : 2}" fill="${i === sel ? "rgba(255,255,255,.15)" : "none"}"/>`;
    }).join("");
    const per = {};
    vis.forEach(([b]) => { per[b.p] = (per[b.p] || 0) + 1; });
    ui.legend(Object.keys(per).sort().map(p => ({name: name(p), colour: colour(p), n: per[p]})));
    ui.setScore(thr);
    ui.drops(items.filter(b => b.owl && b.s < thr).length);
    ui.status(checked ? "Checked" : "To check", checked);
    const b = items[sel];
    $("rv-selected").textContent = b ? (vis.findIndex(([, i]) => i === sel) + 1) + " of " + vis.length + " · " +
      name(b.p) + " · " + (b.owl || b.s < 1 ? b.s.toFixed(2) : "drawn") : vis.length + " boxes";
    $("rv-class").disabled = $("rv-delete").disabled = !b;
    if (b) $("rv-class").value = b.p;
    closeup();
    place();
  }
  function closeup() {
    const c = $("rb-closeup"), g = c.getContext("2d"), b = items[sel];
    g.clearRect(0, 0, c.width, c.height);
    if (!b || !img.naturalWidth) return;
    const W = img.naturalWidth, H = img.naturalHeight, [x0, y0, x1, y1] = b.xy;
    const side = Math.max((x1 - x0) * W, (y1 - y0) * H) * CZ[ui.zoom()], cx = (x0 + x1) / 2 * W, cy = (y0 + y1) / 2 * H;
    const k = Math.min(c.width / side, c.height / side), w = c.width / k, h = c.height / k;
    g.drawImage(img, cx - w / 2, cy - h / 2, w, h, 0, 0, c.width, c.height);
    g.strokeStyle = colour(b.p); g.lineWidth = 2;
    g.strokeRect((x0 * W - (cx - w / 2)) * k, (y0 * H - (cy - h / 2)) * k, (x1 - x0) * W * k, (y1 - y0) * H * k);
  }
  async function load(i) {
    at = i; sel = -1; gap = -1; undo = []; items = []; ui.msg("Loading…", true); draw();
    const r = await fetch(url("still", stills[i]), {cache: "no-store"});
    const d = await r.json();
    if (!r.ok) { ui.msg(d.error || "Could not load this still."); return; }
    checked = d.checked; thr = d.threshold;
    items = d.checked ? d.boxes.map(b => ({p: b[0], s: b[1], xy: b[2], owl: false}))
                      : d.owl.map(b => ({p: b[0], s: b[1], xy: b[2], owl: true}));
    ui.msg(""); draw();
  }

  async function accept() {
    const s = stills[at], boxes = shown().map(([b]) => [b.p, b.s, b.xy]);
    const r = await fetch(url("still", s), {method: "POST", headers: {"Content-Type": "application/json"},
                                            body: JSON.stringify({boxes})});
    const d = await r.json();
    if (!r.ok) { ui.msg(d.error || "Not saved."); return; }
    s.checked = true;
    const tile = document.querySelector('.rgrid .tile[data-i="' + at + '"]');   // the tiles are the stills, in order
    if (tile && window.reviewGrid) window.reviewGrid.mark(tile.dataset.file, true);   // the tile and the "N of M" line
    const next = stills.findIndex((x, j) => j > at && !x.checked);
    const any = next >= 0 ? next : stills.findIndex(x => !x.checked);
    if (any >= 0) window.viewerShow(any); else { checked = true; ui.msg("All stills checked.", true); draw(); }
  }
  function boxMode(on) {
    window.viewerBoxMode = on;
    $("rv-add").classList.toggle("on", on);
    viewer.classList.toggle("drawing", on);
  }

  ui = window.reviewPanel({
    addKey: "b",
    next(back) {   // Nick 2026-12-02 / 03: only the close-up follows; Shift+Tab goes back
      const vis = shown();
      if (!vis.length) return;
      sel = window.reviewNext(vis.map(([, i]) => i), sel, gap, back);
      gap = -1;
      draw();
    },
    del() {
      if (sel < 0) return;
      snap();
      gap = shown().findIndex(([, i]) => i === sel);
      items.splice(sel, 1); sel = -1; draw();
    },
    accept,
    undo() { if (undo.length) { ({items, thr} = JSON.parse(undo.pop())); sel = -1; gap = -1; draw(); } },
    add() { boxMode(!window.viewerBoxMode); },
    show(on) { show = on; draw(); },
    score(v) { thr = v; gap = -1; draw(); },   // a drag is one undo step (the pointerdown below); a new score drops the place (QE nit)
    zoom() { closeup(); },
  });
  $("rv-thr").addEventListener("pointerdown", snap);

  document.addEventListener("viewer:show", e => load(e.detail.i));
  img.addEventListener("load", () => { closeup(); place(); });
  window.viewerBox = (x0, y0, x1, y1) => {
    const W = img.naturalWidth, H = img.naturalHeight, c = v => Math.min(1, Math.max(0, v));
    boxMode(false);
    if (x1 - x0 < 4 || y1 - y0 < 4) return;
    snap();
    items.push({p: $("rv-add-class").value, s: 1, xy: [c(x0 / W), c(y0 / H), c(x1 / W), c(y1 / H)], owl: false});
    sel = items.length - 1; draw();
  };
  window.viewerPick = (x, y) => {   // a click on the picture selects the smallest box under it
    if (window.viewerBoxMode || !img.naturalWidth) return false;
    const fx = x / img.naturalWidth, fy = y / img.naturalHeight;
    const area = b => (b.xy[2] - b.xy[0]) * (b.xy[3] - b.xy[1]);
    const hit = shown().filter(([b]) => b.xy[0] <= fx && fx <= b.xy[2] && b.xy[1] <= fy && fy <= b.xy[3])
      .sort((a, b) => area(a[0]) - area(b[0]));
    if (!hit.length) return false;
    sel = hit[0][1]; draw(); return true;
  };
  $("rv-class").addEventListener("change", e => { if (sel >= 0) { snap(); items[sel].p = e.target.value; draw(); } });

  // the grid (reviewgrid.js) opens a still here: a tile click or Review next
  window.reviewOpen = i => window.openViewer(list, i);
})();

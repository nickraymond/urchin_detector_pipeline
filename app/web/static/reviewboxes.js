// Review boxes (OWL_FLOW_SPEC step 4, D125): OWL's boxes on a still, in Review labels' viewer shell (viewer.js
// does the picture, zoom, pan and box drawing). Boxes are fractions of the picture, drawn in an SVG laid over it.
// Keys: Tab next box · X delete · B draw a box · Space boxes on/off · [ ] close-up zoom · Enter accept (then the
// next still to check) · Z undo · ` fold the panel. Accept saves the boxes shown; nothing is saved before it.
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("rb-data").textContent);
  const viewer = document.getElementById("viewer");
  if (!viewer || !window.openViewer) return;
  const $ = id => document.getElementById(id);
  const img = viewer.querySelector("img"), svg = $("rb-svg"), panel = viewer.querySelector(".v-review");
  const stills = data.stills;
  const url = (what, s) => data.base + what + "?code=" + s.code + "&t=" + s.t;
  const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  const list = stills.map(s => ({src: url("image", s), caption: s.video + " · " + fmt(s.t)}));
  const CZ = [3, 2, 1.4, 1.1];   // close-up: the box's longer side × this
  // items: {p, s, xy, owl}: owl = from OWL (hidden under the score slider), else kept or drawn (always shown)
  let at = -1, items = [], thr = 0.3, sel = -1, show = true, cz = 0, undo = [], checked = false;

  const colour = p => data.colours[p] || "#ffcc00";
  const shown = () => items.map((b, i) => [b, i]).filter(([b]) => !b.owl || b.s >= thr);
  function snap() { undo.push(JSON.stringify({items, thr})); }
  function msg(t, bad) { $("rb-msg").textContent = t || ""; $("rb-msg").classList.toggle("error", !!bad); }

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
    $("rb-legend").innerHTML = Object.keys(per).sort().map(p =>
      `<span><i style="background:${colour(p)}"></i>${p} ${per[p]}</span>`).join(" ");
    $("rb-thr").value = thr; $("rb-thr-v").textContent = thr.toFixed(2);
    $("rb-status").textContent = checked ? "Checked" : "To check";
    const b = items[sel];
    $("rb-selected").textContent = b ? (vis.findIndex(([, i]) => i === sel) + 1) + " of " + vis.length + " · " +
      b.p + " · " + (b.owl || b.s < 1 ? b.s.toFixed(2) : "drawn") : vis.length + " boxes";
    $("rb-class").disabled = $("rb-delete").disabled = !b;
    if (b) $("rb-class").value = b.p;
    closeup();
    place();
  }
  function closeup() {
    const c = $("rb-closeup"), g = c.getContext("2d"), b = items[sel];
    g.clearRect(0, 0, c.width, c.height);
    if (!b || !img.naturalWidth) return;
    const W = img.naturalWidth, H = img.naturalHeight, [x0, y0, x1, y1] = b.xy;
    const side = Math.max((x1 - x0) * W, (y1 - y0) * H) * CZ[cz], cx = (x0 + x1) / 2 * W, cy = (y0 + y1) / 2 * H;
    const k = Math.min(c.width / side, c.height / side), w = c.width / k, h = c.height / k;
    g.drawImage(img, cx - w / 2, cy - h / 2, w, h, 0, 0, c.width, c.height);
    g.strokeStyle = colour(b.p); g.lineWidth = 2;
    g.strokeRect((x0 * W - (cx - w / 2)) * k, (y0 * H - (cy - h / 2)) * k, (x1 - x0) * W * k, (y1 - y0) * H * k);
  }
  function focusSel() {
    const b = items[sel];
    if (!b || !img.naturalWidth || !window.viewerFocus) return;
    const W = img.naturalWidth, H = img.naturalHeight, [x0, y0, x1, y1] = b.xy;
    const mx = (x1 - x0) * W * 1.5, my = (y1 - y0) * H * 1.5;
    window.viewerFocus(x0 * W - mx, y0 * H - my, x1 * W + mx, y1 * H + my);
  }

  async function load(i) {
    at = i; sel = -1; undo = []; items = []; msg("Loading…"); draw();
    const r = await fetch(url("still", stills[i]), {cache: "no-store"});
    const d = await r.json();
    if (!r.ok) { msg(d.error || "Could not load this still.", true); return; }
    checked = d.checked; thr = d.threshold;
    items = d.checked ? d.boxes.map(b => ({p: b[0], s: b[1], xy: b[2], owl: false}))
                      : d.owl.map(b => ({p: b[0], s: b[1], xy: b[2], owl: true}));
    msg(""); draw();
  }
  document.addEventListener("viewer:show", e => load(e.detail.i));
  img.addEventListener("load", () => { closeup(); place(); });

  async function accept() {
    const s = stills[at], boxes = shown().map(([b]) => [b.p, b.s, b.xy]);
    const r = await fetch(url("still", s), {method: "POST", headers: {"Content-Type": "application/json"},
                                            body: JSON.stringify({boxes})});
    const d = await r.json();
    if (!r.ok) { msg(d.error || "Not saved.", true); return; }
    s.checked = true;
    const tile = document.querySelectorAll("#rb-list .tile")[at];   // the tiles are the stills, in order
    if (tile) { tile.className = "tile done"; tile.querySelector(".st").textContent = "checked"; }
    const tot = $("rb-totals").firstChild;   // "N stills · M to check"
    if (tot) tot.textContent = stills.length + " stills · " + stills.filter(x => !x.checked).length + " to check ";
    const next = stills.findIndex((x, j) => j > at && !x.checked);
    const any = next >= 0 ? next : stills.findIndex(x => !x.checked);
    if (any >= 0) window.viewerShow(any); else { checked = true; msg("All stills checked."); draw(); }
  }
  function del() { if (sel < 0) return; snap(); items.splice(sel, 1); sel = -1; draw(); }
  function nextBox() {
    const vis = shown();
    if (!vis.length) return;
    const k = vis.findIndex(([, i]) => i === sel);
    sel = vis[(k + 1) % vis.length][1]; draw(); focusSel();
  }
  function boxMode(on) {
    window.viewerBoxMode = on;
    $("rb-add").classList.toggle("on", on);
    viewer.classList.toggle("drawing", on);
  }
  window.viewerBox = (x0, y0, x1, y1) => {
    const W = img.naturalWidth, H = img.naturalHeight, c = v => Math.min(1, Math.max(0, v));
    boxMode(false);
    if (x1 - x0 < 4 || y1 - y0 < 4) return;
    snap();
    items.push({p: $("rb-add-class").value, s: 1, xy: [c(x0 / W), c(y0 / H), c(x1 / W), c(y1 / H)], owl: false});
    sel = items.length - 1; draw();
  };
  window.viewerPick = (x, y) => {   // a click on the picture selects the smallest box under it
    if (window.viewerBoxMode || !img.naturalWidth) return false;
    const fx = x / img.naturalWidth, fy = y / img.naturalHeight;
    const hit = shown().filter(([b]) => b.xy[0] <= fx && fx <= b.xy[2] && b.xy[1] <= fy && fy <= b.xy[3])
      .sort((a, b) => (a[0].xy[2] - a[0].xy[0]) * (a[0].xy[3] - a[0].xy[1]) - (b[0].xy[2] - b[0].xy[0]) * (b[0].xy[3] - b[0].xy[1]));
    if (!hit.length) return false;
    sel = hit[0][1]; draw(); return true;
  };

  $("rb-class").addEventListener("change", e => { if (sel >= 0) { snap(); items[sel].p = e.target.value; draw(); } });
  $("rb-delete").addEventListener("click", del);
  $("rb-add").addEventListener("click", () => boxMode(!window.viewerBoxMode));
  $("rb-accept").addEventListener("click", accept);
  $("rb-undo").addEventListener("click", () => { if (undo.length) { ({items, thr} = JSON.parse(undo.pop())); sel = -1; draw(); } });
  $("rb-thr").addEventListener("input", e => { thr = Number(e.target.value); draw(); });
  $("rb-thr").addEventListener("pointerdown", snap);
  $("rb-show").addEventListener("click", () => { show = !show; $("rb-show").setAttribute("aria-checked", String(show)); draw(); });
  $("rb-cz").addEventListener("click", e => {
    const b = e.target.closest("[data-czi]");
    if (!b) return;
    cz = Number(b.dataset.czi);
    $("rb-cz").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    closeup();
  });
  function sizePanel() {
    const w = panel.classList.contains("collapsed") ? 44 : 320;
    viewer.dataset.inset = String(w); viewer.dataset.side = "left";
    viewer.style.setProperty("--side", w + "px");
    if (window.viewerFit) window.viewerFit();
  }
  function togglePanel() { panel.classList.toggle("collapsed"); sizePanel(); }
  panel.querySelector(".rv-toggle").addEventListener("click", togglePanel);
  sizePanel();

  document.addEventListener("keydown", e => {
    if (viewer.hidden || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target instanceof Element && e.target.closest("input:not([type=range]), select, textarea")) return;
    const k = e.key;
    if (k === "Tab") nextBox();
    else if (k === "x" || k === "X" || k === "Delete" || k === "Backspace") del();
    else if (k === "b" || k === "B") boxMode(!window.viewerBoxMode);
    else if (k === " ") $("rb-show").click();
    else if (k === "Enter") accept();
    else if (k === "z" || k === "Z") $("rb-undo").click();
    else if (k === "[" || k === "]") { cz = Math.max(0, Math.min(3, cz + (k === "]" ? 1 : -1))); $("rb-cz").querySelectorAll("button")[cz].click(); }
    else if (k === "`") togglePanel();
    else return;
    e.preventDefault();
  });

  const first = () => Math.max(0, stills.findIndex(s => !s.checked));
  // the thumbnail grid: click opens the detailed view; × drops a still; select several and X; Z undoes the last drop
  const grid = document.getElementById("rb-list"), tiles = () => Array.from(grid.querySelectorAll(".tile"));
  let lastSel = -1;
  const dropped = [];
  const selected = () => tiles().filter(t => t.classList.contains("selected"));
  function showSel() {
    const n = selected().length;
    $("rb-sel").textContent = n + " selected";
    $("rb-drop-sel").disabled = !n;
    $("rb-undo-drop").disabled = !dropped.length;
  }
  async function setDrop(tile, on) {
    const s = stills[Number(tile.dataset.i)];
    const r = await fetch(url("still", s), {method: "POST", headers: {"Content-Type": "application/json"},
                                            body: JSON.stringify(on ? {drop: true} : {uncheck: true})});
    if (!r.ok) return false;
    tile.classList.toggle("dropped", on);
    tile.classList.remove("selected", "done");
    tile.querySelector(".sel input").checked = false;
    tile.querySelector(".st").textContent = on ? "dropped" : "to check";
    s.checked = on;
    return true;
  }
  async function dropTiles(list) {
    const done = [];
    for (const t of list) if (await setDrop(t, true)) done.push(t);
    if (done.length) dropped.push(done);
    showSel();
  }
  grid.addEventListener("click", e => {
    const t = e.target instanceof Element && e.target.closest(".tile");
    if (!t) return;
    const i = Number(t.dataset.i);
    if (e.target.closest(".x")) { e.preventDefault(); dropTiles([t]); return; }
    if (e.target.closest(".sel")) {
      const on = t.querySelector(".sel input").checked;
      if (e.shiftKey && lastSel >= 0) tiles().slice(Math.min(lastSel, i), Math.max(lastSel, i) + 1)
        .forEach(x => { x.classList.toggle("selected", on); x.querySelector(".sel input").checked = on; });
      else t.classList.toggle("selected", on);
      lastSel = i; showSel(); return;
    }
    if (t.classList.contains("dropped")) return;
    e.preventDefault(); window.openViewer(list, i);
  });
  $("rb-drop-sel").addEventListener("click", () => dropTiles(selected()));
  $("rb-undo-drop").addEventListener("click", async () => {
    const last = dropped.pop();
    if (last) for (const t of last) await setDrop(t, false);
    showSel();
  });
  document.addEventListener("keydown", e => {
    if (!viewer.hidden || e.metaKey || e.ctrlKey || (e.target instanceof Element && e.target.closest("input:not([type=checkbox]), select, textarea"))) return;
    if ((e.key === "x" || e.key === "X") && selected().length) { e.preventDefault(); dropTiles(selected()); }
    else if ((e.key === "z" || e.key === "Z") && dropped.length) { e.preventDefault(); $("rb-undo-drop").click(); }
  });
  const nx = $("rb-next");
  if (nx) nx.addEventListener("click", () => window.openViewer(list, first()));
})();

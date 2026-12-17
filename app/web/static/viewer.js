// Frame viewer (Nick 2026-11-25): click a frame to see it full screen on this page. Arrows or
// the < > buttons move through every kept frame; Esc or Close leaves. On the image: click zooms
// to actual pixels at that point (click again to fit), scroll or pinch zooms, drag pans,
// + / - / 0 zoom in, out and back to fit.
// Shared by the Extract and Review pages (bite 4); the page gives #frame-list and #viewer.
// Each frame is {file, video, t, label?}; label (review status) is added to the caption.
// The Labeling page (S3 bite 5) gives {file, src, caption} instead: src is the overlay URL.
// Label review (S5) sets window.viewerPick(x, y, i) to take a click on the picture (x, y in
// picture pixels); returning true skips the click-to-zoom.
(function () {
  "use strict";
  const listEl = document.getElementById("frame-list");
  const viewer = document.getElementById("viewer");
  if (!listEl || !viewer) return;
  const {base, frames: kept} = JSON.parse(listEl.textContent);
  let frames = kept;  // the list the arrows move through: the kept frames, or the examples
  const img = viewer.querySelector("img");
  const caption = viewer.querySelector(".v-caption");
  let at = -1, s = 1, fitS = 1, ox = 0, oy = 0, drag = null, keepZoom = false;

  function fmt(t) {
    const m = Math.floor(t / 60), sec = t - m * 60;
    return m + ":" + (sec < 10 ? "0" : "") + sec.toFixed(1);
  }
  // the width the picture may use: a page's side panel takes data-inset px (label review), on the
  // left when data-side="left"; insetL shifts the picture and the pointer maths past it
  const areaW = () => viewer.clientWidth - (Number(viewer.dataset.inset) || 0);
  const insetL = () => (viewer.dataset.side === "left" ? Number(viewer.dataset.inset) || 0 : 0);
  // s = screen pixels per image pixel; (ox, oy) = where the image's top-left corner sits
  function place() {
    const W = areaW(), H = viewer.clientHeight;
    const w = img.naturalWidth * s, h = img.naturalHeight * s;
    ox = w <= W ? (W - w) / 2 : Math.min(0, Math.max(W - w, ox));
    oy = h <= H ? (H - h) / 2 : Math.min(0, Math.max(H - h, oy));
    img.style.width = w + "px";
    img.style.transform = "translate(" + (ox + insetL()) + "px," + oy + "px)";
    img.classList.toggle("zoomed", s > fitS * 1.01);
  }
  function fit() {
    if (!img.naturalWidth) return;
    fitS = Math.min(areaW() / img.naturalWidth, viewer.clientHeight / img.naturalHeight);
    s = fitS;
    place();
  }
  // the window or the side panel changed size: keep the zoom and the middle of the view (Nick, 2026-12-08: "when I
  // hit the space bar to remove the masks the zoom jumps"; a re-fit to the whole frame is only for a new frame)
  function refit() {
    if (!img.naturalWidth) return;
    if (s <= fitS * 1.01) { fit(); return; }
    const W = areaW(), H = viewer.clientHeight, z = s / fitS;
    const cx = (W / 2 - ox) / s, cy = (H / 2 - oy) / s;
    fitS = Math.min(W / img.naturalWidth, H / img.naturalHeight);
    s = fitS * z;
    ox = W / 2 - cx * s;
    oy = H / 2 - cy * s;
    place();
  }
  function zoomAt(px, py, next) {
    next = Math.max(fitS, Math.min(Math.max(4, fitS * 8), next));
    ox = px - (px - ox) * next / s;
    oy = py - (py - oy) * next / s;
    s = next;
    place();
  }
  // keep: redraw the same frame (new overlay) without leaving the zoom and pan
  // a page may hold the viewer on its frame (label review: boxes queued for SAM, Nick 2026-12-09)
  const held = () => !viewer.hidden && window.viewerHold && window.viewerHold();
  function show(i, keep) {
    if ((i + frames.length) % frames.length !== at && held()) return;
    keepZoom = !!keep && !viewer.hidden;
    at = (i + frames.length) % frames.length;  // wraps around at both ends
    const f = frames[at], src = f.src || base + encodeURIComponent(f.file);
    if (keepZoom) {   // the same frame, a new overlay: swap only once it is ready, so the view never flickers
      const pre = new Image();
      const want = src;
      const still = () => frames[at] === f && (f.src || base + encodeURIComponent(f.file)) === want;   // QE nit
      pre.onload = () => { if (keepZoom && still()) img.src = want; };
      pre.onerror = () => { if (still()) img.src = want; };
      pre.src = want;
    } else img.src = src;
    caption.textContent = (at + 1) + " of " + frames.length + " · " + (f.caption ||
      f.video + (f.t == null ? " (still image)" : " at " + fmt(f.t)) +
      (f.label ? " · " + f.label : ""));
    document.dispatchEvent(new CustomEvent("viewer:show", {detail: {i: at}}));
    if (viewer.hidden) {
      viewer.hidden = false;
      document.body.classList.add("viewing");
      if (viewer.requestFullscreen) viewer.requestFullscreen().catch(() => {});
    }
  }
  function close() {
    if (held()) return;
    viewer.hidden = true;
    document.body.classList.remove("viewing");
    at = -1;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  }

  img.addEventListener("load", () => (keepZoom ? place() : fit()));
  window.addEventListener("resize", refit);
  // Esc in full screen is taken by the browser to leave full screen: close the viewer with it
  document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement && !viewer.hidden) close(); else refit();
  });

  // open the viewer on a list of {file, video, t}; the filter examples use this too
  window.openViewer = (list, i) => { frames = list; show(i); };
  window.viewerIndex = () => (viewer.hidden ? -1 : at);   // the frame shown, -1 when closed
  window.viewerShow = (i, keep) => show(i, keep);         // redraw / move (review keys)
  // zoom to `factor` × the fitted size around the middle (label review's zoom slider, S5)
  window.viewerZoom = factor => { if (!viewer.hidden) zoomAt(areaW() / 2, viewer.clientHeight / 2, fitS * factor); };
  window.viewerFit = () => { if (!viewer.hidden) refit(); };   // after the side panel changes width: keeps the zoom
  window.viewerZoomFactor = () => s / fitS;
  // show the picture rectangle (x0, y0, x1, y1, picture pixels) as large as fits (label review's Tab, S5)
  window.viewerFocus = (x0, y0, x1, y1) => {
    if (viewer.hidden || !img.naturalWidth) return;
    const W = areaW(), H = viewer.clientHeight;
    s = Math.max(fitS, Math.min(W / (x1 - x0), H / (y1 - y0), Math.max(4, fitS * 8)));
    ox = W / 2 - (x0 + x1) / 2 * s;
    oy = H / 2 - (y0 + y1) / 2 * s;
    place();
  };
  const grid = document.getElementById("frame-grid");
  if (grid) grid.addEventListener("click", e => {
    const a = e.target instanceof Element && e.target.closest("a[data-i]");
    if (!a || e.metaKey || e.ctrlKey) return;  // Cmd-click still opens a tab
    e.preventDefault();
    window.openViewer(kept, Number(a.dataset.i));
  });
  viewer.addEventListener("click", e => {
    const v = e.target instanceof Element && e.target.closest("[data-v]");
    if (v) v.dataset.v === "close" ? close() : show(at + (v.dataset.v === "next" ? 1 : -1));
  });

  img.addEventListener("pointerdown", e => {
    e.preventDefault();
    img.setPointerCapture(e.pointerId);
    drag = {x: e.clientX, y: e.clientY, ox, oy, moved: false};
  });
  // box mode (label review's "add a missed object", S5): a drag draws a box instead of panning,
  // and window.viewerBox(x0, y0, x1, y1) gets it in picture pixels
  const band = document.createElement("div");
  band.className = "v-band";
  band.hidden = true;
  viewer.append(band);
  img.addEventListener("pointermove", e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    if (!drag.moved) return;
    if (window.viewerBoxMode) {
      const r = viewer.getBoundingClientRect();
      Object.assign(band.style, {left: Math.min(e.clientX, drag.x) - r.left + "px",
        top: Math.min(e.clientY, drag.y) - r.top + "px", width: Math.abs(dx) + "px", height: Math.abs(dy) + "px"});
      band.hidden = false;
    } else { ox = drag.ox + dx; oy = drag.oy + dy; place(); }
  });
  img.addEventListener("pointerup", e => {
    const r = viewer.getBoundingClientRect();
    if (drag && drag.moved && window.viewerBoxMode && window.viewerBox) {
      band.hidden = true;
      const a = [(drag.x - r.left - insetL() - ox) / s, (drag.y - r.top - oy) / s,
                 (e.clientX - r.left - insetL() - ox) / s, (e.clientY - r.top - oy) / s];
      window.viewerBox(Math.min(a[0], a[2]), Math.min(a[1], a[3]), Math.max(a[0], a[2]), Math.max(a[1], a[3]), at);
    }
    if (drag && !drag.moved) {  // a click, not a drag: actual pixels here, or back to fit
      const px = e.clientX - r.left - insetL(), py = e.clientY - r.top;
      // a page may take the click (label review selects a mask; S5): image pixel coordinates
      if (window.viewerPick && window.viewerPick((px - ox) / s, (py - oy) / s, at)) { drag = null; return; }
      s > fitS * 1.01 ? fit() : zoomAt(px, py, Math.max(1, fitS * 2));
    }
    drag = null;
  });
  viewer.addEventListener("wheel", e => {  // scroll wheel, or pinch on a trackpad
    if (e.target instanceof Element && e.target.closest(".v-review")) return;   // the side panel scrolls
    e.preventDefault();
    const r = viewer.getBoundingClientRect();
    zoomAt(e.clientX - r.left - insetL(), e.clientY - r.top, s * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002)));
  }, {passive: false});

  document.addEventListener("keydown", e => {
    if (viewer.hidden || e.metaKey || e.ctrlKey) return;
    if (e.target instanceof Element && e.target.closest("input, select, textarea")) return;  // typing
    const W = areaW() / 2, H = viewer.clientHeight / 2;
    if (e.key === "Escape") close();
    else if (e.key === "ArrowRight") show(at + 1);
    else if (e.key === "ArrowLeft") show(at - 1);
    else if (e.key === "+" || e.key === "=") zoomAt(W, H, s * 1.5);
    else if (e.key === "-") zoomAt(W, H, s / 1.5);
    else if (e.key === "0") fit();
    else return;
    e.preventDefault();
  });
})();

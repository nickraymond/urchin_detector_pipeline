(function () {
  var D = MISSING, got = D.got, $ = function (id) { return document.getElementById(id); };
  var svg = $("draw"), cx = D.w / 2, cy = D.h / 2, w = D.w, fingers = new Map(), from = null, now = null, pinch = null, sel = null, away = false, busy = 0;
  var NS = "http://www.w3.org/2000/svg";
  function scale() { return svg.getScreenCTM().a; }      // screen pixels of one still pixel
  function at(x, y) { var q = new DOMPoint(x, y).matrixTransform(svg.getScreenCTM().inverse()); return [q.x, q.y]; }
  function look() {
    w = Math.min(D.w, Math.max(D.w / 20, w));
    cx = Math.min(D.w, Math.max(0, cx)); cy = Math.min(D.h, Math.max(0, cy));
    if (w === D.w) { cx = D.w / 2; cy = D.h / 2; }
    var h = w * D.h / D.w;
    svg.setAttribute("viewBox", [cx - w / 2, cy - h / 2, w, h].join(" "));
    $("hatch").setAttribute("patternTransform", "rotate(45) scale(" + 1 / scale() + ")");
  }
  function el(to, tag, a) {
    var e = document.createElementNS(NS, tag);
    a["vector-effect"] = "non-scaling-stroke";
    Object.keys(a).forEach(function (k) { e.setAttribute(k, a[k]); });
    to.appendChild(e);
  }
  function path(ps) { return ps.map(function (p) { return "M" + p.join(" ") + "Z"; }).join(""); }
  function rect(b) { return {x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1]}; }
  function own() { return got.boxes.concat(got.out.map(function (o) { return {id: o.id, box: o.box, out: true, state: "out"}; })); }
  function last() { return own().filter(function (b) { return b.id === sel; })[0]; }
  function draw() {
    var a = $("labels"), m = $("mine");
    a.textContent = m.textContent = "";
    if ($("show").checked) got.labels.forEach(function (l) { el(a, "path", {d: path(l.p), fill: "none", stroke: l.c, "stroke-width": 1.5}); });
    own().forEach(function (b) {
      var on = b.id === sel, r = rect(b.box);
      if (b.out) { r.fill = "url(#hatch)"; r.stroke = on ? "#c026d3" : "#fff"; r["stroke-width"] = on ? 4 : 2; el(m, "rect", r); return; }
      if (b.state === "done") { el(m, "path", {d: path(b.p), fill: b.c, "fill-opacity": .3, stroke: on ? "#c026d3" : "#fff", "stroke-width": on ? 4 : 2.5}); return; }
      r.fill = on ? "#c026d3" : "none"; r["fill-opacity"] = .2; r.stroke = b.state === "none" ? "#ffd60a" : "#c026d3";
      r["stroke-width"] = on ? 4 : 3; if (b.state !== "drawn") r["stroke-dasharray"] = "7 5";
      el(m, "rect", r);
    });
    var u = $("undo"), any = own().length, s = last();
    u.textContent = s ? "Remove" : "Undo";
    u.disabled = !!busy || !(s ? s.state !== "wait" : newest());
    var n = got.boxes.filter(function (b) { return b.state === "none"; }).length;
    if (n) tell("SAM found no outline in the yellow box" + (n > 1 ? "es" : "") + ".");
  }
  function newest() {      // the box drawn last here that can be taken back
    var mine = order.filter(function (id) { return own().some(function (b) { return b.id === id && b.state !== "wait"; }); });
    return mine[mine.length - 1] || null;
  }
  var order = own().map(function (b) { return b.id; });
  function tell(t) { $("err").textContent = t || ""; $("err").hidden = !t; }
  function take(r) {
    got = r;
    var ids = own().map(function (b) { return b.id; });
    order = order.filter(function (i) { return ids.indexOf(i) >= 0; }).concat(ids.filter(function (i) { return order.indexOf(i) < 0; }));
    if (ids.indexOf(sel) < 0) sel = null;
  }
  var line = Promise.resolve();      // one request after another, so quick boxes all arrive, in order
  function act(body) {
    body.file = D.file; busy++;
    line = line.then(function () {
      return fetch(D.at + "/act", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)})
        .then(function (r) { return r.json(); }).catch(function () { return {error: "No answer from the app. Try again."}; })
        .then(function (r) { busy--; if (r.error) { draw(); tell(r.error); return false; } tell(""); take(r); draw(); return true; });
    });
    return line;
  }
  function leave(to) {      // the still's boxes go to SAM on the way
    var go = function (ok) { if (ok !== false) location.href = to; };
    $("next").disabled = true;
    line.then(function () {
      if (!got.boxes.some(function (b) { return b.state === "drawn"; })) return go();
      act({what: "send"}).then(function (ok) { $("next").disabled = false; go(ok); });
    });
  }
  function still(f) { var c = $("cls"); return D.at + "?f=" + encodeURIComponent(f) + "&c=" + (c.dataset.c || c.value); }
  function two() {
    var f = Array.from(fingers.values());
    return {x: (f[0].x + f[1].x) / 2, y: (f[0].y + f[1].y) / 2, d: Math.max(1, Math.hypot(f[0].x - f[1].x, f[0].y - f[1].y))};
  }
  function band() {
    var b = from && now ? [Math.min(from[0], now[0]), Math.min(from[1], now[1]), Math.max(from[0], now[0]), Math.max(from[1], now[1])] : [0, 0, 0, 0], r = rect(b);
    Object.keys(r).forEach(function (k) { $("new").setAttribute(k, r[k]); });
    $("new").setAttribute("stroke", away ? "#fff" : "#c026d3");
    $("new").setAttribute("fill", away ? "url(#hatch)" : "none");
    return b;
  }
  svg.addEventListener("pointerdown", function (e) {
    e.preventDefault(); svg.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (fingers.size === 2) { var t = two(); from = now = null; band(); pinch = {at: at(t.x, t.y), d: t.d, w: w}; }
    else if (fingers.size === 1 && !pinch) from = at(e.clientX, e.clientY);
  });
  svg.addEventListener("pointermove", function (e) {
    if (!fingers.has(e.pointerId)) return;
    fingers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (pinch && fingers.size === 2) {
      var t = two(); w = pinch.w * pinch.d / t.d; look();
      var p = at(t.x, t.y); cx += pinch.at[0] - p[0]; cy += pinch.at[1] - p[1]; look();
    } else if (from) { now = at(e.clientX, e.clientY); band(); }
  });
  function up(e) {
    if (!fingers.delete(e.pointerId)) return;
    if (from && e.type === "pointerup") {
      var end = at(e.clientX, e.clientY), far = Math.hypot(end[0] - from[0], end[1] - from[1]) * scale();
      if (far < 12) tap(end);
      else { now = end; var b = band().map(Math.round), c = $("cls"); sel = null; act({what: "add", box: b, class_id: away ? null : +(c.dataset.c || c.value)}); }
    }
    from = now = null; band();
    if (!fingers.size) pinch = null;      // a finger left over from a pinch draws nothing
  }
  svg.addEventListener("pointerup", up); svg.addEventListener("pointercancel", up);
  function tap(p) {      // his own boxes only: the smallest one there
    var hit = own().filter(function (b) { return p[0] >= b.box[0] && p[0] <= b.box[2] && p[1] >= b.box[1] && p[1] <= b.box[3]; })
      .sort(function (a, b) { return (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]); })[0];
    sel = hit && hit.id !== sel ? hit.id : null; draw();
  }
  function mode(out) { away = out; $("away").classList.toggle("on", out); $("cls").classList.toggle("on", !out); }
  $("away").addEventListener("click", function () { mode(!away); });
  $("cls").addEventListener("click", function () { mode(false); });
  $("show").addEventListener("change", draw);
  $("in").addEventListener("click", function () { w /= 1.5; look(); });
  $("out").addEventListener("click", function () { w *= 1.5; look(); });
  $("undo").addEventListener("click", function () { var id = sel || newest(); if (id) act({what: "remove", id: id}); });
  $("next").addEventListener("click", function () { leave(D.after ? still(D.after) : D.at + "/new"); });
  $("prev").addEventListener("click", function () { leave(still(D.before)); });
  document.querySelector(".leave").addEventListener("click", function (e) { e.preventDefault(); leave(D.home); });
  window.addEventListener("resize", look);
  window.addEventListener("pageshow", function (e) { if (e.persisted) location.reload(); });
  setInterval(function () {      // SAM's outlines come in while he looks
    if (busy || fingers.size || !got.boxes.some(function (b) { return b.state === "wait"; })) return;
    fetch(D.at + "/still?f=" + encodeURIComponent(D.file), {cache: "no-store"}).then(function (r) { return r.json(); })
      .then(function (r) { if (!busy && !r.error) { take(r); draw(); } }).catch(function () {});
  }, 3000);
  look(); draw();
})();

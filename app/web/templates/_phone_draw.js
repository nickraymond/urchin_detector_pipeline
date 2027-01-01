(function () {
  var svg = document.getElementById("draw"), r = document.getElementById("r"), hs = document.getElementById("h").children;
  var out = document.getElementById("box"), nums = function (k) { return svg.dataset[k].split(",").map(Number); };
  var sq = nums("square"), side = sq[2] - sq[0], v = nums("view"), b = nums("box");      // all in picture pixels
  var cx = (v[0] + v[2]) / 2, cy = (v[1] + v[3]) / 2, w = v[2] - v[0];      // what is shown: a centre and a width
  var fingers = new Map(), fixed = null, before = null, pinch = null;
  var keep = svg.dataset.keep && "urchin-box:" + location.pathname;      // D253: a box drawn is kept when the page is left
  try { var had = keep && JSON.parse(localStorage.getItem(keep)); if (had && had.of === svg.dataset.keep) b = had.box; } catch (e) {}
  function look() {
    w = Math.min(side, Math.max(+svg.dataset.min || 40, w));
    cx = Math.min(sq[2], Math.max(sq[0], cx)); cy = Math.min(sq[3], Math.max(sq[1], cy));
    svg.setAttribute("viewBox", [cx - w / 2, cy - w / 2, w, w].join(" "));
    show();
  }
  function show() {
    var x0 = Math.min(b[0], b[2]), x1 = Math.max(b[0], b[2]), y0 = Math.min(b[1], b[3]), y1 = Math.max(b[1], b[3]);
    r.setAttribute("x", x0); r.setAttribute("y", y0);
    r.setAttribute("width", x1 - x0); r.setAttribute("height", y1 - y0);
    var s = 12 / svg.getScreenCTM().a;      // corners stay 12 px on the screen
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].forEach(function (p, i) {
      hs[i].setAttribute("x", p[0] - s / 2); hs[i].setAttribute("y", p[1] - s / 2);
      hs[i].setAttribute("width", s); hs[i].setAttribute("height", s);
    });
    out.value = [x0, y0, x1, y1].map(Math.round).join(",");
    var sh = document.getElementById("shade");      // D203: what the crop leaves out, greyed a little
    if (sh) sh.setAttribute("d", "M0 0H" + sh.dataset.w + "V" + sh.dataset.h + "H0Z M" + x0 + " " + y0 + "V" + y1 + "H" + x1 + "V" + y0 + "Z");
  }
  function at(p) {
    var q = new DOMPoint(p.x, p.y).matrixTransform(svg.getScreenCTM().inverse());
    return [q.x, q.y];
  }
  function two() {
    var f = Array.from(fingers.values());
    return {mid: {x: (f[0].x + f[1].x) / 2, y: (f[0].y + f[1].y) / 2},
            d: Math.max(1, Math.hypot(f[0].x - f[1].x, f[0].y - f[1].y))};
  }
  svg.addEventListener("pointerdown", function (e) {
    e.preventDefault();
    svg.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (fingers.size === 2) {      // the first finger was the start of a pinch, not of a box
      if (before) b = before;
      fixed = before = null;
      var t = two();
      pinch = {at: at(t.mid), d: t.d, w: w};
      show();
    } else if (fingers.size === 1) {
      var p = at({x: e.clientX, y: e.clientY}), near = 32 / svg.getScreenCTM().a;
      before = b.slice(); fixed = p;
      [[0, 1, 2, 3], [2, 1, 0, 3], [2, 3, 0, 1], [0, 3, 2, 1]].forEach(function (c) {
        var d = Math.hypot(before[c[0]] - p[0], before[c[1]] - p[1]);
        if (d < near) { near = d; fixed = [before[c[2]], before[c[3]]]; }
      });
    }
  });
  svg.addEventListener("pointermove", function (e) {
    if (!fingers.has(e.pointerId)) return;
    fingers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (pinch && fingers.size === 2) {
      var t = two();
      w = pinch.w * pinch.d / t.d;
      look();
      var now = at(t.mid);      // the spot between the fingers stays between them
      cx += pinch.at[0] - now[0]; cy += pinch.at[1] - now[1];
      look();
    } else if (fixed) {
      var p = at({x: e.clientX, y: e.clientY});
      b = [fixed[0], fixed[1], p[0], p[1]];
      show();
    }
  });
  function up(e) {
    fingers.delete(e.pointerId);
    if (before && Math.hypot(b[2] - b[0], b[3] - b[1]) * svg.getScreenCTM().a < 12) { b = before; show(); }      // a tap
    else if (before && keep) try { localStorage.setItem(keep, JSON.stringify({of: svg.dataset.keep, box: b})); } catch (x) {}
    fixed = before = null;
    if (fingers.size < 2) pinch = null;
  }
  svg.addEventListener("pointerup", up);
  svg.addEventListener("pointercancel", up);
  document.getElementById("in").addEventListener("click", function () { w /= 1.5; look(); });
  document.getElementById("out").addEventListener("click", function () { w *= 1.5; look(); });
  window.addEventListener("resize", show);
  if (keep) document.addEventListener("submit", function () { try { localStorage.removeItem(keep); } catch (e) {} });
  look();
})();

/* The map of Results (D264). A dot per label or find, in the class's color: agreed = pale dot, other class = ring in the
   model's color, missed = hollow, extra = diamond in the model's color; the grey shade is where the shown ones are dense.
   The pills and the tables' numbers filter; a tap opens the box. Pan and zoom as on the class map (_class_map.js). */
(function () {
  var root = document.getElementById("rs"), c = root.querySelector("canvas"), x = c.getContext("2d"), names = root.querySelector(".rs-l"), box = root.querySelector(".rs-b");
  var src = root.dataset.src, model = encodeURIComponent(root.dataset.model), KINDS = ["agreed", "other", "missed", "extra"];
  var D = null, by = {}, show = {f: "differ"}, z = 1, ox = 0, oy = 0, pick = null, raf = 0, asked = 0, places = [];
  function base() { return {s: Math.min(c.clientWidth, c.clientHeight - 30) * 0.92 / 10000, w: c.clientWidth, h: c.clientHeight}; }
  function X(v, b) { return (v - 5000) * b.s * z + b.w / 2 + ox; }
  function Y(v, b) { return (v - 5000) * b.s * z + b.h / 2 + 10 + oy; }
  function own(p) { return p[2] < 0 ? p[3] : p[2]; }
  function seen(p) {
    if (show.y !== undefined) return p[2] === show.y && p[3] === show.m;
    if (show.c !== undefined) return own(p) === show.c && KINDS[p[4]] === show.k;
    return show.f === "differ" ? p[4] > 0 : KINDS[p[4]] === show.f;
  }
  function colour(id) { return by[id] ? by[id].colour : "#6b6b70"; }
  function mark(p, u, v, r) {
    x.fillStyle = colour(own(p)); x.beginPath();
    if (p[4] === 3) { var d = r + 1.8; x.moveTo(u, v - d); x.lineTo(u + d, v); x.lineTo(u, v + d); x.lineTo(u - d, v); x.closePath(); x.fill(); return; }
    x.arc(u, v, p[4] === 1 ? r + 1.2 : r, 0, 7);
    if (p[4] === 2) { x.fillStyle = "#fff"; x.strokeStyle = colour(p[2]); x.lineWidth = Math.max(1.4, r * 0.45); x.fill(); x.stroke(); return; }
    x.fill();
    if (p[4] === 1) { x.strokeStyle = colour(p[3]); x.lineWidth = Math.max(1.6, r * 0.6); x.stroke(); }
  }
  var G = 44, heat = document.createElement("canvas"); heat.width = heat.height = G;
  function warm() {                                    // once per filter, in the map's own places
    var g = new Float32Array(G * G), most = 0, h = heat.getContext("2d"), im = h.createImageData(G, G);
    D.p.forEach(function (p) {
      if (!seen(p)) return;
      var a = p[0] / 10000 * (G - 8) + 4, b = p[1] / 10000 * (G - 8) + 4;
      for (var i = Math.max(0, Math.floor(a - 4)); i < Math.min(G, a + 4); i++) for (var j = Math.max(0, Math.floor(b - 4)); j < Math.min(G, b + 4); j++)
        g[j * G + i] += Math.exp(-(Math.pow(i + 0.5 - a, 2) + Math.pow(j + 0.5 - b, 2)) / 3.2);
    });
    g.forEach(function (v) { most = Math.max(most, v); });
    g.forEach(function (v, i) { im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = 20; im.data[i * 4 + 3] = most ? 105 * v / most : 0; });
    h.putImageData(im, 0, 0);
  }
  function draw() {
    raf = 0;
    if (!D) return;
    var b = base(), r = window.devicePixelRatio || 1, W = Math.round(b.w * r), H = Math.round(b.h * r), q, side = 10000 * G / (G - 8);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, b.w, b.h);
    x.imageSmoothingQuality = "high";
    x.drawImage(heat, X(-4 * 10000 / (G - 8), b), Y(-4 * 10000 / (G - 8), b), side * b.s * z, side * b.s * z);
    q = (D.p.length < 1500 ? 3.4 : D.p.length < 6000 ? 2.8 : 2.2) * Math.min(2.2, Math.sqrt(z));
    [false, true].forEach(function (on) {
      D.p.forEach(function (p) {
        if (seen(p) !== on || (!on && p[4])) return;       // what agrees stays as a pale ground
        var u = X(p[0], b), v = Y(p[1], b);
        if (u < -9 || v < -9 || u > b.w + 9 || v > b.h + 9) return;
        x.globalAlpha = on ? 0.95 : 0.16;
        mark(p, u, v, on ? q : q * 0.8);
      });
    });
    x.globalAlpha = 1;
    if (pick) {
      var u = X(pick[0], b), v = Y(pick[1], b);
      [["#fff", 6], ["#141414", 3]].forEach(function (s) { x.beginPath(); x.arc(u, v, q + 8, 0, 7); x.strokeStyle = s[0]; x.lineWidth = s[1]; x.stroke(); });
      mark(pick, u, v, q + 1.5);
    }
    label(b);
    root.querySelector("[data-z='0.5']").disabled = z <= 1;
    c.classList.toggle("in", z > 1);
  }
  function go() { raf = raf || requestAnimationFrame(draw); }
  function label(b) {                                  // as on the class map: pushed up or down until it covers no other name
    var used = [];
    places.forEach(function (t) {
      var u = X(t.x, b), v = Y(t.y, b) - 4, w = t.el.offsetWidth / 2 + 2, h = t.el.offsetHeight, at = v;
      t.el.hidden = u < 0 || u > b.w || v < 0 || v > b.h + h;
      if (t.el.hidden) return;
      u = Math.max(w, Math.min(b.w - w, u));
      [0, -1, 1, -2, 2, -3, 3].some(function (k) {
        at = Math.max(h, Math.min(b.h, v + k * h * 0.7));
        return !used.some(function (o) { return Math.abs(o.u - u) < o.w + w && Math.abs(o.v - at) < h * 0.7; });
      });
      used.push({u: u, v: at, w: w});
      t.el.style.left = u + "px"; t.el.style.top = at + "px";
    });
  }
  function mid(a) { return a.slice().sort(function (m, n) { return m - n; })[Math.floor(a.length / 2)]; }
  function load(d) {
    D = d; by = {}; names.textContent = ""; places = [];
    D.classes.forEach(function (k) {
      by[k.id] = k;
      var ps = D.p.filter(function (p) { return p[2] === k.id; });
      if (!ps.length) return;
      var mx = mid(ps.map(function (p) { return p[0]; })), my = mid(ps.map(function (p) { return p[1]; })), el = document.createElement("button");
      var far = mid(ps.map(function (p) { return Math.hypot(p[0] - mx, p[1] - my); })) * 2;
      var top = ps.filter(function (p) { return Math.hypot(p[0] - mx, p[1] - my) <= far; }).map(function (p) { return p[1]; });
      el.type = "button"; el.tabIndex = -1; el.textContent = k.name; names.appendChild(el);
      places.push({el: el, x: mx, y: Math.min.apply(null, top.concat([my]))});
    });
    if (pick) pick = D.p.find(function (p) { return p[5] === pick[5]; }) || null;
    warm(); go();
  }
  var LOST = "No connection to your Mac. Try again.";
  function say(words) { box.innerHTML = ""; var p = document.createElement("p"); p.className = "rs-e"; p.textContent = words; box.appendChild(p); box.hidden = false; }
  function fetched() {
    return fetch(src + "/data?model=" + model, {cache: "no-store"}).then(function (r) { if (!r.ok) throw 0; return r.json(); }).then(load);
  }
  function marks() {                                   // which filter is on
    root.querySelectorAll("button[data-f], button[data-k], button[data-y]").forEach(function (b) {
      var d = b.dataset, on = d.f ? show.f === d.f : d.k ? show.c === +d.c && show.k === d.k : show.y === +d.y && show.m === +d.m;
      b.classList.toggle("on", on); b.setAttribute("aria-pressed", on);
    });
  }
  root.addEventListener("click", function (e) {
    var b = e.target.closest("button[data-f], button[data-k], button[data-y]"), d = b && b.dataset;
    if (!d || !D) return;
    var was = b.classList.contains("on");
    show = was || d.f ? {f: d.f || "differ"} : d.k ? {c: +d.c, k: d.k} : {y: +d.y, m: +d.m};
    if (pick && !seen(pick)) { pick = null; box.hidden = true; }
    marks(); warm(); go();
  });
  function fill(t) {
    box.innerHTML = t; box.hidden = false;
    var e = box.querySelector(".rs-ed"), f = box.querySelector("form.rs-a");
    if (e) e.addEventListener("click", function () { f.hidden = false; e.remove(); f.scrollIntoView({block: "nearest"}); });
    f.addEventListener("submit", function (ev) { ev.preventDefault(); answer(f, ev.submitter); });
  }
  function open(p) {
    var n = ++asked;
    pick = p; go();
    if (!p) { box.hidden = true; return; }
    fetch(src + "/box?model=" + model + "&i=" + p[5]).then(function (r) { if (!r.ok) throw 0; return r.text(); })
      .then(function (t) { if (n === asked) { fill(t); box.scrollIntoView({block: "nearest"}); } }).catch(function () { if (n === asked) say(LOST); });
  }
  function answer(f, b) {
    if (!b || f.dataset.sent) return;
    f.dataset.sent = "1";
    var n = asked, body = new URLSearchParams({i: f.elements.i.value, model: root.dataset.model, what: b.value});
    fetch(src + "/box", {method: "POST", body: body}).then(function (r) { if (!r.ok) throw 0; return r.text(); }).then(function (t) {
      if (n === asked) fill(t);
      return Promise.all([fetched(), numbers()]);
    }).catch(function () {
      delete f.dataset.sent;
      if (n === asked && !box.querySelector(".rs-e")) { var e = document.createElement("p"); e.className = "rs-e"; e.textContent = LOST; box.appendChild(e); }
    });
  }
  function numbers() {                                 // the page's own numbers follow an answer
    return fetch(location.href, {cache: "no-store"}).then(function (r) { if (!r.ok) throw 0; return r.text(); }).then(function (t) {
      new DOMParser().parseFromString(t, "text/html").querySelectorAll("[data-part]").forEach(function (e) {
        var old = document.querySelector("[data-part='" + e.dataset.part + "']");
        if (old) old.innerHTML = e.innerHTML;
      });
      marks();
    });
  }
  function tap(u, v) {
    var b = base(), most = 22 * 22, hit = null;
    D.p.forEach(function (p) {
      if (!seen(p)) return;
      var d = Math.pow(X(p[0], b) - u, 2) + Math.pow(Y(p[1], b) - v, 2);
      if (d < most) { most = d; hit = p; }
    });
    open(hit);
  }
  function zoom(f, u, v) {
    var b = base(), n = Math.max(1, Math.min(40, z * f)), k = n / z;
    ox = (ox + b.w / 2 - u) * k + u - b.w / 2; oy = (oy + b.h / 2 + 10 - v) * k + v - b.h / 2 - 10; z = n;
    if (z === 1) ox = oy = 0;
    go();
  }
  var P = new Map(), moved = 0, many = false;
  function at(e) { var r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  c.addEventListener("pointerdown", function (e) { if (!P.size) { moved = 0; many = false; } c.setPointerCapture(e.pointerId); P.set(e.pointerId, at(e)); if (P.size > 1) many = true; });
  c.addEventListener("pointermove", function (e) {
    if (!P.has(e.pointerId)) return;
    var o = P.get(e.pointerId), n = at(e);
    if (P.size === 1) {
      moved += Math.hypot(n[0] - o[0], n[1] - o[1]);
      if (moved > 6 && z > 1) { ox += n[0] - o[0]; oy += n[1] - o[1]; go(); }
    } else {
      var q = Array.from(P).find(function (a) { return a[0] !== e.pointerId; })[1];
      var d0 = Math.hypot(o[0] - q[0], o[1] - q[1]), d1 = Math.hypot(n[0] - q[0], n[1] - q[1]);
      if (d0 > 5) { ox += (n[0] - o[0]) / 2; oy += (n[1] - o[1]) / 2; zoom(d1 / d0, (n[0] + q[0]) / 2, (n[1] + q[1]) / 2); }
    }
    P.set(e.pointerId, n);
  });
  c.addEventListener("pointerup", function (e) { var p = at(e); P.delete(e.pointerId); if (!P.size && !many && moved <= 6 && D) tap(p[0], p[1]); });
  c.addEventListener("pointercancel", function (e) { P.delete(e.pointerId); });
  c.addEventListener("wheel", function (e) { if (!e.ctrlKey && z <= 1) return; e.preventDefault(); var p = at(e); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002)), p[0], p[1]); }, {passive: false});
  root.querySelectorAll("[data-z]").forEach(function (b) { b.addEventListener("click", function () { zoom(+b.dataset.z, c.clientWidth / 2, c.clientHeight / 2); }); });
  window.addEventListener("resize", go);
  window.addEventListener("pageshow", function (e) { if (e.persisted) fetched().then(numbers).catch(function () {}); });      /* back from the review */
  fetched().catch(function () { say(LOST); });
})();

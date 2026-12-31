(function () {
  var root = document.getElementById("cm"), c = root.querySelector("canvas"), x = c.getContext("2d"), names = root.querySelector(".cm-ns");
  var box = root.querySelector(".cm-box"), legend = root.querySelector(".cm-lg"), src = root.dataset.src, approved = root.dataset.approved === "1";
  var D = null, only = null, z = 1, ox = 0, oy = 0, pick = null, raf = 0, asked = 0, places = [];
  function base() { return {s: Math.min(c.clientWidth, c.clientHeight - 30) * 0.92 / 10000, w: c.clientWidth, h: c.clientHeight}; }
  function X(v, b) { return (v - 5000) * b.s * z + b.w / 2 + ox; }
  function Y(v, b) { return (v - 5000) * b.s * z + b.h / 2 + 10 + oy; }
  function seen(p) { return only === null || p[2] === only; }
  function draw() {
    raf = 0;
    if (!D) return;
    var b = base(), r = window.devicePixelRatio || 1, W = Math.round(b.w * r), H = Math.round(b.h * r);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    x.setTransform(r, 0, 0, r, 0, 0);
    x.clearRect(0, 0, b.w, b.h);
    var q = (D.p.length < 1500 ? 3 : D.p.length < 6000 ? 2.4 : 1.8) * Math.min(2.2, Math.sqrt(z));
    [0, 1].forEach(function (done) {                       // the approved ones on top, a rare class above a common one
      D.order.forEach(function (k) {
        x.fillStyle = D.classes[k].colour;
        x.globalAlpha = done ? 0.9 : 0.3;
        D.by[k].forEach(function (p) {
          if (p[3] !== done || !seen(p)) return;
          var u = X(p[0], b), v = Y(p[1], b);
          if (u < -9 || v < -9 || u > b.w + 9 || v > b.h + 9) return;
          x.beginPath(); x.arc(u, v, q, 0, 7); x.fill();
        });
      });
    });
    x.globalAlpha = 1;
    if (pick && D.p.indexOf(pick) >= 0 && seen(pick)) {
      x.beginPath(); x.arc(X(pick[0], b), Y(pick[1], b), 8, 0, 7);
      x.fillStyle = D.classes[pick[2]].colour; x.fill();
      x.strokeStyle = "#141414"; x.lineWidth = 3; x.stroke();
    }
    label(b);
    root.querySelector("[data-z='0.5']").disabled = z <= 1;
    c.classList.toggle("in", z > 1);
  }
  function go() { raf = raf || requestAnimationFrame(draw); }
  // The class's name above the middle of its cloud, pushed up or down until it covers no other name
  function label(b) {
    var used = [];
    places.forEach(function (t) {
      var u = X(t.x, b), v = Y(t.y, b) - 4, w = t.el.offsetWidth / 2 + 2, h = t.el.offsetHeight, tries = [0, -1, 1, -2, 2, -3, 3], at = v;
      t.el.hidden = u < 0 || u > b.w || v < 0 || v > b.h + h;
      if (t.el.hidden) return;
      u = Math.max(w, Math.min(b.w - w, u));
      for (var i = 0; i < tries.length; i++) {
        at = Math.max(h, Math.min(b.h, v + tries[i] * h * 0.7));
        if (!used.some(function (o) { return Math.abs(o.u - u) < o.w + w && Math.abs(o.v - at) < h * 0.7; })) break;
      }
      used.push({u: u, v: at, w: w});
      t.el.style.left = u + "px"; t.el.style.top = at + "px";
    });
  }
  function mid(a) { return a.slice().sort(function (m, n) { return m - n; })[Math.floor(a.length / 2)]; }
  function sort() {                                         // after loading and after every edit
    D.by = D.classes.map(function () { return []; });
    D.p.forEach(function (p) { D.by[p[2]].push(p); });
    D.order = D.classes.map(function (_, k) { return k; }).sort(function (a, b) { return D.by[b].length - D.by[a].length; });
    names.textContent = ""; places = [];
    legend.querySelectorAll("button").forEach(function (b) { b.remove(); });
    D.classes.forEach(function (k, i) {
      var all = D.by[i], ps = all.filter(function (p) { return p[3]; });
      if (!all.length) { if (only === i) only = null; return; }
      if (ps.length < 5) ps = all;
      var mx = mid(ps.map(function (p) { return p[0]; })), my = mid(ps.map(function (p) { return p[1]; }));
      var far = mid(ps.map(function (p) { return Math.hypot(p[0] - mx, p[1] - my); })) * 2;
      var top = ps.filter(function (p) { return Math.hypot(p[0] - mx, p[1] - my) <= far; }).map(function (p) { return p[1]; });
      var el = document.createElement("button");
      el.type = "button"; el.className = "cm-n"; el.textContent = k.name;
      names.appendChild(el);
      places.push({el: el, x: mx, y: Math.min.apply(null, top.concat([my]))});
      var both = [el];
      if (approved) {
        var l = document.createElement("button"), sw = document.createElement("i"), n = document.createElement("span");
        l.type = "button"; sw.style.background = k.colour; n.textContent = all.length.toLocaleString("en-US");
        l.appendChild(sw); l.appendChild(document.createTextNode(k.name)); l.appendChild(n);
        legend.appendChild(l); both.push(l);
      }
      both.forEach(function (e) {
        e.classList.toggle("off", only !== null && only !== i);
        e.setAttribute("aria-pressed", only === i);
        e.addEventListener("click", function () { only = only === i ? null : i; sort(); });
      });
    });
    go();
  }
  function shut() { box.hidden = true; box.textContent = ""; }
  function say(words) { shut(); var p = document.createElement("p"); p.className = "cm-er"; p.textContent = words; box.appendChild(p); box.hidden = false; }
  var LOST = "No connection to your Mac. Try again.";
  function fill(html) {
    box.innerHTML = html; box.hidden = false;
    var e = box.querySelector(".cm-e"), f = box.querySelector("form.cm-a");
    if (e) e.addEventListener("click", function () { f.hidden = false; e.remove(); f.scrollIntoView({block: "nearest"}); });
    f.addEventListener("submit", function (ev) { ev.preventDefault(); answer(f, ev.submitter); });
  }
  function open(p) {
    var n = ++asked;
    pick = p; go();
    if (!p) return shut();
    fetch(src + "/mask?f=" + encodeURIComponent(D.files[p[4]]) + "&m=" + p[5]).then(function (r) { if (!r.ok) throw 0; return r.text(); })
      .then(function (t) { if (n === asked) { fill(t); box.scrollIntoView({block: "nearest"}); } }).catch(function () { if (n === asked) say(LOST); });
  }
  function answer(f, b) {
    if (!b || f.dataset.sent) return;
    f.dataset.sent = "1";
    var p = pick, n = asked, body = new URLSearchParams({f: f.elements.f.value, m: f.elements.m.value, what: b.value});
    fetch(src + "/mask", {method: "POST", body: body}).then(function (r) { if (!r.ok) throw 0; return r.text(); }).then(function (t) {
      var got = new DOMParser().parseFromString(t, "text/html").querySelector("[data-kind]"), at = D.p.indexOf(p), k = got.dataset.kind;
      var i = D.classes.findIndex(function (q) { return q.name === got.dataset["class"]; });
      if (i >= 0) p[2] = i;
      p[3] = k === "approved" ? 1 : 0;
      var on = k !== "removed" && (!approved || p[3]);
      if (on && at < 0) D.p.push(p);
      if (!on && at >= 0) D.p.splice(at, 1);
      if (n === asked) fill(t);
      sort(); numbers();
    }).catch(function () { delete f.dataset.sent; if (n === asked && !box.querySelector(".cm-er")) { var e = document.createElement("p"); e.className = "cm-er"; e.textContent = LOST; box.appendChild(e); } });
  }
  function numbers() {                                      // the page's own numbers follow
    if (!document.querySelector("[data-live]")) return;
    fetch(location.href).then(function (r) { if (!r.ok) throw 0; return r.text(); }).then(function (t) {
      new DOMParser().parseFromString(t, "text/html").querySelectorAll("[data-live]").forEach(function (e) {
        var old = document.querySelector("[data-live='" + e.dataset.live + "']");
        if (old) old.replaceWith(document.importNode(e, true));
      });
    }).catch(function () {});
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
  // Pinching a trackpad arrives as a wheel with ctrl; a plain wheel zooms only once zoomed in, else the page scrolls
  c.addEventListener("wheel", function (e) { if (!e.ctrlKey && z <= 1) return; e.preventDefault(); var p = at(e); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002)), p[0], p[1]); }, {passive: false});
  root.querySelectorAll("[data-z]").forEach(function (b) { b.addEventListener("click", function () { zoom(+b.dataset.z, c.clientWidth / 2, c.clientHeight / 2); }); });
  window.addEventListener("resize", go);
  fetch(src + "?approved=" + (approved ? 1 : 0)).then(function (r) { if (!r.ok) throw 0; return r.json(); }).then(function (d) {
    D = d; sort();
    if (d.off) root.querySelector(".cm-new").hidden = false;
  }).catch(function () { say(LOST); });
})();

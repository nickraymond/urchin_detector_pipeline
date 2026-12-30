/* Dataset's split (D216): which videos go to Train, Validate and Test for two handles (a, b, %) and the videos placed by
   hand. V = split.page_data: [{k key, n name, m masks, b 2 = Test or Off only, 1 = was Validate, 3 = was Train, w = why b is 2,
   s: [[masks, 1 = was Test | 2 = was Train], ...]}].
   pick = {key: 0 Train | 1 Validate | 2 Test | 3 Off}. Whole videos: those locked are Test; then Test, then Validate take
   the videos that were theirs, the largest that fit, then the one that lands closest; the rest trains. A video that was
   Train is never put in Test here: the next model may start from one that learned from it. */
function dsPins(v) { return v.s.reduce(function (n, s) { return n + (s[1] === 1 ? s[0] : 0); }, 0); }
function dsSplit(V, a, b, pick) {
  var g = {}, sum = [0, 0, 0], free = [], tot = 0;
  function put(v, k) { g[v.k] = k; if (k < 3) { var p = k === 2 ? 0 : dsPins(v); sum[k] += v.m - p; sum[2] += p; } }
  function take(v, k) { put(v, k); free.splice(free.indexOf(v), 1); }
  V.forEach(function (v) {
    var p = pick[v.k];
    if (v.b === 2 && p !== 3) p = 2;
    if (p !== 3) tot += v.m;
    if (p === undefined) free.push(v); else put(v, p);
  });
  var want = [a, b - a, 100 - b].map(function (x) { return x * tot / 100; });
  [2, 1].forEach(function (k) {
    var o = free.filter(function (v) { return k === 1 || v.b !== 3; }).sort(function (x, y) { return y.m - x.m; });
    function near(v) { return Math.abs(sum[k] + v.m - want[k]) < Math.abs(sum[k] - want[k]); }
    function mine(v) { return !(v.k in g) && (v.b === 0 || v.b === 3); }
    if (k === 1) o.filter(function (v) { return v.b === 1; }).forEach(function (v) {
      if (near(v) || (v.m < tot * 0.01 && sum[k] < want[k] * 1.2)) take(v, k); });
    o.forEach(function (v) { if (mine(v) && v.m && sum[k] + v.m <= want[k]) take(v, k); });
    o.slice().reverse().some(function (v) { if (mine(v) && near(v)) { take(v, k); return true; } });
    var left = o.filter(function (v) { return !(v.k in g); }).sort(function (x, y) { return (x.m || 1e9) - (y.m || 1e9); });
    if (!sum[k] && free.length > k && left.length) take(left[0], k);
  });
  free.slice().forEach(function (v) { put(v, 0); });
  if (!sum[0]) {                       /* Train is never left empty while a video is free to move */
    var back = V.filter(function (v) { return pick[v.k] === undefined && v.b !== 2 && g[v.k] !== 0; })
      .sort(function (x, y) { return y.m - x.m; })[0];
    if (back) { sum[g[back.k]] -= back.m; put(back, 0); }
  }
  return {g: g, sum: sum, tot: tot};
}
/* Under 3 videos: each one is cut by time (the same sum as split.cut); a still that was Test stays Test, one
   that was Train goes to Validate where the cut says Test. */
function dsCut(V, a, b) {
  var sum = [0, 0, 0];
  V.forEach(function (v) {
    var n = v.s.length, te = n >= 3 ? Math.min(Math.max(1, Math.floor((2 * n * (100 - b) + 100) / 200)), n - 2) : 0,
      va = n >= 2 ? Math.min(Math.max(1, Math.floor((2 * n * (b - a) + 100) / 200)), n - 1 - te) : 0;
    v.s.forEach(function (s, i) { sum[v.b === 2 || s[1] === 1 ? 2 : i < n - va - te ? 0 : i < n - te || s[1] === 2 ? 1 : 2] += s[0]; });
  });
  return {sum: sum, tot: sum[0] + sum[1] + sum[2]};
}
/* Add media's rule (D220), also Dataset's once Add media has chosen: videos of one dive (d) go together, and 4 = Cut: the
   video in stretches by time, Train first, a gap between. Rows also have: v 1 = a video, l its seconds (or how many
   stills the folder has), t [[which key, seconds or place], ...] per still, every = seconds between stills. */
var DS_GAP = 30;            /* seconds between two stretches (a guess, not measured); at most a tenth of the video */
function dsStretch(l, video, a, b, tested) {
  var w = [a, b - a, tested ? 0 : 100 - b], ks = [0, 1, 2].filter(function (k) { return w[k]; }), t = 0;
  if (!video) ks = ks.slice(0, Math.max(1, Math.floor(l)));          /* never more stretches than stills */
  var gap = video ? Math.min(DS_GAP, l / 10) : 0, all = ks.reduce(function (x, k) { return x + w[k]; }, 0), len = l - gap * (ks.length - 1);
  return ks.map(function (k, i) {
    var s = len * w[k] / all, to = i === ks.length - 1 ? l : t + s;
    if (!video && i < ks.length - 1) to = Math.min(l - (ks.length - 1 - i), Math.max(t + 1, Math.round(to)));
    var o = [Math.round(t * 10) / 10, Math.round(to * 10) / 10, k]; t = to + gap; return o;
  });
}
function dsAt(cut, t) {     /* the same rule as usefor.part_at; 3 = in a gap */
  for (var i = 0; i < cut.length; i++) if (cut[i][0] <= t && (t < cut[i][1] || i === cut.length - 1)) return cut[i][2];
  return 3;
}
/* {n: stills, m: masks} per stretch of a cut row, where a still that was Test stays Test and one that was Train is never Test */
function dsCount(v, cuts) {
  var out = cuts[0].map(function (c) { return {k: c[2], from: c[0], to: c[1], n: 0, m: 0}; }), more = {};
  if (v.e) out.forEach(function (o) { o.n = o.m = Math.round((o.to - o.from) / v.every); });
  v.t.forEach(function (t, i) {
    var c = cuts[t[0]], j = c.findIndex(function (x, y) { return x[0] <= t[1] && (t[1] < x[1] || y === c.length - 1); });
    if (j < 0) return;
    var was = v.s[i][1], k = was === 1 ? 2 : was === 2 && c[j][2] === 2 ? 1 : c[j][2], o = out[j];
    if (!o || o.k !== k) o = more[k] = more[k] || {k: k, n: 0, m: 0};
    o.n += 1; o.m += v.s[i][0];
  });
  return out.concat(Object.keys(more).map(function (k) { return more[k]; }));
}
function dsPlace(V, a, b, pick) {
  function dive(v) { return v.d || v.k; }
  /* a file without a part of its own goes where its dive is: a file added later never splits one. A file that was Train
     does not follow its dive to Test. */
  var asked = pick, first = {};
  pick = {};
  V.slice().sort(function (x, y) { return y.m - x.m; }).forEach(function (v) {
    var p = v.b === 2 ? (asked[v.k] === 3 ? 3 : 2) : asked[v.k], d = dive(v);
    if (p !== undefined && (first[d] === undefined || p === 2)) first[d] = p;
  });
  V.forEach(function (v) {
    var p = asked[v.k];
    if (p === undefined && v.b !== 2 && first[dive(v)] !== undefined && !(v.b === 3 && first[dive(v)] === 2)) p = first[dive(v)];
    if (p !== undefined) pick[v.k] = p;
  });
  var g = {}, U = {}, dives = {}, tot = 0, sum = [0, 0, 0];
  V.forEach(function (v) {
    var p = v.b === 2 && pick[v.k] !== 3 ? 2 : pick[v.k];
    if (p !== undefined) g[v.k] = p;
    if (p !== 3) { tot += v.m; dives[dive(v)] = (dives[dive(v)] || 0) + v.m; }
    if (p < 3) sum[p] += v.m;
    if (p === 4) { sum[0] += v.m * a / 100; sum[1] += v.m * (b - a) / 100; }
    if (p === undefined) (U[dive(v)] = U[dive(v)] || []).push(v);
  });
  var free = Object.keys(U).map(function (d) {
    return {k: d, m: U[d].reduce(function (x, v) { return x + v.m; }, 0), s: [].concat.apply([], U[d].map(function (v) { return v.s; })),
            b: U[d].some(function (v) { return v.b === 3; }) ? 3 : U[d].some(function (v) { return v.b === 1; }) ? 1 : 0};
  }).sort(function (x, y) { return y.m - x.m; });
  function give(d, k) { U[d].forEach(function (v) { g[v.k] = k; }); }
  var used = Object.keys(g).map(function (k) { return g[k]; });
  if (Object.keys(dives).length < 3) {
    var last = free[free.length - 1], other = free.length > 1 || used.indexOf(1) >= 0 || used.indexOf(4) >= 0;
    if (last && other && used.indexOf(2) < 0 && last.b !== 3 && last.m < tot * 0.3) { give(last.k, 2); free.pop(); }
    var split = used.indexOf(1) >= 0 || used.indexOf(4) >= 0 || free.some(function (u) { return u.b !== 3; });
    free.forEach(function (u) { give(u.k, u.b === 3 && split ? 0 : 4); });      /* what was Train stays Train, see below */
    return g;
  }
  /* what is placed already counts as one row a part, so dsSplit fills up the rest */
  var set = {}, rows = free.slice();
  sum.forEach(function (m, k) { if (m) { rows.push({k: "\u0000" + k, m: m, b: 0, s: []}); set["\u0000" + k] = k; } });
  /* a dive that was Train stays Train: a model that starts from one that learned from it would score too well on it.
     Only when nothing else is left for Validate may it go there. */
  var learned = Object.assign({}, set), got;
  free.forEach(function (u) { if (u.b === 3) learned[u.k] = 0; });
  got = dsSplit(rows, a, b, learned).g;
  if (used.indexOf(4) < 0 && !rows.some(function (u) { return got[u.k] === 1; })) got = dsSplit(rows, a, b, set).g;
  free.forEach(function (u) { give(u.k, got[u.k]); });
  return g;
}
/* The bar with two handles, the percentages and the three sums: on.set(k, x) while a handle moves, on.grab() before. */
function dsBar(f, on) {
  var tk = f.querySelector(".ds-tk"), hs = tk.querySelectorAll(".ds-h"), seg = tk.querySelectorAll("i"), sm = f.querySelectorAll(".ds-sm>div"), pc = f.querySelectorAll(".ds-pc span"), act = -1, a, b;
  function at(e) { var r = tk.getBoundingClientRect(); return 100 * (e.clientX - r.left) / r.width; }
  function set(k, x) { x = Math.round(x); on.set(k, k === 0 ? Math.max(5, Math.min(b - 5, x)) : Math.max(a + 5, Math.min(95, x))); }
  tk.addEventListener("pointerdown", function (e) { var x = at(e); on.grab(); act = Math.abs(x - a) <= Math.abs(x - b) ? 0 : 1; try { tk.setPointerCapture(e.pointerId); } catch (_) {} hs[act].focus({preventScroll: true}); e.preventDefault(); set(act, x); });
  tk.addEventListener("pointermove", function (e) { if (act >= 0) set(act, at(e)); });
  ["pointerup", "pointercancel"].forEach(function (t) { tk.addEventListener(t, function () { if (act >= 0) { act = -1; if (on.done) on.done(); } }); });
  hs.forEach(function (h, k) { h.addEventListener("keydown", function (e) { var d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (d) { e.preventDefault(); on.grab(); set(k, (k ? b : a) + d); if (on.done) on.done(); } }); });
  return function (a_, b_, sum, lines) {
    a = a_; b = b_;
    var w = [a, b - a, 100 - b], x = [0, a, b], tot = sum[0] + sum[1] + sum[2];
    w.forEach(function (p, k) { seg[k].style.left = x[k] + "%"; seg[k].style.width = p + "%"; pc[k].textContent = p + "%"; pc[k].style.left = Math.max(5, Math.min(95, x[k] + p / 2)) + "%"; });
    [a, b].forEach(function (p, k) { hs[k].style.left = p + "%"; hs[k].setAttribute("aria-valuenow", p); });
    sum.forEach(function (m, k) { var c = sm[k].children; c[0].textContent = (tot ? Math.round(100 * m / tot) : 0) + "%"; c[1].textContent = lines[k][0]; c[2].textContent = lines[k][1]; });
  };
}

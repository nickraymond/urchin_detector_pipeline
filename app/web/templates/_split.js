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

/* Optimize (D221), laptop and phone: the page Nick approved on 2026-12-29 (mockup v6), drawn from OPTIMIZE.view. A run is
   polled every 3 s; only what changed is drawn again, so nothing flashes. */
(function () {
  "use strict";
  var O = window.OPTIMIZE, ph = O.phone, box = document.getElementById("op"), at = O.at + "/studio/optimize";
  var SIZES = ["Nano", "Tiny", "Small"], TRY = ["Resolution", "Shrink size", "Windows", "Second look"];
  var CAMERAS = ["OpenMV N6", "OpenMV AE3", "Raspberry Pi Zero 2W"];
  var MONO = "font-family: 'JetBrains Mono', 'SF Mono', ui-monospace, monospace", PINK = "#c026d3", MUT = "#5f5f64";
  var LAB = MONO + "; font-size: " + (ph ? 10 : 11) + "px; font-weight: 500; letter-spacing: " + (ph ? 0 : ".06em") + "; text-transform: uppercase; color: " + MUT;
  var v = O.view, st = {edit: false, open: null, sel: null, hint: null, cams: false, type: null, use: "live", cls: 0, runs: null, all: false, error: v.error || "", wait: false};
  var set = {}, moving = true;

  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]; }); }
  function tick(on, edge) { return '<span aria-hidden="true" style="box-sizing: border-box; width: ' + (ph ? 16 : 14) + 'px; height: ' + (ph ? 16 : 14) + 'px; flex: none; border: 1px solid ' + (edge || "#141414") + '; background: ' + (on ? "#141414" : "#fff") + '; display: inline-flex; align-items: center; justify-content: center">' + (on ? '<svg width="10" height="8" viewBox="0 0 10 8"><path d="M1 4l3 3 5-6" fill="none" stroke="#fff" stroke-width="1.8"/></svg>' : "") + "</span>"; }
  function b(act, inner, style, more) { return '<button type="button" data-a="' + esc(act) + '" ' + (more || "") + ' style="' + style + '">' + inner + "</button>"; }
  function big(act, label, pink, off) {
    return ph ? b(act, label, "min-width: 132px; min-height: 48px; padding: 8px 16px; font-size: 15px", (pink ? 'class="pri"' : "") + (off ? " disabled" : ""))
              : b(act, label, "min-width: 132px", (pink ? 'class="primary"' : "") + (off ? " disabled" : "")); }
  function link(act, label) { return ph ? b(act, label, "border: 0; background: none; padding: 4px 0; min-height: 44px; font-size: 14px; font-weight: 400; color: #6b6b70; text-decoration: underline; text-underline-offset: 3px")
    : b(act, label, "border: 0; background: none; padding: 0; font-size: 13px; font-weight: 400; color: #6b6b70; text-decoration: underline; text-underline-offset: 3px"); }
  function seg(items, h) {
    return '<div style="display: flex; flex-wrap: wrap">' + items.map(function (x, i) {
      return b(x[1], esc(x[0]), "border: 1px solid #bdbdc3; " + (i ? "margin-left: -1px; " : "") + "background: " + (x[2] ? "#141414" : "#fff") + "; color: " + (x[2] ? "#fff" : x[3] ? "#85858b" : "#141414") + "; font-size: " + (h || 14) + "px; font-weight: 600; padding: 0 " + (h ? (ph ? 16 : 20) : ph ? 12 : 14) + "px; min-height: " + (ph ? (h ? 46 : 44) : h ? 42 : 36) + "px",
        x[3] ? 'aria-disabled="true"' : 'aria-pressed="' + !!x[2] + '"'); }).join("") + "</div>"; }
  function sec(x) { return ph ? '<div style="border-top: 1px solid #dcdce1">' + x + "</div>" : '<section class="wstep">' + x + "</section>"; }
  function head(n, name, right) {
    if (!ph) return '<div class="wsh"><span class="n"' + (n === "✓" ? ' style="color: #0b949e"' : "") + ">" + n + "</span><h2>" + name + '</h2><span class="ans" style="align-items: center">' + (right || "") + "</span></div>";
    return '<div style="display: flex; align-items: center; gap: 12px; padding: 4px 0; min-height: 44px"><span aria-hidden="true" style="width: 20px; flex: none; ' + (n === "✓" ? "color: #07717a; font-weight: 600; font-size: 14px" : MONO + "; font-size: 12px; color: #6b6b70") + '">' + n + '</span><span style="font-size: 15px; font-weight: 600">' + name + '</span><span style="margin-left: auto; display: flex; align-items: center; justify-content: flex-end; gap: 12px; font-size: 14px; text-align: right">' + (right || "") + "</span></div>"; }
  function time(s) { var m = s / 60; return m >= 60 ? "~" + Math.round(m / 30) / 2 + " h" : "~" + (m >= 10 ? Math.round(m / 5) * 5 : Math.max(1, Math.ceil(m))) + " min"; }
  function pct(x) { return x === null || x === undefined ? "–" : Math.round(100 * x) + "%"; }
  function whole(x) { return x === null || x === undefined ? "–" : x; }
  function found(x, of) { return whole(x[1]) + (of && x[0] ? '<span style="font-weight: 400; color: ' + MUT + '; font-size: 13px"> of ' + x[0] + "</span>" : ""); }
  function from(n, of, part, all) { return (n ? n + (all > n ? " of " + all : "") + " " : "") + (n === 1 && !(all > n) ? "still" : "stills") + " from " + vids(of, part); }
  function vids(n, part) { return n + " " + part + (n === 1 ? " video" : " videos"); }

  /* ---- what the next run would be: prefilled, then as the person left it */
  function fill() {
    var last = v.last;
    set = {}; moving = last ? last.moving : true;
    (v.groups || []).forEach(function (g) {
      var top = g.versions[0], was = last && last.types[g.type], had = last && last.offered[g.type];
      var same = top && had && had.version === top.number;             /* a newer version starts with everything ticked */
      var it = set[g.type] = {version: 0, off: {}, fx: {}, skip: false};
      if (!same) return;
      if (!was) { it.skip = true; return; }
      var i = g.versions.findIndex(function (x) { return x.number === was.version; });
      if (i < 0) return;
      it.version = i;
      had.sizes.forEach(function (s) { if (was.sizes.indexOf(s) < 0) it.off[s] = true; });
      TRY.forEach(function (f) { if (was.factors.indexOf(f) < 0) it.fx[f] = true; });
    });
    if (!set[st.sel]) { var g = (v.groups || []).filter(function (g) { return g.versions.length && !set[g.type].skip; })[0] || (v.groups || [])[0]; st.sel = g ? g.type : null; }
  }
  function group(g) {
    var it = set[g.type], ver = g.versions[it.version], tr = ver ? ver.sizes : {};
    var sizes = SIZES.filter(function (s) { return tr[s] && !it.off[s]; }), fx = TRY.filter(function (f) { return !it.fx[f]; });
    var on = !it.skip && sizes.length > 0 && fx.length > 0, bits = TRY.reduce(function (x, f, i) { return x | (it.fx[f] ? 0 : 1 << i); }, 0), secs = 0;
    if (on) sizes.forEach(function (s) { secs += (tr[s].ready ? 0 : g.int8) + ver.stills * (ver.work[bits] || [0])[0] * g.second[s] + ver.films * (g.film + g.looks * (ver.work[bits] || [0, 0])[1] * g.second[s]); });
    return {g: g, it: it, ver: ver, trained: tr, sizes: on ? sizes : [], fx: fx, on: on, secs: secs};
  }

  function setup() {
    var gs = v.groups.map(group), cur = gs.filter(function (x) { return x.g.type === st.sel; })[0] || gs[0], h = "";
    if (!gs.some(function (x) { return x.ver; }))
      return sec('<p style="font-size: ' + (ph ? 15 : 16) + 'px; margin: 14px 0">No trained model yet.</p>') + foot('<a class="' + (ph ? "btn" : "button") + '" href="' + train() + '">Train →</a>');
    var tiles = gs.map(function (x) {
      var on = x === cur, tag = '<span style="' + (ph ? "align-self: flex-start" : "margin-left: auto") + "; " + MONO + "; font-size: " + (ph ? 11 : 12) + "px; font-weight: 500; text-transform: uppercase; padding: 2px 8px; white-space: nowrap; background: " + (x.on ? "#d8eeef; color: #07717a" : "#ececef; color: #6b6b70") + '">' + (x.on ? "In this run" : "Left out") + "</span>";
      return '<div role="tab" tabindex="0" aria-selected="' + on + '" data-a="sel ' + x.g.type + '" style="cursor: pointer; box-sizing: border-box; min-width: 0; display: flex; flex-direction: column; gap: 8px; border: ' + (on ? "2px solid " + PINK : "1px solid #dcdce1") + "; background: " + (on ? "#fae5fc" : "#fff") + "; padding: " + (ph ? (on ? 9 : 10) : on ? 13 : 14) + 'px"><span style="display: flex; align-items: center; gap: ' + (ph ? 4 : 10) + "px; min-height: " + (ph ? 24 : 30) + 'px; font-size: 16px; font-weight: 600">'
        + b("in " + x.g.type, tick(x.on), "border: 0; background: none; padding: 0; min-height: 0; margin: " + (ph ? "-10px 0 -10px -12px" : "-4px") + "; width: " + (ph ? 44 : 22) + "px; height: " + (ph ? 44 : 22) + "px; display: inline-flex; align-items: center; justify-content: center; flex: none", 'role="checkbox" aria-checked="' + x.on + '" aria-label="' + x.g.title + ' in this run"' + (x.ver ? "" : " disabled"))
        + (ph ? "" : document.getElementById("op-" + x.g.type).innerHTML) + x.g.title + (ph ? "" : tag) + "</span>" + (ph ? tag : "")
        + '<span style="display: grid; grid-template-columns: auto 1fr; gap: 2px 12px; ' + MONO + '; font-size: 12px; color: #6b6b70"><span>Sizes</span><span style="text-align: right; color: #141414">' + (x.sizes.join(", ") || "–") + '</span><span>Time</span><span style="text-align: right; color: #141414">' + (x.on ? time(x.secs) : "–") + "</span></span></div>"; }).join("");
    h += '<div role="tablist" style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: ' + (ph ? 8 : 14) + 'px">' + tiles + "</div>";
    function lbl(t, last) { return '<div style="' + MONO + "; font-size: 11px; font-weight: 500; letter-spacing: .1em; text-transform: uppercase; color: #6b6b70; padding: 18px 0 " + (last ? 0 : 8) + 'px">' + t + "</div>"; }
    if (cur.ver) h += lbl("Version") + '<div style="display: flex"><span class="op-v" style="position: relative; box-sizing: border-box; display: flex; align-items: center; gap: 10px; border: 1px solid #bdbdc3; background: #fff; font-size: 14px; ' + (ph ? "flex: 1; padding: 0 12px; min-height: 44px" : "font-weight: 600; min-width: 230px; padding: 0 12px; min-height: 36px") + '"><span>' + esc(cur.ver.name + (cur.ver.day ? " · " + cur.ver.day : "")) + "</span>" + (cur.it.version === 0 ? '<span style="' + MONO + '; font-size: 11px; font-weight: 500; text-transform: uppercase; background: #d8eeef; color: #07717a; padding: 2px 7px">Newest</span>' : "")
      + '<span aria-hidden="true" style="margin-left: auto">▾</span><select data-c="version" aria-label="Version" style="position: absolute; inset: 0; width: 100%; height: 100%; min-height: 0; opacity: 0; font-size: 16px; cursor: pointer">' + cur.g.versions.map(function (x, i) { return '<option value="' + i + '"' + (i === cur.it.version ? " selected" : "") + ">" + esc(x.name + (x.day ? " · " + x.day : "")) + "</option>"; }).join("") + "</select></span></div>";
    var tipText = function (s) { return '<span>Not trained yet.</span><a href="' + train() + '" style="font-weight: 600; color: #141414; text-underline-offset: 3px' + (ph ? "; padding: 10px 0" : "") + '">Train ' + s + " →</a>"; };
    var tip = "background: #fff; border: 1px solid #141414; padding: 10px 12px; font-size: 14px; line-height: 1.4; color: #141414; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 2px 14px";
    h += lbl("Sizes") + three(SIZES.map(function (s) {
      var no = !cur.trained[s], on = cur.sizes.indexOf(s) >= 0;
      return cell("size " + s, s, on, no, no ? "Not trained" : cur.trained[s].from && "From " + cur.trained[s].from, !ph && st.hint === s ? '<div role="tooltip" style="position: absolute; left: 0; right: 0; top: 100%; z-index: 5; padding-top: 6px"><div style="' + tip + '">' + tipText(s) + "</div></div>" : "", 'data-size="' + s + '"'); }));
    if (ph && st.hint) h += '<div role="status" style="' + tip + '; margin-top: 8px">' + tipText(st.hint) + "</div>";
    h += lbl("Try", ph) + '<div style="display: flex; flex-wrap: wrap; gap: ' + (ph ? "0 18px" : "8px 26px") + '">' + TRY.map(function (f) {
      return b("fx " + f, tick(!cur.it.fx[f]) + f, "display: inline-flex; align-items: center; justify-content: flex-start; gap: 9px; border: 0; background: none; color: #141414; padding: 0; min-height: " + (ph ? 44 : 32) + "px; font-weight: 400; font-size: " + (ph ? 15 : 14) + "px" + (ph ? "; width: calc(50% - 9px); white-space: nowrap" : ""), 'role="checkbox" aria-checked="' + !cur.it.fx[f] + '"' + (cur.ver ? "" : " disabled")); }).join("") + "</div>";
    var out = sec(head("01", "Models") + '<div style="' + (ph ? "padding-bottom: 12px" : "margin: 14px 0 0 36px") + '">' + h + "</div>");
    var mv = seg([["Moving", "moving 1", moving], ["Fixed", "moving 0", !moving]]);
    out += sec(head("✓", "Camera", (ph ? "" : mv) + "<span>" + CAMERAS[0] + "</span>" + link("cams", "Change"))
      + (st.cams ? '<div style="' + (ph ? "padding-bottom: 12px" : "margin: 14px 0 0 36px") + '">' + three(CAMERAS.map(function (c, i) { return cell(i ? "" : "cams", c, !i, i > 0, i ? "Speed not measured" : "", "", ""); })) + "</div>" : "")
      + (ph ? '<div style="display: flex; justify-content: flex-end; padding-bottom: 14px">' + mv + "</div>" : ""));
    /* the last section: where it is scored, the time and Run */
    var used = gs.filter(function (x) { return x.on; }), short = used.filter(function (x) { return x.ver.short; })[0], sum = used.reduce(function (a, x) { return a + x.secs; }, 0);
    var counts = used.map(function (x) { return x.ver.videos; }).filter(function (n, i, xs) { return xs.indexOf(n) === i; }).sort(function (x, y) { return x - y; });
    var line = short ? short.ver.short : counts.length ? "Scored on " + (counts.length > 1 ? counts[0] + " and " : "") + vids(counts[counts.length - 1], "Validate") : "";
    var none = !used.length && cur.ver && !SIZES.some(function (s) { return cur.trained[s]; });
    if (none) line = "No model trained on " + cur.ver.name + ".";
    var total = used.length ? time(sum) + (used.length > 1 ? " for both" : "") : "–", off = !used.length || st.wait;
    var ln = '<span style="font-size: 14px; color: ' + (short || none ? "#141414" : MUT) + "; " + (ph ? "flex: 1 0 100%" : "margin-right: auto") + '">' + esc(line) + "</span>";
    var err = st.error ? '<p class="err" role="alert" style="' + (ph ? "padding: 0 0 10px" : "margin: 0 0 12px") + '">' + esc(st.error) + "</p>" : "";
    if (v.state === "run") return out + going(err) + (finished().length ? results(finished(), true) : "");      /* "Change" during a run: these choices are the next run's */
    if (short || none) out += sec(err + '<div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 10px 22px' + (ph ? "; padding: 16px 0" : "") + '">' + ln + (none ? big("train", "Train →") : big("dataset", "Dataset →")) + "</div>");
    else if (ph) out += sec('<div style="padding: 16px 0">' + err + '<div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 10px 22px">' + ln + '<span style="font-size: 22px; font-weight: 600' + (off ? "; opacity: .45" : "") + '">' + total + "</span>" + big("run", "Run", true, off) + "</div></div>");
    else out += sec(err + '<div class="act" style="margin: 0; align-items: flex-start">' + ln + "<div>" + big("run", "Run", true, off) + '<span class="est">' + total + "</span></div></div>");
    return out;
  }
  function train() { return O.at + "/studio/new"; }
  function three(x) { return '<div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: ' + (ph ? 8 : 14) + 'px">' + x.join("") + "</div>"; }
  function cell(act, name, on, no, why, more, attr) {
    return '<div ' + attr + ' style="position: relative; display: grid">' + b(act, '<span style="display: flex; align-items: center; gap: 9px; font-size: ' + (ph && name.length > 6 ? 13 : 15) + 'px; font-weight: 600">' + tick(on, no ? "#bdbdc3" : "") + esc(name) + "</span>" + (why ? '<span style="font-size: 12px; font-weight: 400; color: #6b6b70; padding-left: ' + (ph ? 0 : 23) + 'px">' + esc(why) + "</span>" : ""),
      "display: flex; flex-direction: column; align-items: flex-start; justify-content: center; gap: 2px; text-align: left; min-height: 60px; box-sizing: border-box; border: " + (on ? "2px solid " + PINK : "1px solid #dcdce1") + "; background: " + (on ? "#fae5fc" : no ? "#f3f3f5" : "#fff") + "; color: " + (no ? "#85858b" : "#141414") + "; padding: 8px " + (on ? 11 : 12) + "px",
      (no ? 'aria-disabled="true"' : 'aria-pressed="' + on + '"')) + (more || "") + "</div>"; }
  function foot(x) { return ph ? '<div style="position: sticky; bottom: calc(56px + env(safe-area-inset-bottom)); background: #fff; display: flex; align-items: center; justify-content: flex-end; border-top: 1px solid #dcdce1; margin-top: 14px; padding: 12px 0">' + x + "</div>" : '<div class="an-next"><div>' + x + "</div></div>"; }

  /* ---- the run and its results */
  var TITLE = {detector: "Detector", instance: "Segmenter"};
  function going(err) {        /* the run in progress: its bars and Stop */
    return sec('<div style="padding: ' + (ph ? 20 : 28) + 'px 0 0">' + err + '<div style="text-align: right; ' + MONO + '; font-size: 13px; color: #6b6b70; padding-bottom: 8px">' + (v.paused ? "Paused" : v.queued ? "Queued · " + time(v.left) : time(v.left) + " left") + "</div>"
      + v.bars.map(function (x) { var full = x.pct === 100; return '<div style="display: grid; grid-template-columns: ' + (ph ? 128 : 150) + "px minmax(0, 1fr) 48px; align-items: center; column-gap: 14px; min-height: " + (ph ? 36 : 38) + 'px"><span><span style="color: ' + MUT + '">' + TITLE[x.type] + '</span> <span style="font-weight: 600">' + x.size + '</span></span><span style="display: block; height: 8px; background: #dcdce1"><span style="display: block; height: 8px; background: ' + (full ? "#0b949e" : PINK) + "; width: " + x.pct + '%"></span></span><span style="text-align: right; font-weight: 600; color: ' + (x.failed ? "#b42318" : full ? "#07717a" : "#141414") + '">' + (x.failed ? "Failed" : full ? "✓" : x.pct ? x.pct + "%" : "") + "</span></div>"; }).join("")
      + '<div style="display: flex; justify-content: flex-end; gap: 12px; border-top: 1px solid #dcdce1; margin-top: 18px; padding-top: 16px">' + (v.paused ? big("resume", "Resume", true, st.wait) : "") + big("stop", "Stop", false, st.wait) + "</div></div>");
  }
  function finished() { return v.types.filter(function (t) { return v.results[t]; }); }
  function later() {
    var run = v.state === "run", bad = function (t, s) { return !run && v.bars.some(function (x) { return x.type === t && x.size === s && x.failed; }); };
    var sum = v.types.map(function (t) { return TITLE[t] + " " + v.asked.types[t].sizes.map(function (s) { return bad(t, s) ? s + ' <span style="font-weight: 600; color: #b42318">Failed</span>' : s; }).join(", "); }).join(" · ");
    var h = sec(head("✓", "Models", "<span>" + sum + "</span>" + link("edit", "Change"))) + sec(head("✓", "Camera", "<span>" + CAMERAS[0] + ", " + (v.asked.moving ? "moving" : "fixed") + "</span>" + link("edit", "Change")));
    var err = st.error ? '<p class="err" role="alert" style="margin: 0; padding: 10px 0">' + esc(st.error) + "</p>" : "";
    if (run) h += going(err);
    else h += err;
    var ready = finished();
    return ready.length ? h + results(ready, run) : h;
  }
  function share(t) { var x = v.bars.filter(function (y) { return y.type === t; }); return Math.round(x.reduce(function (a, y) { return a + (y.failed ? 100 : y.pct); }, 0) / x.length); }
  function id(t, use, r) { return [t, use, r.size, r.key].join("/"); }
  function ticked(ready) {
    var out = [];
    ready.forEach(function (t) { ["live", "after"].forEach(function (use) { v.results[t].rows.forEach(function (r) { if (v.ticks[id(t, use, r)]) out.push({type: t, use: use, model: r.model}); }); }); });
    return out;
  }
  function speed(use, r) { return use === "live" ? (r.about ? "~" : "") + r.pace.toFixed(1) : "~" + Math.round(r.wait) + " s"; }
  function results(ready, run) {
    var t = ready.indexOf(st.type) >= 0 ? st.type : ready[0], R = v.results[t], C = R.class_list, open = st.runs === null ? !run : st.runs;
    var cls = C[st.cls % C.length], n = ticked(ready).length;
    var h = '<div style="border-top: 1px solid #dcdce1; margin-top: ' + (run ? 18 : 0) + "px; padding-top: " + (ph ? 14 : 20) + 'px">' + seg(v.types.map(function (x) { var ok = ready.indexOf(x) >= 0; return [TITLE[x] + (ok ? "" : run ? " " + share(x) + "%" : v.bars.every(function (y) { return y.type !== x || y.failed; }) ? " failed" : " stopped"), ok ? "type " + x : "", x === t, !ok]; }), ph ? 15 : 16);
    var num = R.counted, cols = "display: grid; grid-template-columns: " + (num ? (ph ? "82px minmax(0, 1fr) 84px 44px 40px" : "minmax(70px, 100px) minmax(20px, 1fr) 92px 46px 46px") : ph ? "82px minmax(0, 1fr) 54px 52px" : "92px minmax(0, 1fr) 70px 62px") + "; align-items: center; column-gap: " + (ph || num ? 8 : 12) + "px";
    function tile(use, title) {
      if (!R[use].length) return "";
      var r = R.rows[R[use][0]], key = id(t, use, r), on = !!v.ticks[key], got = (R.test && R.test[use]) || (num ? r.count[use] || {} : r.per), f = ph ? 17 : 20, one = num && C.length === 1;
      return b("pick " + key, '<span style="display: flex; align-items: center; gap: 10px; min-height: 26px">' + tick(on) + '<span style="font-size: ' + f + 'px; font-weight: 600">' + title + '</span><span style="margin-left: auto; font-size: ' + f + 'px; font-weight: 600">' + r.size + '</span></span><span style="' + cols + '; margin-top: 10px"><span></span><span></span><span style="' + LAB + '; text-align: right; white-space: nowrap">Found' + (one ? " of " + (got[C[0].id] || [0])[0] : "") + '</span><span style="' + LAB + '; text-align: right">Wrong</span>' + (num ? '<span style="' + LAB + '; text-align: right">Twice</span>' : "") + "</span>"
        + C.map(function (c) { var x = got[c.id] || [null, null, null, null], full = num ? (x[0] ? x[1] / x[0] : 0) : x[0] || 0; return '<span style="' + cols + "; min-height: " + (ph ? 30 : 34) + 'px"><span style="font-size: 15px; overflow: hidden; text-overflow: ellipsis">' + esc(c.name) + '</span><span aria-hidden="true" style="display: block; height: 8px; background: ' + (on ? "#fff" : "#ececf0") + '"><span style="display: block; height: 8px; width: ' + Math.round(100 * full) + "%; background: " + esc(c.color) + '"></span></span><span style="font-size: ' + f + 'px; font-weight: 600; text-align: right; white-space: nowrap">' + (num ? found(x, !one) : pct(x[0])) + "</span>" + (num ? [x[2], x[3]].map(whole) : [pct(x[1])]).map(function (y) { return '<span style="' + MONO + "; font-size: 13px; color: " + MUT + '; text-align: right">' + y + "</span>"; }).join("") + "</span>"; }).join("")
        + '<span style="display: flex; justify-content: space-between; align-items: baseline; border-top: 1px solid #dcdce1; margin-top: 8px; padding-top: 9px"><span style="font-size: 14px; color: ' + MUT + '">' + (use === "live" ? "Detections a second" : "Time for 5 s of video") + '</span><span style="font-size: ' + f + 'px; font-weight: 600">' + speed(use, r) + "</span></span>"
        + '<span style="' + (ph ? "display: grid; grid-template-columns: repeat(3, minmax(0, 1fr))" : "display: flex; justify-content: space-between") + '; gap: 8px 12px; border-top: 1px solid #dcdce1; margin-top: 9px; padding-top: 10px">' + [["Resolution", r.res + "p"], ["Shrink to", r.shrink], ["Windows", r.windows], ["Second look", r.second || "Off"], ["Compensation", v.asked.moving ? "On" : "Off"]].map(function (x) { return '<span style="display: block"><span style="display: block; font-size: 12px; color: ' + MUT + '">' + x[0] + '</span><span style="display: block; font-size: 14px; font-weight: 600">' + x[1] + "</span></span>"; }).join("") + "</span>",
        "display: block; width: 100%; box-sizing: border-box; text-align: left; font-weight: 400; color: #141414; line-height: 1.4; border: " + (on ? "2px solid " + PINK : "1px solid #dcdce1") + "; background: " + (on ? "#fae5fc" : "#fff") + "; padding: " + (ph ? (on ? "11px 13px" : "12px 14px") : on ? "17px 19px" : "18px 20px"), 'role="checkbox" aria-checked="' + on + '"');
    }
    h += '<div style="display: grid; grid-template-columns: ' + (ph ? "minmax(0, 1fr)" : "repeat(2, minmax(0, 1fr))") + "; gap: " + (ph ? 10 : 16) + "px; margin-top: " + (ph ? 12 : 16) + 'px">' + tile("live", "Live") + tile("after", "After recording") + "</div>";
    h += '<div style="font-size: 14px; color: ' + MUT + '; padding: 12px 0">Picked ' + (R.test ? "on " + from(R.used, R.videos, "Validate", R.stills) + ", scored on " + (num ? from(R.test_used, R.test_videos, "Test", R.test_stills) : vids(R.test_videos, "Test")) : "and scored on " + from(R.used, R.videos, "Validate", R.stills)) + "</div>";
    h += '<div style="border-top: 1px solid #dcdce1">' + b("runs", '<span aria-hidden="true" style="font-size: 12px; margin-right: 8px">' + (open ? "▼" : "▶") + '</span>All runs <span style="font-weight: 400; color: #6b6b70; margin-left: 6px">' + R.rows.length + "</span>", "border: 0; background: none; color: #141414; padding: 14px 0; font-size: " + (ph ? 15 : 17) + "px; font-weight: 600", 'aria-expanded="' + open + '"');
    if (open) {
      h += '<div style="display: flex; flex-wrap: wrap; gap: 8px 14px">' + seg([["Live", "use live", st.use === "live"], ["After recording", "use after", st.use === "after"]]) + (C.length > 1 ? seg(C.map(function (c, i) { return [c.name, "cls " + i, c === cls]; })) : "") + "</div>";
      var rows = R[st.use].map(function (i) { return R.rows[i]; }), shown = rows.filter(function (r, i) { return st.all || i < 5 || v.ticks[id(t, st.use, r)]; });
      h += table(t, rows, shown, cls);
      if (shown.length < rows.length) h += '<div style="display: flex; justify-content: flex-end; padding-top: 12px">' + big("all", "Show all") + "</div>";
      var m = R.matter[st.use === "live" ? 0 : 1];
      if (m.length) h += '<div style="font-size: ' + (ph ? 15 : 17) + 'px; font-weight: 600; padding: 22px 0 8px">What mattered</div><div style="display: grid; grid-template-columns: repeat(' + (ph ? 1 : 4) + ", minmax(0, 1fr)); gap: " + (ph ? 0 : 16) + 'px">' + m.map(function (x) {
        return '<div style="' + (ph ? "display: grid; grid-template-columns: 120px minmax(0, 1fr) 44px; align-items: center; min-height: 32px" : "") + '"><div style="font-size: 14px">' + x[0] + '</div><div aria-hidden="true" style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 3px' + (ph ? "" : "; margin: 6px 0 4px") + '">' + [1, 2, 3].map(function (k) { return '<span style="height: 8px; background: ' + (x[1] >= k ? "#141414" : "#dcdce1") + '"></span>'; }).join("") + '</div><div style="font-size: 13px; color: ' + MUT + (ph ? "; text-align: right" : "") + '">' + ["", "Little", "Some", "Most"][x[1]] + "</div></div>"; }).join("") + "</div>";
    }
    return h + "</div>" + foot(big("deploy", "Deploy " + n + " →", false, !n)) + "</div>";
  }
  function table(t, rows, shown, c) {
    var last = st.use === "live" ? "Det./s" : "5 s takes", num = v.results[t].counted, g = ph ? "26px minmax(0, 1fr) " + (num ? "48px 50px 46px 74px" : "58px 58px 62px") : "54px 1.2fr 1.2fr 1fr 1fr 1.3fr 1fr 1fr " + (num ? "1fr " : "") + "1.1fr", twice = num ? "<span " + 'style="text-align: right"' + ">Twice</span>" : "", R = 'style="text-align: right"', h;
    if (ph) h = '<div style="display: grid; grid-template-columns: ' + g + "; " + LAB + '; letter-spacing: .02em; padding: 12px 6px 6px; border-bottom: 1px solid #dcdce1"><span></span><span>Size</span><span ' + R + ">Found</span><span " + R + ">Wrong</span>" + twice + "<span " + R + ">" + last + "</span></div>";
    else h = '<div style="display: grid; grid-template-columns: ' + g + "; column-gap: 8px; padding: 9px 10px; border-bottom: 1px solid #dcdce1; align-items: baseline; " + LAB + '; letter-spacing: .02em; margin-top: 10px"><span>Deploy</span><span>Size</span><span>Resolution</span><span>Shrink</span><span>Windows</span><span>Second look</span><span ' + R + ">Found</span><span " + R + ">Wrong</span>" + twice + "<span " + R + ">" + last + "</span></div>";
    return h + shown.map(function (r) {
      var key = id(t, st.use, r), on = !!v.ticks[key], x = num ? ((r.count[st.use] || {})[c.id] || [null, null, null, null]).slice(1).map(whole) : (r.per[c.id] || [null, null]).map(pct), marks = x.map(function (y) { return "<span " + R + ">" + y + "</span>"; }).join(""), w = r === rows[0] ? 600 : 400, base = "display: block; width: 100%; box-sizing: border-box; border: 0; border-bottom: 1px solid #dcdce1; text-align: left; color: #141414; line-height: 1.4; min-height: 0; background: " + (on ? "#fae5fc" : "#fff") + "; ";
      if (ph) return b("pick " + key, '<div style="display: grid; grid-template-columns: ' + g + "; align-items: center; font-size: 15px; font-weight: " + w + '">' + tick(on) + '<span style="font-weight: 600">' + r.size + "</span>" + marks + "<span " + R + ">" + speed(st.use, r) + '</span></div><div style="display: flex; flex-wrap: wrap; gap: 0 12px; font-size: 12px; font-weight: 400; color: ' + MUT + '; padding: 2px 0 0 26px"><span>' + r.res + "p</span><span>Shrink " + r.shrink + "</span><span>Windows " + r.windows + "</span><span>Look " + (r.second || "Off") + "</span></div>", base + "padding: 8px 6px", 'role="checkbox" aria-checked="' + on + '"');
      return b("pick " + key, '<span style="display: grid; grid-template-columns: ' + g + '; column-gap: 8px; align-items: center">' + tick(on) + "<span>" + r.size + "</span><span>" + r.res + "p</span><span>" + r.shrink + "</span><span>" + r.windows + "</span><span>" + (r.second || "Off") + "</span>" + marks + "<span " + R + ">" + speed(st.use, r) + "</span></span>", base + "padding: 9px 10px; font-size: 14px; font-weight: " + w, 'role="checkbox" aria-checked="' + on + '"'); }).join("");
  }

  /* ---- drawing and pressing */
  var was = "";
  function draw() {
    var h = v.state === "setup" || st.edit ? setup() : later();
    if (h === was) return;
    var f = document.activeElement, key = f && box.contains(f) ? f.dataset.a || f.dataset.c : null;
    box.innerHTML = was = h;
    if (key) Array.prototype.some.call(box.querySelectorAll("[data-a], [data-c]"), function (e) { if ((e.dataset.a || e.dataset.c) === key) { e.focus({preventScroll: true}); return true; } });
  }
  function take(n) {
    var had = v.results || {}, same = v.run === n.run;
    if (n.results) Object.keys(n.results).forEach(function (t) { if (!n.results[t] && same) n.results[t] = had[t]; });
    if (!n.groups) n.groups = v.groups;
    v = n;
  }
  function post(what, body, then) {
    st.wait = true; st.error = ""; draw();
    fetch(at + "/" + what, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})}).then(function (r) { return r.json(); }).then(function (r) {
      st.wait = false;
      if (r.error) { st.error = r.error; if (what === "run") reload(); } else then(r);
      draw();
    }).catch(function () { st.wait = false; st.error = "No answer from the app. Reload the page."; draw(); });
  }
  function edit() {             /* a run goes on: only Stop stops it */
    var go = function () { if (!st.mine) fill(); st.mine = false; st.edit = true; };
    st.error = ""; if (v.groups) go(); else reload(go); }
  function reload(then) { fetch(at + "/state?groups=1", {cache: "no-store"}).then(function (r) { return r.json(); }).then(function (r) { take(r); if (then) then(); draw(); }); }
  function stop() { post("stop", {}, function (r) { take(r); st.runs = null; if (!st.edit) fill(); st.edit = true; }); }
  var saving = {}, touched = {}, turn = 0;      /* ticks on their way to the app, and when each was last pressed */
  var act = {
    sel: function (t) { st.sel = t; st.hint = null; },
    "in": function (t) { var x = group(v.groups.filter(function (g) { return g.type === t; })[0]), it = x.it; st.sel = t; st.hint = null;
      if (x.on) { it.skip = true; return; }
      it.skip = false;
      if (!SIZES.some(function (s) { return x.trained[s] && !it.off[s]; })) it.off = {};
      if (!x.fx.length) it.fx = {}; },
    size: function (s) { var x = group(v.groups.filter(function (g) { return g.type === st.sel; })[0]), it = x.it;
      if (!x.trained[s]) { st.hint = ph && st.hint === s ? null : s; return; }
      if (it.skip) { it.skip = false; SIZES.forEach(function (y) { it.off[y] = y !== s; }); if (!x.fx.length) it.fx = {}; } else it.off[s] = !it.off[s]; },
    fx: function (f) { var it = set[st.sel]; it.fx[f] = !it.fx[f]; },
    moving: function (x) { moving = x === "1"; },
    cams: function () { st.cams = !st.cams; },
    dataset: function () { location.href = O.at + "/annotate/dataset"; },
    train: function () { location.href = train(); },
    run: function () { var types = {}; v.groups.map(group).forEach(function (x) { if (x.on) types[x.g.type] = {version: x.ver.number, sizes: x.sizes, factors: x.fx}; });
      post("run", {moving: moving, types: types}, function (r) { take(r); st.edit = st.mine = false; st.runs = null; st.type = null; st.all = false; }); },
    stop: stop,
    resume: function () { post("resume", {}, take); },
    edit: edit,
    type: function (t) { st.type = t; st.use = "live"; st.cls = 0; st.all = false; },
    runs: function () { st.runs = !(st.runs === null ? v.state !== "run" : st.runs); },
    use: function (u) { st.use = u; st.all = false; },
    cls: function (i) { st.cls = +i; },
    all: function () { st.all = true; },
    pick: function (key) { var on = !v.ticks[key], end = function () { saving[key] -= 1; touched[key] = ++turn; }; v.ticks[key] = on;
      saving[key] = (saving[key] || 0) + 1; touched[key] = ++turn;
      fetch(at + "/pick", {method: "POST", headers: {"Content-Type": "application/json"}, keepalive: true, body: JSON.stringify({run: v.run, key: key, on: on})}).then(function (r) { return r.json(); })
        .then(function (r) { end(); if (r.error) { v.ticks[key] = !on; st.error = r.error; draw(); } }, function () { end(); v.ticks[key] = !on; st.error = "Not saved. Reload the page."; draw(); }); },
    deploy: function () {
      if (Object.keys(saving).some(function (k) { return saving[k]; })) return void setTimeout(act.deploy, 100);      /* a tick is on its way */
      post("deploy", {run: v.run}, function (r) { location.href = O.at + r.to; });
    }
  };
  box.addEventListener("click", function (e) {
    var x = e.target.closest("[data-a]");
    if (!x || x.disabled || e.target.closest("a") || !x.dataset.a) return;
    var i = x.dataset.a.indexOf(" "), name = i < 0 ? x.dataset.a : x.dataset.a.slice(0, i);
    act[name](i < 0 ? "" : x.dataset.a.slice(i + 1)); draw();
  });
  box.addEventListener("keydown", function (e) { if ((e.key === "Enter" || e.key === " ") && e.target.getAttribute("role") === "tab") { e.preventDefault(); e.target.click(); } if (e.key === "Escape" && st.hint) { st.hint = null; draw(); } });
  box.addEventListener("change", function (e) { if (e.target.dataset.c === "version") { var it = set[st.sel]; it.version = +e.target.value; it.off = {}; st.hint = null; draw(); } });
  if (!ph) {        /* a greyed-out size says why while the pointer or the focus is on it */
    var hint = function (e, on) { var x = e.target.closest && e.target.closest("[data-size]"); if (!x) return; var s = x.dataset.size, g = v.groups.filter(function (y) { return y.type === st.sel; })[0];
      if (group(g).trained[s]) return; if (on ? st.hint === s : x.contains(e.relatedTarget) || st.hint !== s) return; st.hint = on ? s : null; draw(); };
    box.addEventListener("mouseover", function (e) { hint(e, true); }); box.addEventListener("mouseout", function (e) { hint(e, false); });
    box.addEventListener("focusin", function (e) { hint(e, true); }); box.addEventListener("focusout", function (e) { if (e.relatedTarget) hint(e, false); });
  }
  setInterval(function () {
    if (v.state !== "run" || document.hidden || st.wait || (document.activeElement || {}).tagName === "SELECT") return;
    var run = v.run, asked = turn;
    fetch(at + "/state?have=" + [run].concat(Object.keys(v.results || {})).join(","), {cache: "no-store"}).then(function (r) { return r.json(); }).then(function (r) {
      if (st.wait || v.run !== run || v.state !== "run") return;       /* pressed something meanwhile */
      var t = v.ticks; take(r);
      /* the project's ticks win (another device may have changed one), except those pressed here since the question */
      if (r.run === run) Object.keys(touched).forEach(function (k) { if (saving[k] || touched[k] > asked) v.ticks[k] = t[k]; });
      if (v.state === "setup") { st.error = v.error; if (!st.edit) fill(); }
      else if (v.state === "done") {        /* it ended by itself: its results, and the changed choices wait behind "Change" */
        if (v.error) st.error = v.error;
        if (st.edit) { st.edit = false; st.mine = true; }
      }
      draw();
    }).catch(function () {});
  }, 3000);
  if (v.groups) fill();
  draw();
})();

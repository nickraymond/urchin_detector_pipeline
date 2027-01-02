/* The Models list while something trains, Compare while it scores, and Deploy's step 4 while it builds or installs: every 5 s the part is fetched and
   swapped in place when it changed. What is open stays open (Nick, 2026-12-30: "it does not stay open"), also after Save,
   Pause, Resume and Cancel, which load the page again; what is typed but not sent stays in its field; and nothing is swapped
   under a finger or while someone types. data-at: the address to fetch, when it isn't the page's own.
   Deploy (data-at) is fetched in a hidden window too, since opening it is what starts the comparison after an install; its last
   answer checks the station, which can take a minute or more, so it is waited for and asked once (QC on 44e12bb). */
(function () {
  var box = document.getElementById("models") || document.getElementById("step-live") || document.getElementById("compare"), last = box.innerHTML, pressed = false;
  function opened(el) { var o = {}; el.querySelectorAll("details[data-k]").forEach(function (d) { o[d.dataset.k] = d.open; }); return o; }
  function reopen(el, o) { el.querySelectorAll("details[data-k]").forEach(function (d) { if (d.dataset.k in o) d.open = o[d.dataset.k]; }); }
  var key = "open " + location.pathname;
  try { reopen(box, JSON.parse(sessionStorage.getItem(key)) || {}); sessionStorage.removeItem(key); } catch (e) {}
  box.addEventListener("submit", function () { try { var o = opened(box); box.querySelectorAll("details.more").forEach(function (d) { delete o[d.dataset.k]; });      /* not a "⋯" menu */
    sessionStorage.setItem(key, JSON.stringify(o)); } catch (e) {} });
  if (!box.hasAttribute("data-active")) return;
  ["pointerdown", "touchstart"].forEach(function (e) { document.addEventListener(e, function () { pressed = true; }); });
  ["pointerup", "pointercancel", "touchend", "touchcancel"].forEach(function (e) { document.addEventListener(e, function () { setTimeout(function () { pressed = false; }, 400); }); });
  function fields() { return box.querySelectorAll('input[name="name"], input[name="host"], select[name="test"]'); }
  function which(i) { return i.name + " " + ((i.form.elements.model || {}).value || ""); }
  function busy() {
    return document.hidden || pressed || Array.prototype.indexOf.call(fields(), document.activeElement) >= 0;
  }
  function again() { setTimeout(tick, 5000); }
  function tick() {
    if (busy() && !box.dataset.at) return again();
    var stop = new AbortController(), late = setTimeout(function () { stop.abort(); }, box.dataset.at ? 180000 : 15000);      /* an answer that never comes */
    fetch(box.dataset.at || location.href, {cache: "no-store", signal: stop.signal}).then(function (r) { if (!r.ok) throw r; return r.text(); }).then(function (t) {
      clearTimeout(late);
      var now = new DOMParser().parseFromString(t, "text/html").getElementById(box.id);
      if (!now) return again();
      var plot = document.getElementById("model-plot"), fresh = now.ownerDocument.getElementById("model-plot");      /* D262 */
      if (plot && fresh && plot.innerHTML !== fresh.innerHTML) { plot.innerHTML = fresh.innerHTML; plot.hidden = fresh.hidden; }
      put(now);
    }).catch(function () { clearTimeout(late); again(); });                                                    /* the app is restarting: try again */
  }
  function put(now) {
    if (busy()) return now.hasAttribute("data-active") ? again() : setTimeout(put, 500, now);      /* the last answer is kept until it can be shown */
    if (now.innerHTML !== last) {
      last = now.innerHTML;
      reopen(now, opened(box));
      var typed = {};
      fields().forEach(function (i) { if (i.tagName === "INPUT" && i.value !== i.defaultValue) typed[which(i)] = i.value; });
      box.innerHTML = now.innerHTML;
      fields().forEach(function (i) { if (which(i) in typed) i.value = typed[which(i)]; });
    }
    if (now.hasAttribute("data-active")) again(); else box.removeAttribute("data-active");
  }
  again();
})();

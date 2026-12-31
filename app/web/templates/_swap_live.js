/* The Models list while something trains, and Deploy's step 4 while it builds or installs: every 5 s the part is fetched and
   swapped in place when it changed. What is open stays open (Nick, 2026-12-30: "it does not stay open"), also after Save,
   Pause, Resume and Cancel, which load the page again; what is typed but not sent stays in its field; and nothing is swapped
   under a finger or while someone types. data-at: the address to fetch, when it isn't the page's own. */
(function () {
  var box = document.getElementById("models") || document.getElementById("step-live"), last = box.innerHTML, pressed = false;
  function opened(el) { var o = {}; el.querySelectorAll("details[data-k]").forEach(function (d) { o[d.dataset.k] = d.open; }); return o; }
  function reopen(el, o) { el.querySelectorAll("details[data-k]").forEach(function (d) { if (d.dataset.k in o) d.open = o[d.dataset.k]; }); }
  var key = "open " + location.pathname;
  try { reopen(box, JSON.parse(sessionStorage.getItem(key)) || {}); sessionStorage.removeItem(key); } catch (e) {}
  box.addEventListener("submit", function () { try { var o = opened(box); box.querySelectorAll("details.more").forEach(function (d) { delete o[d.dataset.k]; });      /* not a "⋯" menu */
    sessionStorage.setItem(key, JSON.stringify(o)); } catch (e) {} });
  if (!box.hasAttribute("data-active")) return;
  ["pointerdown", "touchstart"].forEach(function (e) { document.addEventListener(e, function () { pressed = true; }); });
  ["pointerup", "pointercancel", "touchend", "touchcancel"].forEach(function (e) { document.addEventListener(e, function () { setTimeout(function () { pressed = false; }, 400); }); });
  function fields() { return box.querySelectorAll('input[name="name"], input[name="host"]'); }
  function which(i) { return i.name + " " + ((i.form.elements.model || {}).value || ""); }
  function busy() {
    return document.hidden || pressed || Array.prototype.indexOf.call(fields(), document.activeElement) >= 0;
  }
  function again() { setTimeout(tick, 5000); }
  function tick() {
    if (busy()) return again();
    var stop = new AbortController(), late = setTimeout(function () { stop.abort(); }, 15000);      /* an answer that never comes */
    fetch(box.dataset.at || location.href, {cache: "no-store", signal: stop.signal}).then(function (r) { if (!r.ok) throw r; return r.text(); }).then(function (t) {
      clearTimeout(late);
      var now = new DOMParser().parseFromString(t, "text/html").getElementById(box.id);
      if (!now || busy()) return again();
      if (now.innerHTML !== last) {
        last = now.innerHTML;
        reopen(now, opened(box));
        var typed = {};
        fields().forEach(function (i) { if (i.value !== i.defaultValue) typed[which(i)] = i.value; });
        box.innerHTML = now.innerHTML;
        fields().forEach(function (i) { if (which(i) in typed) i.value = typed[which(i)]; });
      }
      if (now.hasAttribute("data-active")) again(); else box.removeAttribute("data-active");
    }).catch(function () { clearTimeout(late); again(); });                                                    /* the app is restarting: try again */
  }
  again();
})();

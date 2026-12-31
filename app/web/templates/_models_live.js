/* Models while something trains: every 5 s the list is fetched and swapped in place when it changed. What is open stays
   open (Nick, 2026-12-30: "it does not stay open"), also after Save, Pause, Resume and Cancel, which load the page again; a
   name typed but not saved stays in its field; and nothing is swapped under a finger or while a name is being typed. */
(function () {
  var box = document.getElementById("models"), last = box.innerHTML, pressed = false;
  function opened(el) { var o = {}; el.querySelectorAll("details[data-k]").forEach(function (d) { o[d.dataset.k] = d.open; }); return o; }
  function reopen(el, o) { el.querySelectorAll("details[data-k]").forEach(function (d) { if (d.dataset.k in o) d.open = o[d.dataset.k]; }); }
  var key = "models-open " + location.pathname;
  try { reopen(box, JSON.parse(sessionStorage.getItem(key)) || {}); sessionStorage.removeItem(key); } catch (e) {}
  box.addEventListener("submit", function () { try { var o = opened(box); box.querySelectorAll("details.more").forEach(function (d) { delete o[d.dataset.k]; });      /* not a "⋯" menu */
    sessionStorage.setItem(key, JSON.stringify(o)); } catch (e) {} });
  if (!box.hasAttribute("data-active")) return;
  ["pointerdown", "touchstart"].forEach(function (e) { document.addEventListener(e, function () { pressed = true; }); });
  ["pointerup", "pointercancel", "touchend", "touchcancel"].forEach(function (e) { document.addEventListener(e, function () { setTimeout(function () { pressed = false; }, 400); }); });
  function fields() { return box.querySelectorAll('input[name="name"]'); }
  function busy() {
    return document.hidden || pressed || (box.contains(document.activeElement) && document.activeElement.name === "name");
  }
  function again() { setTimeout(tick, 5000); }
  function tick() {
    if (busy()) return again();
    var stop = new AbortController(), late = setTimeout(function () { stop.abort(); }, 15000);      /* an answer that never comes */
    fetch(location.href, {cache: "no-store", signal: stop.signal}).then(function (r) { if (!r.ok) throw r; return r.text(); }).then(function (t) {
      clearTimeout(late);
      var now = new DOMParser().parseFromString(t, "text/html").getElementById("models");
      if (!now || busy()) return again();
      if (now.innerHTML !== last) {
        last = now.innerHTML;
        reopen(now, opened(box));
        var names = {};
        fields().forEach(function (i) { if (i.value !== i.defaultValue) names[i.form.elements.model.value] = i.value; });
        box.innerHTML = now.innerHTML;
        fields().forEach(function (i) { var m = i.form.elements.model.value; if (m in names) i.value = names[m]; });
      }
      if (now.hasAttribute("data-active")) again(); else box.removeAttribute("data-active");
    }).catch(function () { clearTimeout(late); again(); });                                                    /* the app is restarting: try again */
  }
  again();
})();

/* Models while something trains: every 5 s the list is fetched and swapped in place when it changed. What is open stays
   open (Nick, 2026-12-30: "it does not stay open"), and nothing is swapped under a finger or while a name is being typed. */
(function () {
  var box = document.getElementById("models"), last = box.innerHTML, pressed = false;
  if (!box.hasAttribute("data-active")) return;
  ["pointerdown", "touchstart"].forEach(function (e) { document.addEventListener(e, function () { pressed = true; }); });
  ["pointerup", "pointercancel", "touchend", "touchcancel"].forEach(function (e) { document.addEventListener(e, function () { setTimeout(function () { pressed = false; }, 400); }); });
  function busy() {
    return document.hidden || pressed || Array.prototype.some.call(box.querySelectorAll('input[name="name"]'), function (i) {
      return i === document.activeElement || i.value !== i.defaultValue; });
  }
  function again() { setTimeout(tick, 5000); }
  function tick() {
    if (busy()) return again();
    fetch(location.href, {cache: "no-store"}).then(function (r) { if (!r.ok) throw r; return r.text(); }).then(function (t) {
      var now = new DOMParser().parseFromString(t, "text/html").getElementById("models");
      if (!now || busy()) return again();
      if (now.innerHTML !== last) {
        last = now.innerHTML;
        var open = {};
        box.querySelectorAll("details[data-k]").forEach(function (d) { open[d.dataset.k] = d.open; });
        now.querySelectorAll("details[data-k]").forEach(function (d) { if (d.dataset.k in open) d.open = open[d.dataset.k]; });
        box.innerHTML = now.innerHTML;
      }
      if (now.hasAttribute("data-active")) again(); else box.removeAttribute("data-active");
    }).catch(again);                                                    /* the app is restarting: try again */
  }
  again();
})();

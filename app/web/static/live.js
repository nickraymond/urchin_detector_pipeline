// Live job boxes (S4 bite 6b, Nick: "had to refresh the page"): every element with data-live
// polls its URL (an HTML fragment rendered by the same macros as the page) every 2 s and is
// replaced only when the fragment changed, so nothing flashes and no page reload is needed.
// data-reload-on="done error": reload the page once when a job that was running ends that way
// (the Labeling page then shows the new results and Run plan); its buttons follow the job too.
(function () {
  "use strict";
  if (window.liveLoaded) return;   // base.html loads it for the job bar; a page may load it too
  window.liveLoaded = true;
  const ACTIVE = ["queued", "running", "pausing"];
  let pressed = false;   // never swap a button away between mouse down and click
  document.addEventListener("pointerdown", () => { pressed = true; });
  document.addEventListener("pointerup", () => { setTimeout(() => { pressed = false; }, 300); });
  // Cancel cannot be undone, so it asks first (S8 Demo rehearsal: a click meant for Pause
  // landed on Cancel). Any form with data-confirm does the same.
  document.addEventListener("submit", e => {
    const f = e.target.closest("form[data-confirm]");
    if (f && !window.confirm(f.dataset.confirm)) e.preventDefault();
  }, true);

  function states(root) {
    return Array.from(root.querySelectorAll("[data-state]"), e => e.dataset.state);
  }
  // The page's own buttons (Run, Preview, Extract ...) follow its job: data-job-lock lists the
  // states in which a button is off; data-off-anyway keeps it off for another reason.
  function lock(now) {
    document.querySelectorAll("[data-job-lock]").forEach(b => {
      const off = b.dataset.jobLock.split(" ");
      b.disabled = b.hasAttribute("data-off-anyway") || now.some(s => off.includes(s));
    });
  }
  // QE PR 125 (3): while a field in the box is being filled in (Stop by on a running job), the
  // box still follows the job: every part of it is swapped except the form that holds the field,
  // which stays as it is (its value and focus kept). Where the new fragment's shape differs from
  // the box's, nothing is swapped until the field loses focus, as before.
  // whitespace between tags is not part of a box's shape (the page and its fragment differ in it)
  function kids(node) {
    return Array.from(node.childNodes).filter(c => c.nodeType !== 3 || c.textContent.trim() !== "");
  }
  function sameShape(a, b) {
    return a.nodeType === b.nodeType && a.nodeName === b.nodeName && kids(a).length === kids(b).length;
  }
  function patch(old, now, keep) {        // true when `old` now matches `now`, `keep` untouched
    if (old === keep) return true;
    if (!old.contains(keep)) { old.replaceWith(now); return true; }
    if (!sameShape(old, now)) return false;
    const mine = kids(old), theirs = kids(now);
    const pairs = mine.map((c, i) => [c, theirs[i]]);
    if (!pairs.every(([o, n]) => !o.contains(keep) || sameShape(o, n))) return false;
    for (const [o, n] of pairs) patch(o, n, keep);
    if (old.nodeType === 1) {
      for (const a of Array.from(now.attributes)) old.setAttribute(a.name, a.value);
    }
    return true;
  }
  function swapAround(box, text, keep) {
    const t = document.createElement("template");
    t.innerHTML = text;
    const now = document.createElement("div");
    now.append(t.content);
    const kept = keep.closest("form") || keep;
    const mine = kids(box), theirs = kids(now);
    if (mine.length !== theirs.length) return false;
    const pairs = mine.map((c, i) => [c, theirs[i]]);
    if (!pairs.every(([o, n]) => !o.contains(kept) || sameShape(o, n))) return false;
    pairs.forEach(([o, n]) => patch(o, n, kept));
    return true;
  }
  document.querySelectorAll("[data-live]").forEach(box => {
    let last = null;
    const reloadOn = (box.dataset.reloadOn || "").split(" ").filter(Boolean);
    async function tick() {
      // a field being filled in (not a button: a click is the `pressed` guard's)
      const f = document.activeElement;
      const editing = f && box.contains(f) && f.matches("input:not([type=hidden]):not([type=submit]), textarea, select")
        ? f : null;
      if (!document.hidden && !pressed) {
        try {
          const r = await fetch(box.dataset.live, {cache: "no-store"});
          const text = r.ok ? await r.text() : null;
          if (text !== null && text !== last) {
            const before = states(box);
            if (editing) {
              if (!swapAround(box, text, editing)) { setTimeout(tick, 2000); return; }
            } else if (last !== null || text.trim() !== box.innerHTML.trim()) box.innerHTML = text;
            last = text;
            const after = states(box);
            if (reloadOn.length) lock(after);
            if (before.some(s => ACTIVE.includes(s)) && after.some(s => reloadOn.includes(s))) {
              location.reload();
              return;
            }
          }
        } catch (e) { /* the app is restarting: try again */ }
      }
      setTimeout(tick, 2000);
    }
    setTimeout(tick, 2000);
  });
})();

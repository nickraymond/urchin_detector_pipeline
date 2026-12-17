// The review detail view (templates/_review_panel.html), one controller for Review boxes (OWL) and Review masks +
// labels (SAM): Nick 2026-12-03, "those review pages should be the same module … when we fix one issue it applies to
// both screens". The page's script calls window.reviewPanel(page) once, with its data handlers:
//   page.next(back)  Tab / Shift+Tab: select the next / previous object; only the close-up follows it (Nick: Tab
//                    never zooms the big picture)
//   page.del()  X    page.accept()  Enter    page.undo()  Z    page.add()  the add key (boxes B, masks A)
//   page.show(on)  Space / the switch        page.score(v)  the score slider        page.zoom(i)  [ ] / 1× … 8×
//   page.key(e)  any other key (masks: P / R / B urchin types); return true when taken
// It returns {msg(text, ok), status(text, done), legend(rows), drops(n, hid), score(), zoom(), setScore(v), show()}.
// Keys: ` folds the panel; F full screen; Esc, arrows and + / - / 0 stay with viewer.js.
(function () {
  "use strict";
  // Tab's next pick among ids (in the order shown): after cur; with no selection after a delete, the one that took the
  // deleted one's place `gap` (Shift+Tab: the one before it); with neither, the first (Shift+Tab: the last). Shared
  // by both review pages so a fix to one is the other's too (Nick, 2026-12-03 and 2026-12-08)
  window.reviewNext = function (ids, cur, gap, back) {
    const n = ids.length;
    if (!n) return -1;
    const k = ids.indexOf(cur);
    if (k >= 0) return ids[(k + (back ? -1 : 1) + n) % n];
    if (gap >= 0) return ids[((back ? gap - 1 : gap) % n + n) % n];
    return ids[back ? n - 1 : 0];
  };
  window.reviewPanel = function (page) {
    const viewer = document.getElementById("viewer");
    const panel = viewer.querySelector(".v-review");
    const $ = id => document.getElementById(id);
    const ZOOMS = 4;
    let cz = 0, showing = true;

    function sizePanel() {   // viewer.js fits the picture in the width right of the panel (data-inset)
      const w = panel.classList.contains("collapsed") ? 44 : 320;
      viewer.dataset.inset = String(w);
      viewer.dataset.side = "left";
      viewer.style.setProperty("--side", w + "px");
      if (window.viewerFit) window.viewerFit();
    }
    function fold() {
      panel.classList.toggle("collapsed");
      const t = panel.querySelector(".rv-toggle"), shut = panel.classList.contains("collapsed");
      t.innerHTML = shut ? "&raquo;" : "&laquo;";
      t.title = (shut ? "Show" : "Hide") + " the panel (`)";
      t.setAttribute("aria-label", t.title);
      sizePanel();
    }
    function zoom(i) {
      cz = Math.max(0, Math.min(ZOOMS - 1, i));
      $("rv-cz").querySelectorAll("button").forEach(b => b.classList.toggle("on", Number(b.dataset.czi) === cz));
      page.zoom(cz);
    }
    function show(on) {
      showing = on;
      $("rv-show").setAttribute("aria-checked", String(on));
      page.show(on);
    }
    function setScore(v) {
      $("rv-thr").value = v;
      $("rv-thr-v").textContent = Number(v).toFixed(2);
    }

    panel.querySelector(".rv-toggle").addEventListener("click", fold);
    $("rv-cz").addEventListener("click", e => {
      const b = e.target instanceof Element && e.target.closest("[data-czi]");
      if (b) { b.blur(); zoom(Number(b.dataset.czi)); }
    });
    $("rv-show").addEventListener("click", e => { e.currentTarget.blur(); show(!showing); });
    $("rv-thr").addEventListener("input", e => { setScore(e.target.value); page.score(Number(e.target.value)); });
    $("rv-thr").addEventListener("change", e => e.target.blur());   // Enter / Space go back to the review keys
    // Enter and Space must not press a focused button again (Enter is Accept)
    const click = (id, fn) => $(id).addEventListener("click", e => { e.currentTarget.blur(); fn(); });
    click("rv-delete", () => page.del());
    click("rv-accept", () => page.accept());
    click("rv-undo", () => page.undo());
    click("rv-add", () => page.add());

    document.addEventListener("keydown", e => {
      if (viewer.hidden || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.target instanceof Element && e.target.closest("input:not([type=range]), select, textarea")) return;
      const k = e.key;
      if (k === "Tab") page.next(e.shiftKey);
      else if (page.key && page.key(e)) { /* the page took it (urchin types) */ }
      else if (k === "x" || k === "X" || k === "Delete" || k === "Backspace") page.del();
      else if (k === page.addKey || k === page.addKey.toUpperCase()) page.add();
      else if (k === " ") show(!showing);
      else if (k === "Enter") page.accept();
      else if (k === "z" || k === "Z") page.undo();
      else if (k === "[" || k === "]") zoom(cz + (k === "]" ? 1 : -1));
      else if (k === "`") fold();
      else if (k === "f" || k === "F") document.fullscreenElement ? document.exitFullscreen() : viewer.requestFullscreen();
      else return;
      e.preventDefault();
    });
    sizePanel();

    return {
      sizePanel,
      msg(text, ok) { $("rv-msg").textContent = text || ""; $("rv-msg").classList.toggle("ok", !!ok); $("rv-msg").classList.toggle("error", !ok && !!text); },
      status(text, done) { $("rv-status").textContent = text; $("rv-status").classList.toggle("done", !!done); },
      // [{name, colour, n, toggle?, off?, dots?}]: the classes shown on this frame, as the mock's table; with toggle the
      // chip is a button (Nick 2026-12-03: it shows or hides that class; hollow when hidden)
      legend(rows) {
        $("rv-legend").tBodies[0].replaceChildren(...rows.map(r => {
          const tr = document.createElement("tr"), a = document.createElement("td"), b = document.createElement("td");
          const sw = document.createElement(r.toggle ? "button" : "i");
          sw.className = "sw" + (r.off ? " off" : "") + (r.dots ? " dots" : "");
          if (r.colour) sw.style.setProperty("--c", r.colour);
          if (!r.toggle) sw.style.background = r.colour;
          else { sw.type = "button"; sw.title = r.name; sw.addEventListener("click", e => { e.currentTarget.blur(); r.toggle(); }); }
          tr.classList.toggle("off", !!r.off);
          a.append(sw, r.name); b.className = "n"; b.textContent = r.n;
          tr.append(a, b);
          return tr;
        }));
      },
      // QE 14 on 266: Accept says how many it deletes while the score slider hides any (the same rule on both pages)
      // hid (QE 14 on 280): masks of classes whose chip is off; Accept still accepts them, so it says so
      drops(n, hid) {
        const parts = [n ? "deletes " + n : "", hid ? hid + " hidden" : ""].filter(Boolean);
        $("rv-accept").innerHTML = "Accept" + (parts.length ? " (" + parts.join(", ") + ")" : "") + " <kbd>Enter</kbd>";
        $("rv-accept").title = [n ? n + " under the score slider are deleted on Accept; Z brings them back" : "",
          hid ? hid + " hidden by their class chip are accepted too" : ""].filter(Boolean).join(". ");
      },
      score: () => Number($("rv-thr").value),
      setScore,
      zoom: () => cz,
      show: () => showing,
    };
  };
})();

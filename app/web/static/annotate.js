// Annotate (sprint AN, D182). Add media: Add files / Add folder show the path box; a new customer reloads the
// Nereus row with that customer's cameras.
document.querySelectorAll("[data-path]").forEach(b => b.addEventListener("click", () => {
  const box = document.querySelector(".pathbox");
  box.hidden = false;
  box.querySelector("input").focus();
}));
document.addEventListener("change", async ev => {
  const sel = ev.target.closest("select[data-reload]");
  if (!sel) return;
  const holder = sel.closest("[data-load]");
  const r = await fetch(sel.dataset.reload + "?" + new URLSearchParams({org: sel.value}), {cache: "no-store"});
  if (r.ok && holder) holder.innerHTML = await r.text();
});
// While an import or slice of this page runs, its rows and estimates follow it.
if (document.querySelector("[data-running]")) setInterval(() => {   // not while a person moves the split's handles or has a choice open (D220)
  if (!document.body.hasAttribute("data-busy")) location.reload();
}, 4000);

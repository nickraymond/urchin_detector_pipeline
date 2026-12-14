// A part of a page that needs an answer from outside the laptop (Import from Nereus): every element with
// data-load fetches that address once, after the page is shown, and puts the answer inside itself.
document.querySelectorAll("[data-load]").forEach(async box => {
  try {
    const r = await fetch(box.dataset.load, {cache: "no-store"});
    if (!r.ok) throw new Error(r.status);
    box.innerHTML = await r.text();
  } catch (e) {
    box.innerHTML = '<p class="error">Could not load this part. Reload the page to try again.</p>';
  }
});

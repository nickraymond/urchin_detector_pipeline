"""Where the back button at the bottom left of a page goes (D253; Nick, 2026-12-31: "a way to always be able to navigate
from the page I am on back to the previous page"): the page it is opened from. The Annotate steps and Deploy's steps name
the step before in their own templates (D205); this is every other page. Projects, the first page, has none."""

from __future__ import annotations

import re
from urllib.parse import quote, urlencode

OLD = ("classes", "sam-settings", "owl", "labeling", "labels", "export", "datasets", "models", "compare", "ingest", "clips",
       "extract", "review", "overview")          # the older pages, opened from Advanced


def parent(request, info=None) -> dict | None:
    """{"title", "href" (without the phone's prefix), "still": not held at the window's bottom edge (the older pages have
    their own bars), "from": the page that was open before wins (Jobs opens from everywhere)}; None: no button here."""
    path = request.url.path.rstrip("/") or "/"
    m = re.fullmatch(r"/p/([^/]+)/(.+)", path)
    if not m:
        if path == "/jobs" and info:
            return {"title": info["name"], "href": f"/p/{quote(info['name'])}", "from": True}
        if re.fullmatch(r"/jobs/\d+/log", path):
            return {"title": "Jobs", "href": "/jobs", "from": True}
        if re.fullmatch(r"/bench/cards/.+", path):
            return {"title": "Test cards", "href": "/bench/cards", "still": True}
        return {"title": "Projects", "href": "/", "from": path == "/jobs", "still": path != "/jobs"} if path != "/" else None
    p, page = f"/p/{quote(info['name'])}" if info else f"/p/{m[1]}", m[2]
    train = ("Train", "/studio/new")
    title, href = {
        "train": ("Advanced", "/advanced"),
        "studio/new": ("Dataset", "/annotate/dataset"), "studio/models": train, "studio/compare": ("Models", "/studio/models"),
        "studio/results": ("Models", "/studio/models"),
        "studio/optimize": train, "studio/install": ("Deploy", "/studio/deploy"), "flywheel": ("Annotate", "/annotate/media"),
        "advanced": ("Annotate", "/annotate/media"), "owl/boxes": ("Videos + OWL", "/owl"),
    }.get(page, (None, None))
    if page == "studio/results/review":
        title, href = "Results", "/studio/results?" + urlencode({"model": request.query_params.get("model", "")})
    if title is None and re.fullmatch(r"models/.+", page):
        title, href = "Models", "/models"
    if title is None and page in OLD:
        title, href = "Advanced", "/advanced"
    if title is None:
        return None
    return {"title": title, "href": p + href, "still": page in OLD or "/" in page and not page.startswith("studio/") or page == "studio/optimize"}

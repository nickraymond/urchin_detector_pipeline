"""Review keys that came back broken once (Nick, 2026-12-08). The app has no JavaScript runtime in its tests, so
these pin the wiring in the scripts; the behaviour itself was checked in a browser (DEV_LOG, 2026-12-08)."""

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "app" / "web" / "static"


def js(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def test_tab_after_a_delete_goes_on_from_the_deleted_box_on_review_boxes():
    """OWL Review boxes: X then Tab picks the box that took the deleted one's place, not the first box (the fix
    Review masks got in #217; the shared module lost it for boxes in #266)."""
    panel, boxes = js("reviewpanel.js"), js("reviewboxes.js")
    assert "window.reviewNext = function (ids, cur, gap, back)" in panel
    assert "if (gap >= 0) return ids[((back ? gap - 1 : gap) % n + n) % n];" in panel
    nxt = boxes.split("next(back) {", 1)[1].split("},", 1)[0]
    assert "window.reviewNext(" in nxt and "gap" in nxt
    dele = boxes.split("del() {", 1)[1].split("},", 1)[0]
    assert re.search(r"gap = shown\(\)\.findIndex\(\(\[, i\]\) => i === sel\);\s*items\.splice\(sel, 1\)", dele), dele


def test_space_keeps_the_zoom():
    """Space redraws the same frame keeping the zoom: the new picture is swapped in once loaded, and a resize or the
    side panel keeps the zoom too (only a new frame is fitted again)."""
    v = js("viewer.js")
    assert 'window.addEventListener("resize", refit);' in v and 'window.addEventListener("resize", fit);' not in v
    assert "window.viewerFit = () => { if (!viewer.hidden) refit(); };" in v
    assert "const pre = new Image();" in v
    lr = js("labelreview.js")
    assert "function redraw() {\n    frames[at].src = picture();\n    window.viewerShow(at, true);" in lr
    assert "show: toggleMasks" in lr and "if (cb.blur) cb.blur();" in lr


def test_review_sits_at_the_top_right_of_media_ingest_and_label():
    """Nick, 2026-12-08 5:21 PM: the Review button at the top right of the page, beside Run OWL / Run SAM, with its
    sub-text; solid when there is something to review, light (off) when a run comes first."""
    t = STATIC.parent / "templates"
    for page, top, rid in (("owl.html", 'id="owl-top"', 'id="owl-review"'), ("labeling.html", 'id="sam-top"', 'id="sam-review"')):
        s = (t / page).read_text(encoding="utf-8")
        row = s.split(top, 1)[1].split('<p class="rg-filters"', 1)[0].split('<form method="post" action="/p/{{ info.name }}/labeling/sources"', 1)[0]
        assert f'class="run review-top" {rid}' in row and "button primary{% if not" in row and "} off{% endif %}" in row
        assert s.count(rid) == 1
    assert ".rg-row1 .run.review-top { margin-left: auto;" in (STATIC / "style.css").read_text(encoding="utf-8")

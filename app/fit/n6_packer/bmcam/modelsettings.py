"""camera_settings.json: how a model wants to be used, inside its own package.

Purpose
  Nick, 2026-12-30: "when I deploy the models the camera app setting ride along
  with it". The urchin project writes the file, fwup/pack.py puts it beside
  model.json (--settings). This is the one place that says what is right in it.
  bmcam/modelslot.py reads it on the camera (DESIGN D148). docs/MODEL_SETTINGS.md has the format.

Use
  check(d, classes, side)   d: the file as json.loads gives it; classes, side: the
                            model's, None when not known. -> d

Failure modes
  ValueError that names the field. Fields this file does not know are left alone;
  a "format" other than FORMAT is refused.
"""
FORMAT = 1
NAME = "camera_settings.json"
SIDE = 256                      # pixels of a window: what every model of ours takes
MOST = 16384                    # bytes of the file: the camera reads it whole
USES = ("live", "after")
PER_S = (1, 10)                 # the range of video.record.detections_per_s (bmcam/settings.py; a test compares them)
WINDOWS_MOST = 64               # of one look: 40 would already be over a second with the smallest model


def _bad(where, want, got):
    raise ValueError("{}: {}: {}, not {!r}".format(NAME, where, want, got))


def _whole(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _get(d, name, where, kind):
    if name not in d:
        raise ValueError("{}: {}{} is missing".format(NAME, where, name))
    v = d[name]
    if not isinstance(v, kind):
        _bad(where + name, {bool: "true or false", dict: "an object", list: "a list"}[kind], v)
    return v


def _score(d, name, where):
    v = d.get(name)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
        _bad(where + name, "a number between 0 and 1", v)
    return v


def _size(d, where):
    for name in ("width", "height"):
        if not _whole(d.get(name)) or not 16 <= d[name] <= 4096:
            _bad(where + name, "a whole number from 16 to 4096", d.get(name))


def _look(d, where, side):
    _size(d, where)
    windows = _get(d, "windows", where, list)
    if not 1 <= len(windows) <= WINDOWS_MOST:
        _bad(where + "windows", "1 to {} windows".format(WINDOWS_MOST), len(windows))
    seen = []
    for at in windows:
        if not isinstance(at, list) or len(at) != 2 or not _whole(at[0]) or not _whole(at[1]) \
                or at[0] < 0 or at[1] < 0:
            _bad(where + "windows", "[x, y] in whole pixels from 0", at)
        # a picture smaller than a window has it at 0; the rest is filled up
        if side is not None and (at[0] and at[0] + side > d["width"] or at[1] and at[1] + side > d["height"]):
            _bad(where + "windows", "windows of {} pixels inside {}x{}".format(side, d["width"], d["height"]), at)
        if at in seen:
            _bad(where + "windows", "each window once", at)
        seen.append(at)


def check(d, classes=None, side=None):
    if not isinstance(d, dict):
        _bad("the file", "an object", d)
    if not _whole(d.get("format")) or d["format"] != FORMAT:
        _bad("format", str(FORMAT), d.get("format"))
    if d.get("camera", "n6") != "n6":
        _bad("camera", '"n6"', d["camera"])
    ids = _get(d, "class_ids", "", list)
    if not ids or not all([_whole(c) and 0 < c < 65536 for c in ids]) or len(set(ids)) != len(ids):
        _bad("class_ids", "different whole numbers from 1 to 65535", ids)
    if classes is not None and ids != list(classes):
        _bad("class_ids", "{} as in model.json".format(list(classes)), ids)
    _get(d, "tracking", "", bool)
    _get(d, "compensation", "", bool)
    if d.get("default_use") not in USES:
        _bad("default_use", '"live" or "after"', d.get("default_use"))
    merge = _get(d, "merge", "", dict)
    _score(merge, "same_iou", "merge.")
    _score(merge, "inside_smaller", "merge.")
    if not _whole(merge.get("edge_px")) or not 0 <= merge["edge_px"] <= 64:
        _bad("merge.edge_px", "a whole number from 0 to 64", merge.get("edge_px"))
    tracker = _get(d, "tracker", "", dict)
    if _score(tracker, "continue", "tracker.") > _score(tracker, "start", "tracker."):
        _bad("tracker.continue", "at most tracker.start", tracker["continue"])
    setups = _get(d, "setups", "", list)
    if not setups:
        _bad("setups", "one or more", setups)
    for n, s in enumerate(setups):
        at = "setups[{}].".format(n)
        if not isinstance(s, dict) or s.get("use") not in USES:
            _bad(at + "use", '"live" or "after"', s.get("use") if isinstance(s, dict) else s)
        _size(_get(s, "recording", at, dict), at + "recording.")
        for other in setups[:n]:
            if other["use"] == s["use"] and other["recording"]["width"] == s["recording"]["width"] \
                    and other["recording"]["height"] == s["recording"]["height"]:
                _bad(at + "recording", "one setup for a use and a size", "a second {} one".format(s["use"]))
        _look(_get(s, "look", at, dict), at + "look.", side)
        if s.get("second_look") is not None:
            _look(_get(s, "second_look", at, dict), at + "second_look.", side)
            if s["second_look"]["width"] >= s["look"]["width"]:
                _bad(at + "second_look.width", "less than the first look's {}".format(s["look"]["width"]), s["second_look"]["width"])
        _score(s, "score_limit", at)
        if not _whole(s.get("detections_per_s")) or not PER_S[0] <= s["detections_per_s"] <= PER_S[1]:
            _bad(at + "detections_per_s", "a whole number from {} to {}".format(*PER_S), s.get("detections_per_s"))
    if d["default_use"] not in [s["use"] for s in setups]:
        _bad("default_use", "the use of one of the setups", d["default_use"])
    return d

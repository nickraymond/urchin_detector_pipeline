"""Lead 6 (AE3 cards 36b and 36d on unit 1): the several-models stage scripts, run in CPython with a stub `ml`, `gc`
and `time`, as the board runs them. ml.Model's "ValueError: Failed to allocate tensors" is no room, as MemoryError
is, at each of the three loads; any other ValueError stays a fault. No hardware."""

import json
import types

import pytest

from app.bench.agent import bench_agent as ag

FILL = {"n": 3, "seed": ag.SEED, "a": ag.LCG_A, "c": ag.LCG_C, "m": ag.LCG_M, "no_room_words": ag.NO_ROOM_WORDS,
        "k": 2}
PATHS = ["/flash/nb_a.tflite", "/flash/nb_b.tflite"]


def run(code, fail_at, error, env=None):
    """Exec one stage with ml.Model raising `error` on its `fail_at`-th call (from 1); returns its NB marker."""
    calls, out = [], []

    def model(path):
        calls.append(path)
        if len(calls) == fail_at:
            raise error
        return types.SimpleNamespace(path=path, input_shape=[(1, 8, 8, 3)], predict=lambda x: None)
    g = {"ml": types.SimpleNamespace(Model=model), "json": json, "print": out.append,
         "gc": types.SimpleNamespace(collect=lambda: None, mem_free=lambda: 4_000_000),
         "time": types.SimpleNamespace(ticks_us=lambda: 0, ticks_diff=lambda a, b: 0), **(env or {})}
    exec(code % {**FILL, "paths": PATHS}, g)
    return json.loads(out[-1][len("NB:"):])


ALLOC = ValueError("Failed to allocate tensors")


class _Img:
    def __init__(self, w, h, fmt):
        self.buf = bytearray(w * h * 2)

    def bytearray(self):
        return self.buf


IMAGE = types.SimpleNamespace(Image=_Img, GRAYSCALE=1, RGB565=2)


def test_load_together_takes_failed_to_allocate_tensors_as_no_room():
    got = run(ag.TOGETHER_STAGES[1][1], 2, ALLOC)
    assert got["no_room"] == "1 of 2 loaded, then ValueError: Failed to allocate tensors"
    assert run(ag.TOGETHER_STAGES[1][1], 2, MemoryError("memory allocation failed"))["no_room"].startswith(
        "1 of 2 loaded, then MemoryError")


def test_a_sequence_takes_it_as_even_one_alone_does_not_load_or_did_not_load_after_them():
    """Card 43b: stage 2 loads nothing; stage 3's first load failing is "even one alone" (a fresh exec), a later one
    "did not load after them"."""
    assert run(ag.SEQUENCE_STAGES[1][1], 1, ALLOC) == {"stage": 2, "inputs": [], "no_room": None}
    env = {"paths": PATHS, "no_room": None, "image": IMAGE, "hashlib": __import__("hashlib"),
           "binascii": __import__("binascii")}
    got = run(ag.SEQUENCE_STAGES[2][1], 1, ALLOC, env=env)
    assert got["no_room"] == "even one alone does not load (0 of 2 did): Failed to allocate tensors"
    got = run(ag.SEQUENCE_STAGES[2][1], 2, ALLOC, env=env)
    assert got["no_room"] == "1 of 2 ran, then /flash/nb_b.tflite did not load after them: Failed to allocate tensors"
    assert len(got["steps"]) == 1 and got["steps"][0]["input_bytes"] == 8 * 8 * 2


def test_the_sequence_holds_no_input_before_a_models_load():
    """Card 43b: each input is made after its own model's load and freed before the next load."""
    held, events = [], []

    class Img:
        def __init__(self, w, h, fmt):
            self.buf = bytearray(w * h * 2)
            held.append(self)

        def bytearray(self):
            return self.buf

    def model(path):
        events.append(("load", path, len(held)))
        return types.SimpleNamespace(path=path, input_shape=[(1, 8, 8, 3)], predict=lambda x: None)
    out = []
    g = {"ml": types.SimpleNamespace(Model=model), "json": json, "print": out.append, "paths": PATHS, "no_room": None,
         "gc": types.SimpleNamespace(collect=lambda: held.clear(), mem_free=lambda: 4_000_000),
         "time": types.SimpleNamespace(ticks_us=lambda: 0, ticks_diff=lambda a, b: 0),
         "image": types.SimpleNamespace(Image=Img, GRAYSCALE=1, RGB565=2), "hashlib": __import__("hashlib"),
         "binascii": __import__("binascii")}
    exec(ag.SEQUENCE_STAGES[1][1] % {**FILL, "paths": PATHS}, dict(g))
    exec(ag.SEQUENCE_STAGES[2][1] % {**FILL, "paths": PATHS}, g)
    assert events == [("load", PATHS[0], 0), ("load", PATHS[1], 0)]      # no input held at either load


def test_any_other_value_error_stays_a_fault():
    for code, env in ((ag.TOGETHER_STAGES[1][1], None),
                      (ag.SEQUENCE_STAGES[2][1], {"paths": PATHS, "no_room": None})):
        with pytest.raises(ValueError, match="bad model"):
            run(code, 1, ValueError("bad model"), env)


def test_the_alone_check_loads_one_model_in_its_own_exec():
    """QE 14 (PR 208 nit, D108): the model that failed after the others, asked alone."""
    code = ag.ALONE_STAGES[1][1] % {"path": PATHS[1], "no_room_words": ag.NO_ROOM_WORDS, "k": 2}
    calls, out = [], []

    def model(path, fail):
        calls.append(path)
        if fail:
            raise fail
        return object()
    for fail, want in ((None, None), (ALLOC, "Failed to allocate tensors")):
        g = {"ml": types.SimpleNamespace(Model=lambda p, f=fail: model(p, f)), "json": json, "print": out.append,
             "gc": types.SimpleNamespace(collect=lambda: None)}
        exec(code, g)
        assert json.loads(out[-1][3:]) == {"stage": 2, "alone": want}
    assert calls == [PATHS[1], PATHS[1]]
    with pytest.raises(ValueError, match="bad model"):
        exec(code, {**g, "ml": types.SimpleNamespace(Model=lambda p: model(p, ValueError("bad model")))})

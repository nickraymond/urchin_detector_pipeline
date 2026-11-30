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
        return types.SimpleNamespace(path=path)
    g = {"ml": types.SimpleNamespace(Model=model), "json": json, "print": out.append,
         "gc": types.SimpleNamespace(collect=lambda: None, mem_free=lambda: 4_000_000),
         "time": types.SimpleNamespace(ticks_us=lambda: 0, ticks_diff=lambda a, b: 0), **(env or {})}
    exec(code % {**FILL, "paths": PATHS}, g)
    return json.loads(out[-1][len("NB:"):])


ALLOC = ValueError("Failed to allocate tensors")


def test_load_together_takes_failed_to_allocate_tensors_as_no_room():
    got = run(ag.TOGETHER_STAGES[1][1], 2, ALLOC)
    assert got["no_room"] == "1 of 2 loaded, then ValueError: Failed to allocate tensors"
    assert run(ag.TOGETHER_STAGES[1][1], 2, MemoryError("memory allocation failed"))["no_room"].startswith(
        "1 of 2 loaded, then MemoryError")


def test_a_sequence_takes_it_as_even_one_alone_does_not_load_or_did_not_load_again():
    got = run(ag.SEQUENCE_STAGES[1][1], 1, ALLOC)
    assert got["no_room"] == "even one alone does not load (0 of 2 did): Failed to allocate tensors"
    got = run(ag.SEQUENCE_STAGES[2][1], 1, ALLOC, env={"paths": PATHS, "no_room": None})
    assert got["no_room"] == "0 of 2 ran, then /flash/nb_a.tflite did not load again: Failed to allocate tensors"


def test_any_other_value_error_stays_a_fault():
    for code, env in ((ag.TOGETHER_STAGES[1][1], None), (ag.SEQUENCE_STAGES[1][1], None),
                      (ag.SEQUENCE_STAGES[2][1], {"paths": PATHS, "no_room": None})):
        with pytest.raises(ValueError, match="bad model"):
            run(code, 1, ValueError("bad model"), env)

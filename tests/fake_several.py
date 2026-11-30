"""The fake cameras' answers to S7 bite 6b's several-models stages (TOGETHER_STAGES, SEQUENCE_STAGES), shared by
fake_n6.py and fake_ae3.py. Memory: `heap` (free before the load) and each model's take, `size_of(path)` (a /flash
file's size, as ml.Model copies it into the heap; a /rom model 1,000 bytes; the fault `model_heap` overrides both).
A load that does not fit prints `no_room` with MemoryError's words, as the board script does. Model i (from 1) runs
10,000 × i µs per inference; a load takes 30 ms, an unload 1 ms."""

import ast
import hashlib
import json
import re

from app.bench.agent.bench_agent import synthetic_bytes

IMAGE = synthetic_bytes(8, 8, 3)
INPUT = {"input_shape": [1, 8, 8, 3], "input_bytes": len(IMAGE), "input_sha256": hashlib.sha256(IMAGE).hexdigest()}


def answer(s, code, heap, size_of):
    """The stage's marker fields, or None when `code` is not a several-models stage; a str is a board error. The fault
    `input_differs` makes the board's input another image (D83a)."""
    input_ = ({**INPUT, "input_sha256": hashlib.sha256(IMAGE + b"!").hexdigest()} if s.faults.get("input_differs")
              else INPUT)
    if "'alone': alone" in code:                                  # QE 14 (PR 208 nit): one model asked alone
        path = re.search(r"ml\.Model\('([^']+)'\)", code).group(1)
        size = s.faults.get("model_heap") or size_of(path)
        return {"alone": None if size is not None and size <= heap and not s.faults.get("alone_fails")
                else "memory allocation failed"}
    if "paths = " in code:
        paths = ast.literal_eval(re.search(r"paths = (\[[^\]]*\])", code).group(1))
        sizes = [s.faults.get("model_heap") or size_of(p) for p in paths]
        if None in sizes:
            return f"OSError: [Errno 2] ENOENT {paths[sizes.index(None)]}"
        s.put("several", json.dumps({"paths": paths, "sizes": sizes, "heap": heap}))
        if "ms = []" in code:                                   # load together
            fits = sum(sizes) <= heap
            return {"mem_after_load": heap - sum(sizes) if fits else heap,
                    "no_room": None if fits else f"{sum(1 for i in range(len(sizes)) if sum(sizes[:i + 1]) <= heap)} "
                                                 f"of {len(paths)} loaded, then MemoryError: memory allocation failed"}
        s.put("prepass", "1" if "ml.Model(" in code else "0")  # a stage 2 that loads before the sequence
        return {"inputs": [], "no_room": None}                  # card 43b: nothing loaded before stage 3
    if "out = []" not in code and "steps = []" not in code:
        return None
    st, n = json.loads(s.get("several")), int(re.search(r"for _ in range\((\d+)\):", code).group(1))
    run = lambda i: {"us_total": 10_000 * i * n, "us_min": 10_000 * i - 50, "us_max": 10_000 * i + 50}  # noqa: E731
    if "out = []" in code:
        return {"models": [{**input_, **run(i)} for i in range(1, len(st["paths"]) + 1)],
                "mem_after": st["heap"] - sum(st["sizes"]) - 500}
    if s.faults.get("prepass_frag") and s.get("prepass") == "1":   # card 43b: a pre-pass leaves the heap too cut up
        return {"steps": [], "us_all": 0, "mem_low": st["heap"],
                "no_room": f"0 of {len(st['paths'])} ran, then {st['paths'][0]} did not load again: "
                           "Failed to allocate tensors"}
    if s.faults.get("after_them"):                         # QE 14 (PR 208 nit): model 2 fails after model 1 ran
        return {"steps": [{**input_, **run(1), "load_us": 30_000, "unload_us": 1_000}], "us_all": 0,
                "mem_low": st["heap"], "no_room": f"1 of {len(st['paths'])} ran, then {st['paths'][1]} did not load "
                                                  "after them: Failed to allocate tensors"}
    big = next((k for k, z in enumerate(st["sizes"]) if z > st["heap"]), None)   # one alone does not fit
    if big is not None:
        p = st["paths"][big]
        return {"steps": [], "us_all": 0, "mem_low": st["heap"], "no_room": (
            f"even one alone does not load (0 of {len(st['paths'])} did): memory allocation failed" if big == 0 else
            f"{big} of {len(st['paths'])} ran, then {p} did not load after them: memory allocation failed")}
    steps = [{**input_, **run(i), "load_us": 30_000, "unload_us": 1_000} for i in range(1, len(st["paths"]) + 1)]
    return {"steps": steps, "us_all": sum(t["load_us"] + t["unload_us"] + t["us_total"] * (n + 2) // n for t in steps),
            "mem_low": st["heap"] - max(st["sizes"])}

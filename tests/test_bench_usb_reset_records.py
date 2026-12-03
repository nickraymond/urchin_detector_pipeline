"""D126 records (lead 8, card 62): a board USB reset reported by the agent during an image step goes on that image's
images.jsonl line, and every reset the run's records hold (timing.jsonl, images.jsonl, a step that stopped) goes into
run.json. Stub board and transport; nothing touches a board."""

import json

import numpy as np

from app.bench import worker
from app.bench.transport import Transport
from app.bench.board import BoardError, NO_ANSWER

RESET = {"board": "AE3", "device": "3-1", "at": "22:15:44"}


class StubTransport(Transport):
    def __init__(self, reset_on):
        self.reset_on, self.calls = reset_on, 0

    def answer(self, a):            # as request() keeps an agent answer's resets (its own test below)
        if a.get("usb_resets"):
            self.__dict__.setdefault("_usb_resets", []).extend(a["usb_resets"])


class StubBoard:
    def __init__(self, transport):
        self.transport = transport

    def infer_tiles(self, name, tiles):
        self.transport.calls += 1
        if self.transport.calls == self.transport.reset_on:
            self.transport.answer({"ok": True, "usb_reset": True, "usb_resets": [RESET]})
        return [[np.zeros(2, np.float32)] for _ in tiles]


def test_an_image_steps_reset_goes_on_its_line_and_into_run_json(tmp_path, monkeypatch):
    from app.evaluate import worker as ev
    monkeypatch.setattr(worker.cards, "sha256_file", lambda p: "s")
    monkeypatch.setattr(worker.cards, "image_sample", lambda im: im)
    monkeypatch.setattr(ev, "cut", lambda sample, f, c, o: ({"scale": 1.0}, (4, 4), [(0, 0, b"t")]))
    monkeypatch.setattr(worker.jw, "emit", lambda *a, **k: None)
    ctl = type("C", (), {"pause_requested": lambda self: False})()
    c = {"number": 62, "models": [{"name": "m"}],
         "images": {"prep": {"m": {"factor": 1, "canvas": 4, "overlap": 0}},
                    "images": [{"path": "a", "file": f"f{i}.jpg", "sha256": "s"} for i in range(3)]}}
    tr = StubTransport(reset_on=2)
    tr.answer({"ok": True, "usb_resets": [{"board": "AE3", "device": "3-1", "at": "earlier"}]})   # a step before
    assert worker._images_stage(StubBoard(tr), c, tmp_path, ctl) is False
    lines = [json.loads(x) for x in (tmp_path / "images.jsonl").read_text().splitlines()]
    assert [x.get("usb_reset") for x in lines] == [None, True, None]      # only image 2's line, and only its reset
    assert lines[1]["usb_resets"] == [RESET]
    (tmp_path / "timing.jsonl").write_text(json.dumps({"window": 1, "usb_reset": True, "usb_resets": [RESET]}) + "\n")
    worker._write(tmp_path / "run.json", {"outcome": "done", "usb_resets_stopped": [RESET]})
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["usb_reset"] is True and run["usb_resets"] == [RESET, RESET, RESET]   # timing, image 2, the stop
    worker._write(tmp_path / "other.json", {"x": 1})
    assert "usb_reset" not in json.loads((tmp_path / "other.json").read_text())


def test_a_run_without_resets_says_nothing(tmp_path):
    worker._write(tmp_path / "run.json", {"outcome": "done"})
    assert "usb_reset" not in json.loads((tmp_path / "run.json").read_text())


def test_the_transport_keeps_resets_from_answers_and_refusals():
    """The real request(): an answer with usb_resets (ok, or a refusal after the retry wedged again) is kept for the
    step's record before it returns or raises; take_usb_resets() hands each reset over once."""
    import itertools
    import queue

    import pytest

    class Pipe:
        def write(self, s):
            pass

        def flush(self):
            pass

    tr = Transport()
    tr.proc = type("P", (), {"poll": lambda self: None, "stdin": Pipe()})()
    tr._ids, tr._lines = itertools.count(1), queue.Queue()
    tr._lines.put(json.dumps({"id": 1, "ok": True, "outputs": [], "usb_reset": True, "usb_resets": [RESET]}) + "\n")
    tr._lines.put(json.dumps({"id": 2, "ok": False, "stop": NO_ANSWER, "error": "still wedged", "usb_resets": [RESET]}) + "\n")
    assert tr.request("infer")["usb_resets"] == [RESET]
    with pytest.raises(BoardError) as e:
        tr.request("infer")
    assert e.value.detail["usb_resets"] == [RESET]
    assert tr.take_usb_resets() == [RESET, RESET] and tr.take_usb_resets() == []

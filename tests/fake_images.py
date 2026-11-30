"""D116a: the fake cameras' answer to the image scripts (IMAGE_INFO_SCRIPT, IMAGE_SCRIPT), shared by fake_n6.py and
fake_ae3.py. The scripts themselves run here, in CPython, with stand-ins for OpenMV's `ml` and `gc` (numpy arrays
for ulab's), and /remote read from the folder `mpremote mount` names: so the board script is executed, not matched.
The fake model: one input (1, 8, 8, 3) int8 (scale 1.0, zero point -128, as the trained nano's); two int8 outputs,
(1, 2, 2, 6) and (1, 1, 1, 6), made from the sha256 of the input bytes (`outputs_for`). Faults: image_flip (the board's
buffer differs from the file: a byte flipped after the read), image_reset_at (the board drops into its bootloader at
tile k, from 0), cut_lines (n execs whose every 7th output line is cut mid-line; with cut_all, every one)."""

import hashlib
import io
import json
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

INPUT, OUTPUTS = (1, 8, 8, 3), [(1, 2, 2, 6), (1, 1, 1, 6)]


def outputs_for(data: bytes) -> list:
    stream = hashlib.sha256(data).digest() + hashlib.sha256(data + b"1").digest()
    raw = np.frombuffer(stream, np.int8)
    return [raw[:24].reshape(OUTPUTS[0]).copy(), raw[24:30].reshape(OUTPUTS[1]).copy()]


class _Ulab:
    """Stands in for a ulab ndarray: shape, and flatten() whose items are Python numbers (ulab gives an int for an
    integer dtype; assumed here, not read in ulab's source: the first 1-image card shows it)."""

    def __init__(self, a):
        self.a, self.shape = a, a.shape

    def flatten(self):
        return [v.item() for v in self.a.ravel()]


class _Reset(Exception):
    pass


def _ml(s, seen):
    class Model:
        def __init__(self, path):
            self.path = path
            self.input_shape, self.input_dtype = (INPUT,), ("b",)
            self.input_scale, self.input_zero_point = (1.0,), (-128,)
            self.output_shape, self.output_dtype = tuple(OUTPUTS), ("b", "b")
            self.output_scale, self.output_zero_point = (0.5, 0.25), (0, -3)

        def predict(self, args, callback=None):
            buf = bytearray(int(np.prod(INPUT)))
            args[0](buf, INPUT, ord("b"))
            k = len(seen)
            seen.append(bytes(buf))
            if s.faults.get("image_reset_at") == k:
                raise _Reset()
            outs = [_Ulab(o) for o in outputs_for(bytes(buf))]
            return callback(self, args, outs) if callback else outs

    return types.SimpleNamespace(Model=Model)


def answer(s, args):
    """The exit code when `args` is an image script's mpremote call, else None."""
    code = args[-1] if args[-2:-1] == ["exec"] else ""
    if "m.input_zero_point" not in code and "mount" not in args:
        return None
    mount = Path(args[args.index("mount") + 1]) if "mount" in args else None
    seen, out = [], io.StringIO()

    def opener(path, mode="r"):
        if not (mount and path.startswith("/remote/")):
            raise OSError(2, "ENOENT", path)
        f = open(mount / path[len("/remote/"):], mode)
        if s.faults.get("image_flip"):
            data = bytearray(f.read())
            data[0] ^= 0xFF
            f = io.BytesIO(bytes(data))
        return f

    gc = types.SimpleNamespace(collect=lambda: None, mem_free=lambda: 3_000_000)
    names = {"ml": _ml(s, seen), "gc": gc}
    saved = {k: sys.modules.get(k) for k in names}
    sys.modules.update(names)
    try:
        with redirect_stdout(out):
            exec(compile(code, "<stdin>", "exec"), {"open": opener, "__name__": "__main__"})
    except _Reset:
        print(out.getvalue(), end="")
        s.put("mode", "dfu")
        print("Traceback (most recent call last):\nOSError: [Errno 5] Input/output error")
        return 1
    except Exception as e:                       # the board's own traceback
        print(out.getvalue(), end="")
        print(f"Traceback (most recent call last):\n{type(e).__name__}: {e}")
        return 1
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    text = out.getvalue()
    lines = text.split("\n")
    nv = [i for i, line in enumerate(lines) if line.startswith("NV:")]
    if nv and s.take("cut_lines"):               # lead 6, card 16: every 7th output line arrives cut mid-line
        for i in (nv if s.faults.get("cut_all") else nv[3::7]):
            lines[i] = lines[i][:len(lines[i]) // 2]
        text = "\n".join(lines)
    print(text, end="")
    runs = json.loads(s.get("image_runs", "[]"))
    s.put("image_runs", json.dumps(runs + [len(seen)]))
    s.put("image_tiles", json.dumps([hashlib.sha256(b).hexdigest() for b in seen]))
    return 0

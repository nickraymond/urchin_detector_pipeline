"""The bench agent (S7 bite 3, D81): runs ON the bench Pi, in its own folder, started by the laptop over ssh as
`python3 bench_agent.py <folder> [--runtime litert|fake]`. Plain Python 3 and its standard library; no import from
the app (it is copied alone). numpy and the runtime are imported only when a model is loaded.

Protocol: JSON lines. The laptop writes one request per line, {"id": n, "op": ..., ...}; the agent answers each
with one line, {"id": n, "ok": true, ...} or {"id": n, "ok": false, "stop": <stop rule>, "error": <words>}.
Ops: hello, info, load, time, reset, bye, install_status, install (D89); restore (n6); clock, power_start, power_stop
(the INA3221, S7 bite 7); infer (D116: one prepared tile in, the raw outputs back, both base64 in the JSON line). Model files are copied into <folder>/models/ by the laptop before
"load"; the agent only checks their sha256 (a mismatch is the "readback_differs" stop rule, D84).

Timing (D83): one seeded synthetic input at the model's input size; 2 warm-ups; time.perf_counter_ns() around
each invoke of the window; peak memory is the process's VmHWM. Threads are fixed per load and recorded. While a
window runs the agent writes {"id": n, "alive": true, "done": k} after the first inference that ends ALIVE_S
seconds or more after the last such line (D84: after each inference at the latest once 10 s have passed), so a slow model (300
inferences at a second each) is not taken for a board that stopped answering. `time` returns the fields every
Board.time returns (n, warmups, ms_mean, ms_min, ms_max, mem_before_load, mem_after_load, mem_after: free memory,
MemAvailable) plus vm_hwm.
The N6 (bite 4b, kind "n6"): found by asking it; load writes our ROMFS0 image with dfu-util alt 3 (no other alt is
ever written), reads it back, boots and lists /rom; restore does the same with the backup's partition; time runs
STAGES (one exec each) through mpremote. mpremote and dfu-util are the Pi's own (RESTORE.md); tests pass fake ones.
The AE3 (bite 5a, kind "ae3"): load copies one file of ours (nb_*.tflite) to /flash after the heap and space checks and
checks its size and sha256 on the board; time runs the same STAGES on it; remove takes it off again.
"""

import array
import base64
import fcntl
import glob
import hashlib
import json
import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"   # Lead call, lead 2: no ONNX Runtime telemetry to Microsoft (its Privacy.md)
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

VERSION = "1"
WARMUPS = 2
ALIVE_S = 5.0          # an "alive" line this often during a window: D84 asks at least every 10 s; 60 s is for silence
SEED = 0
NO_ANSWER, READBACK, LOAD_FAILED, NOT_LOADED, NOT_BUILT, LOW_MEMORY = (
    "no_answer", "readback_differs", "load_failed", "not_loaded", "not_built", "low_memory")
INSTALL_FAILED = "install_failed"
NO_ROOM = "no_room"            # S7 bite 6: the models do not fit in memory together (an answer, not a fault)
NOT_STOCK = "not_stock"        # D230: an N6 that is not positively the stock firmware: nothing is written to it
INPUT_DIFFERS = "input_differs"  # D83a / D116: the input the board got is not the one the laptop sent
MEM_FLOOR = 50 * 1024 * 1024   # D89: no load and no window when MemAvailable is under 50 MB


def file_name(name):
    """The file a model is copied to in <folder>/models/: its name with anything but letters, digits, '.', '_' and
    '-' replaced by '_' (the laptop uses the same rule; a name such as "fit/x/model.tflite" stays unique)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


class Stop(Exception):
    def __init__(self, stop, message, **extra):
        super().__init__(message)
        self.stop, self.extra = stop, extra        # extra goes back in the answer (an N6 load says "written")


def proc_kib(path, key):
    """A "<key>: <n> kB" line of a /proc file, in bytes; None where there is no /proc (the laptop)."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tile_input(np, tile, shape, dtype, quant=None):
    """D116: one prepared tile (H x W x 3 uint8 RGB, D90) as the model's input tensor: NHWC or NCHW as the input's
    shape says, raw 0-255 RGB as calibrated (D55), and for an integer input quantised by its own scale and zero point
    (q = round(x / scale) + zero point, clipped). The laptop's int8 reference (D116 part 2) calls this same function.
    numpy rounds halves to even where TFLite's own quantize rounds them away from zero (QE PR 203): harmless while
    board and laptop both use this function; with our nano (scale ~1, whole-number pixels) no value lies on a half."""
    shape, dtype = [int(v) for v in shape], np.dtype(dtype)
    h, w = tile.shape[:2]
    if len(shape) != 4 or tile.shape != (h, w, 3):
        raise Stop(LOAD_FAILED, f"a tile is H x W x 3 and the model's input 4 dimensions; got {list(tile.shape)} "
                                f"for input {shape}")
    if shape[1:] == [h, w, 3]:
        x = tile[None].astype(np.float32)
    elif shape[1:] == [3, h, w]:
        x = tile.transpose(2, 0, 1)[None].astype(np.float32)
    else:
        raise Stop(LOAD_FAILED, f"the tile is {h} x {w} x 3, the model's input is {shape}: prepared for another model")
    if dtype.kind in "iu":
        scale, zero = quant or (0.0, 0)
        if not scale:
            raise Stop(LOAD_FAILED, f"the model's {dtype.name} input has no quantisation scale")
        info = np.iinfo(dtype)
        return np.clip(np.round(x / float(scale)) + int(zero), info.min, info.max).astype(dtype)
    return x.astype(dtype)


def fake_outputs(raw):
    """The fake runtime's answer to a tile, with no numpy: 96 int8 values (shape 1 x 4 x 4 x 6) from the tile's
    sha256, so the same tile always gives the same output."""
    out, block = b"", hashlib.sha256(raw).digest()
    while len(out) < 96:
        out += block
        block = hashlib.sha256(block).digest()
    return [([1, 4, 4, 6], "int8", out[:96])]


class FakeRuntime:
    """No runtime and no numpy: invoke does nothing (or sleeps `ms`). For the laptop's tests of the protocol."""
    name = "fake"
    ms = 0.0

    def open(self, path, threads):
        return {"path": path}

    def invoke(self, model):
        if self.ms:
            time.sleep(self.ms / 1000)

    def describe(self, model):
        return {"input": None, "outputs": []}

    def infer(self, model, raw, hwc):
        return fake_outputs(raw)


class LiteRT:
    """LiteRT (ai-edge-litert, Apache-2.0; D85) on the 8-bit TFLite file S6 makes."""
    name = "litert"

    def open(self, path, threads):
        import numpy as np
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_path=path, num_threads=threads)
        it.allocate_tensors()
        inp = it.get_input_details()[0]
        rng = np.random.default_rng(SEED)
        dtype = np.dtype(inp["dtype"])
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            data = rng.integers(info.min, info.max, size=inp["shape"], endpoint=True, dtype=dtype)
        else:
            data = rng.uniform(0.0, 1.0, size=inp["shape"]).astype(dtype)
        it.set_tensor(inp["index"], data)
        return {"it": it, "inp": inp, "np": np, "data": data}

    def invoke(self, model):
        model["it"].invoke()

    def describe(self, model):
        np = model["np"]
        shape = lambda d: {"shape": [int(v) for v in d["shape"]], "dtype": np.dtype(d["dtype"]).name,   # noqa: E731
                           "quant": [float(d["quantization"][0]), int(d["quantization"][1])]}       # D116 part 2
        return {"input": shape(model["inp"]), "outputs": [shape(o) for o in model["it"].get_output_details()]}

    def infer(self, model, raw, hwc):
        """D116: the tile in, every output tensor out (in the interpreter's output order), then the seeded input put
        back, so a later window times the same input as before."""
        np, it, inp = model["np"], model["it"], model["inp"]
        tile = np.frombuffer(raw, np.uint8).reshape(hwc)
        it.set_tensor(inp["index"], tile_input(np, tile, inp["shape"], inp["dtype"], inp.get("quantization")))
        it.invoke()
        outs = [it.get_tensor(o["index"]).copy() for o in it.get_output_details()]
        it.set_tensor(inp["index"], model["data"])
        return [([int(v) for v in o.shape], o.dtype.name, o.tobytes()) for o in outs]

    def version(self):
        from importlib import metadata
        return "ai-edge-litert " + metadata.version("ai-edge-litert")


class OnnxRuntime:
    """ONNX Runtime (onnxruntime, MIT; D85), the second Pi candidate, on an 8-bit QDQ ONNX file; the CPU provider,
    `threads` intra-op threads and one inter-op thread, so the count is the card's."""
    name = "onnxruntime"
    DTYPES = {"tensor(float)": "float32", "tensor(uint8)": "uint8", "tensor(int8)": "int8", "tensor(float16)": "float16"}

    def open(self, path, threads):
        import numpy as np
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        if inp.type not in self.DTYPES:
            raise ValueError(f"input type {inp.type} is not one this agent makes data for")
        dtype = np.dtype(self.DTYPES[inp.type])
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]      # a free dimension: batch 1
        rng = np.random.default_rng(SEED)
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            data = rng.integers(info.min, info.max, size=shape, endpoint=True, dtype=dtype)
        else:
            data = rng.uniform(0.0, 255.0, size=shape).astype(dtype)   # 0-255, as to_qdq calibrates (D55)
        return {"sess": sess, "feed": {inp.name: data}, "inp": inp, "shape": shape, "dtype": dtype.name}

    def invoke(self, model):
        model["sess"].run(None, model["feed"])

    def infer(self, model, raw, hwc):
        import numpy as np
        tile = np.frombuffer(raw, np.uint8).reshape(hwc)
        x = tile_input(np, tile, model["shape"], model["dtype"])        # QDQ: a float input, 0-255 (D55)
        outs = [np.asarray(o) for o in model["sess"].run(None, {model["inp"].name: x})]
        return [([int(v) for v in o.shape], o.dtype.name, o.tobytes()) for o in outs]

    def describe(self, model):
        return {"input": {"shape": model["shape"], "dtype": model["dtype"]},
                "outputs": [{"shape": [d if isinstance(d, int) else None for d in o.shape], "dtype": self.DTYPES.get(o.type, o.type)}
                            for o in model["sess"].get_outputs()]}

    def version(self):
        import onnxruntime as ort
        return "onnxruntime " + ort.__version__


RUNTIMES = {"fake": FakeRuntime, "litert": LiteRT, "onnxruntime": OnnxRuntime}

# D89: a runtime's own environment inside the agent's folder, from a hash-pinned file the laptop copies next to the agent
INSTALLS = {"litert": {"venv": "venv-litert-2.2.0", "requirements": "requirements-litert-2.2.0.txt"},
            "onnxruntime": {"venv": "venv-onnxruntime-1.29.0", "requirements": "requirements-onnxruntime-1.29.0.txt"}}
SUFFIX_RUNTIME = {".tflite": "litert", ".onnx": "onnxruntime"}    # a Pi card's runtime follows its model files
PIP_ARGS = ["install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
            "--require-hashes", "--no-input", "-r"]
FAKE_INSTALL = False            # tests only (--fake-install): make the environment without venv or pip


def head_tail(text, keep):
    """The start and the end of a long output (QE 10, card 6: the board's first lines were cut when only the tail was
    kept): `keep` characters of each, with the cut said in between."""
    if len(text) <= 2 * keep:
        return text
    return f"{text[:keep]}\n… [{len(text) - 2 * keep} characters cut] …\n{text[-keep:]}"


def run_steps(argv, env, alive, cwd, limit_s=None, tail=1500, answered_quiet_s=None):
    """Run one command, writing an alive line every ALIVE_S seconds even while it prints nothing (pip is silent
    while it downloads; dfu-util while it writes); returns (exit code, the output's tail). After `limit_s` seconds
    the command is killed and the exit code is None. D140: with `answered_quiet_s`, a command whose output already
    holds a board answer (a MARK line that parses) and then prints nothing for that long is killed the same way (exit
    code None), so a stall after the answer costs seconds, not the whole limit."""
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd,
                          errors="replace") as p:
        out = []
        reader = threading.Thread(target=lambda: out.extend(p.stdout), daemon=True)
        reader.start()
        start = last = time.monotonic()
        seen, quiet_since = 0, time.monotonic()
        while p.poll() is None:
            time.sleep(0.05)
            if len(out) != seen:
                seen, quiet_since = len(out), time.monotonic()
            elif (answered_quiet_s is not None and time.monotonic() - quiet_since > answered_quiet_s
                  and board_json("".join(out)) is not None):
                p.kill()
                p.wait()
                reader.join(5)
                return None, head_tail("".join(out), tail)
            if limit_s is not None and time.monotonic() - start > limit_s:
                p.kill()
                p.wait()
                reader.join(5)
                return None, head_tail("".join(out), tail)
            if time.monotonic() - last >= ALIVE_S:
                alive(len(out))
                last = time.monotonic()
        reader.join(5)
        return p.returncode, head_tail("".join(out), tail)


# --- the N6 (S7 bite 4b; D82, D82a, D83): the mpremote and dfu-util command lines RESTORE.md uses ---------------
N6_DFU = "37c5:9206"           # the N6's bootloader: BOOTLOADER(0) FIRMWARE(1) FILESYSTEM(2) ROMFS0(3) (ml/README.md)
ROMFS_ALT = 3                  # the model area: the ONLY alt this agent ever writes (alt 0 is never written)
BOOT_ALT = 2                   # a read of FILESYSTEM with -R boots the firmware (ml/README.md :124)
PARTITION = 0x01800000         # OMV_ROMFS_PART0_LENGTH, 24 MiB (boards/OPENMV_N6/board_config.h)
RESTORE_FAILED = "restore_failed"
TOOL_S = 60.0                  # one mpremote call or dfu-util listing; longer is a fault
ANSWERED_QUIET_S = 5.0         # D140: a short question whose answer came and then 5 s of nothing has stalled
FLASH_S = 900.0                # one 24 MiB write or read over DFU
BACK_S = 60.0                  # the N6 answering again after a boot, or its bootloader after machine.bootloader()
SETTLE_S = 10.0                # QE 11, card 8: an N6 that reset itself shows its bootloader ~0.5 s later and may come back
                               # as its port ~2.7 s after the drop by itself; the end step waits this long before judging
N6_PORTS = "/dev/serial/by-id/*"
MARK = "NB:"                   # the line a board script prints its JSON on (JSON lines, never base64: hil_board.py)

ROM_SCRIPT = """
import os, json
r = {}
for n in sorted(os.listdir('/rom')):
    r[n] = os.stat('/rom/' + n)[6]
print('NB:' + json.dumps(r))
"""
INFO_SCRIPT = """
import os, sys, gc, json, omv
gc.collect()
vs = getattr(omv, 'version_string', None)
print('NB:' + json.dumps({'board_type': omv.board_type(), 'firmware': sys.version, 'machine': os.uname().machine,
                          'openmv': vs() if vs else None, 'mem_free': gc.mem_free()}))
"""
# D230: which firmware an N6 runs, asked before anything may be written to it. The "BM camera" firmware keeps its update
# loader, its firmware backup and its models in the model area our image replaces. Its USB name is the stock one's.
# "import bm" works only there; the stock values are those of OpenMV's release firmware_v5.0.1.zip, OPENMV_N6/firmware.bin
# (sha256 479c7a16...), the build the bench runs (read back byte-equal, 2026-12-08). The build's date is in it too,
# because a custom build made from the v5.0.1 tag gives the same version.
BM_LINE = re.compile(rb"^\s*(\[n6\]|n6:)", re.M)       # how that firmware's own lines start
LISTEN_S = 3.0                 # listened to before the first question; silence proves nothing
STOCK_N6 = {"board_type": "N6", "openmv": "5.0.1", "build": "v1.28.0-64 on 2026-09-05"}
STOCK_N6_VERSION = "OpenMV v5.0.1; MicroPython v1.28.0-64"
NO_BM = ("no module named 'bm'", "module not found")      # MicroPython's words, normal and terse
WHOSE_SCRIPT = """
import os, sys, json, omv
try:
    import bm
    b = 'yes'
except ImportError as e:
    b = str(e)
try:
    os.stat('/sdcard/bmcam')
    d = True
except OSError:
    d = False
vs = getattr(omv, 'version_string', None)
print('NB:' + json.dumps({'bm': b, 'bmcam': d, 'board_type': omv.board_type(), 'firmware': sys.version,
                          'build': os.uname()[3], 'openmv': vs() if vs else None}))
"""
BM_REFUSED = "This OpenMV N6 runs the BM camera firmware, so nothing was written to it."
UNKNOWN_REFUSED = "This OpenMV N6 does not run the stock OpenMV v5.0.1 firmware, so nothing was written to it."
SILENT_REFUSED = "This OpenMV N6 did not say which firmware it runs, so nothing was written to it."
TWO_REFUSED = "More than one OpenMV N6 is connected, so nothing was written. Unplug all but one."
BUSY_REFUSED = "Another program is using this OpenMV N6, so it was left alone."


def held_by_another(port):
    """True when another process has the port open (the ones this user may see; a port taken with TIOCEXCL also fails
    to open, which `heard` answers)."""
    real, me = os.path.realpath(port), str(os.getpid())
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if fd.split("/")[2] != me and os.readlink(fd) == real:
                return True
        except OSError:                            # it ended, or it is another user's
            continue
    return False


def heard(port, seconds):
    """What the port says by itself in `seconds`, or as soon as it says a line of the BM camera's. Nothing is sent: a
    terminal's echo is turned off first, so the board never gets its own words back. None when it cannot be opened."""
    try:
        fd = os.open(port, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    except OSError:
        return None
    try:
        if os.isatty(fd):
            import tty
            tty.setraw(fd)
        got, deadline = b"", time.monotonic() + seconds
        while time.monotonic() < deadline and not BM_LINE.search(got):
            try:
                more = os.read(fd, 4096)
            except BlockingIOError:
                more = b""
            except OSError:                        # the port dropped: the question after this says so
                break
            got += more
            if not more:
                time.sleep(0.05)
        return got
    finally:
        os.close(fd)


# D83 on a camera: free memory before and after the load, 2 warm-ups, ticks_us around each of N predicts, free memory
# after. D83a (Lead call, lead 2): the input is made on the board from seed 0 (nothing is written to the camera's
# /flash): every byte of the image's buffer from the LCG in `synthetic_bytes`, and the board sends the buffer's sha256,
# which the laptop compares with its own from the same generator.
LCG_A, LCG_C, LCG_M = 1103515245, 12345, 0x7FFFFFFF


def synthetic_bytes(w, h, c, seed=SEED):
    """The N6's input buffer (D83a): grayscale (1 byte a pixel) for one channel, else RGB565 (2 bytes a pixel)."""
    out, x = bytearray(w * h * (1 if c == 1 else 2)), seed
    for i in range(len(out)):
        x = (LCG_A * x + LCG_C) & LCG_M
        out[i] = (x >> 16) & 0xFF
    return bytes(out)


# The N6's timing in steps (Lead call, lead 2, after card 6: the one-exec script reset the board with no traceback).
# Each stage is its own `mpremote exec` and prints its marker, so the run log shows the last stage that answered.
# Stage 1 starts from a soft reset; stages 2-6 use mpremote's `resume` (no soft reset), so the board keeps their state.
# D83: free memory before and after the load; stage 5's predict is the first warm-up, stage 6 does the second and
# then times each of N predicts with ticks_us. D83a: the input buffer from the LCG in `synthetic_bytes`, its sha256 sent.
STAGES = [
    ("import", """
import gc, json, time, ml, image, hashlib, binascii
gc.collect()
nb_before = gc.mem_free()
print('NB:' + json.dumps({'stage': %(k)d, 'mem_before_load': nb_before}))
"""),
    ("ml.Model", """
m = ml.Model(%(path)r)
gc.collect()
nb_loaded = gc.mem_free()
print('NB:' + json.dumps({'stage': %(k)d, 'mem_after_load': nb_loaded}))
"""),
    ("input_shape", """
s = m.input_shape[0]
h, w, c = s[-3], s[-2], s[-1]
print('NB:' + json.dumps({'stage': %(k)d, 'input_shape': list(s)}))
"""),
    ("seeded image", """
img = image.Image(w, h, image.GRAYSCALE if c == 1 else image.RGB565)
b = img.bytearray()
x = %(seed)d
for i in range(len(b)):
    x = (%(a)d * x + %(c)d) & %(m)d
    b[i] = (x >> 16) & 0xff
sha = binascii.hexlify(hashlib.sha256(b).digest()).decode()
print('NB:' + json.dumps({'stage': %(k)d, 'input_sha256': sha, 'input_bytes': len(b)}))
"""),
    ("one predict", """
m.predict([img])
print('NB:' + json.dumps({'stage': %(k)d}))
"""),
    ("N windows", """
m.predict([img])
total = 0
lo = hi = None
for _ in range(%(n)d):
    t = time.ticks_us()
    m.predict([img])
    d = time.ticks_diff(time.ticks_us(), t)
    total += d
    lo = d if lo is None or d < lo else lo
    hi = d if hi is None or d > hi else hi
gc.collect()
print('NB:' + json.dumps({'stage': %(k)d, 'us_total': total, 'us_min': lo, 'us_max': hi, 'mem_after': gc.mem_free()}))
"""),
]
# Lead 6 (after QE 13's card 40 checks): "each inference kept" swaps the last stage for this one. Each inference's
# time goes in a list made before the loop ([0] * n: small ints, no allocation per inference); the list is printed
# with the totals. Its overhead is measured on a rig card before its numbers are compared (a diagnostic until then).
EACH_STAGE = ("N windows, each inference kept", """
m.predict([img])
total = 0
lo = hi = None
us = [0] * %(n)d
j = 0
for _ in range(%(n)d):
    t = time.ticks_us()
    m.predict([img])
    d = time.ticks_diff(time.ticks_us(), t)
    us[j] = d
    j += 1
    total += d
    lo = d if lo is None or d < lo else lo
    hi = d if hi is None or d > hi else hi
gc.collect()
print('NB:' + json.dumps({'stage': %(k)d, 'us_total': total, 'us_min': lo, 'us_max': hi, 'mem_after': gc.mem_free(),
                          'us_each': us}))
""")
# Lead call D83c (lead 2): an N6 card's "csi first" adds this stage between the imports and ml.Model, as the earlier
# work's ml/deploy_probe.py did (its csi0 lines). The snapshot is only taken; the input stays the seeded image (D83a).
CSI_STAGES = [("csi start", """
import csi
csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.QVGA)
time.sleep_ms(400)
print('NB:' + json.dumps({'stage': %(k)d}))
"""), ("csi snapshot", """
csi0.snapshot()
print('NB:' + json.dumps({'stage': %(k)d}))
""")]                  # two stages, so a reset while the camera starts is told apart from one at the snapshot (QE 11)
BOARD_RESET, SCRIPT_FAILED = "board_reset", "script_failed"

# S7 bite 6b: several models on one camera, each card window in ONE exec of three stages (D83e), the plain script's
# statements otherwise. A MemoryError while loading is the answer `no_room` (printed, not raised), never a fault.
# The seeded image (D83a) and the timing loop are STAGES' own lines, per model.
_IMAGE = """
    s = m.input_shape[0]
    h, w, c = s[-3], s[-2], s[-1]
    img = image.Image(w, h, image.GRAYSCALE if c == 1 else image.RGB565)
    b = img.bytearray()
    x = %(seed)d
    for i in range(len(b)):
        x = (%(a)d * x + %(c)d) & %(m)d
        b[i] = (x >> 16) & 0xff
    one = {'input_shape': list(s), 'input_bytes': len(b),
           'input_sha256': binascii.hexlify(hashlib.sha256(b).digest()).decode()}
"""
_WINDOW = """
    m.predict([img])
    m.predict([img])
    total = 0
    lo = hi = None
    for _ in range(%(n)d):
        t = time.ticks_us()
        m.predict([img])
        d = time.ticks_diff(time.ticks_us(), t)
        total += d
        lo = d if lo is None or d < lo else lo
        hi = d if hi is None or d > hi else hi
    one.update({'us_total': total, 'us_min': lo, 'us_max': hi})
"""
# D116a (Lead call, lead 6): real images on a camera. Read at OpenMV's modules/py_ml.c and ml-core/ml/model.py, commit
# a83bc776 (v5.0.0-58; the N6 runs stock v5.0.1, the AE3 its own build: not read). predict() on an Image normalises it
# (RGB565, 0-1) and on an ndarray truncates instead of rounding; on a callable it lets the script write the input
# tensor's bytes itself: the laptop's `tile_input` bytes go in unchanged. With `callback=` the outputs come raw (int8
# over the model's own buffer, no copy): they are read by iterating (`ndarray.tobytes()` + base64 hard-faulted the stock
# N6 v5.0.0, ADIN_SPI_OpenMV pi/hil/hil_board.py) and printed as JSON chunks. The tiles are read from /remote, the Pi's
# RAM tile folder mounted by `mpremote mount` (ADIN_SPI_OpenMV bench/ae3_npu_bench.py, last changed in ed2e1e6, header
# lines 8 and 10: "Benches against the stored reef reference scene, mounted from the host:" and "mpremote connect <dev>
# mount bench/assets/ref_scene run bench/ae3_npu_bench.py"): nothing is written on the camera. One exec per image (D83f), every
# tile in turn; the board compares each tile's sha256 with the laptop's before its predict and stops at a mismatch.
IMAGE_INFO_SCRIPT = """
import json, ml, gc
m = ml.Model(%(path)r)
gc.collect()
print('NB:' + json.dumps({'input_shape': [list(s) for s in m.input_shape], 'input_dtype': list(m.input_dtype),
                          'input_scale': list(m.input_scale), 'input_zero_point': list(m.input_zero_point),
                          'output_shape': [list(s) for s in m.output_shape], 'output_dtype': list(m.output_dtype),
                          'output_scale': list(m.output_scale), 'output_zero_point': list(m.output_zero_point),
                          'mem_free': gc.mem_free()}))
"""
# Lead 6 (unit 1, card 16 on :8023): over the AE3's serial link 96 of about 1,730 output lines arrived cut mid-line
# while the exec ended with exit 0. So each line is short and fixed in size (IMAGE_CHUNK values), says which tile,
# output and chunk it is, and carries the first 8 hex of its payload's sha256; the agent re-runs, in a new exec over the
# same mounted tiles, only the tiles whose chunks are missing or bad, printing only those chunks (IMAGE_RETRIES times
# at most). Same on the N6. Still no `tobytes` + base64 (it faulted the stock N6).
IMAGE_SCRIPT = """
import gc, json, ml, hashlib, binascii
m = ml.Model(%(path)r)
gc.collect()
buf = bytearray(%(nbytes)d)
print('NB:' + json.dumps({'stage': 1, 'mem_after_load': gc.mem_free()}))
def fill(b, shape, dtype):
    b[:] = buf
C = %(chunk)d
def raw(model, inputs, outputs):
    for i, o in enumerate(outputs):
        f = o.flatten()
        for j in range(0, len(f), C):
            if only is not None and [i, j // C] not in only:
                continue
            p = json.dumps([v for v in f[j:j + C]])
            h = binascii.hexlify(hashlib.sha256(p.encode()).digest()).decode()[:8]
            print('NV:%%d,%%d,%%d,%%s,%%s' %% (k, i, j // C, h, p))
want = %(want)r
ok = True
for k, only in %(todo)r:
    with open('%(base)s/%%d.bin' %% k, 'rb') as fh:
        got = fh.readinto(buf)
    sha = binascii.hexlify(hashlib.sha256(buf).digest()).decode()
    if sha != want[k]:
        print('NX:' + json.dumps({'t': k, 'bytes': got, 'sha256': sha}))
        ok = False
        break
    m.predict([fill], callback=raw)
    gc.collect()
if ok:
    print('NB:' + json.dumps({'stage': 2, 'mem_after': gc.mem_free()}))
"""
IMAGE_CHUNK = 48                 # values per printed line (about 200 characters)
IMAGE_RETRIES = 2                # new execs for missing or bad lines, at most
TILES_DIR = re.compile(r"^urchin_tiles_[A-Za-z0-9_-]{1,80}$")    # the run's tile folder in RAM (lead 6)
RAM_ROOT = ""                    # tests only (--ram-root): where the RAM folder is made
IMAGE_TILE_S = 30.0              # per tile in an image's exec (a 256 px int8 tile read over the mount, one predict, its
                                 # outputs printed): a guess until the first 1-image card measures it
OMV_DTYPES = {"b": ("b", "int8"), "B": ("B", "uint8"), "h": ("h", "int16"), "H": ("H", "uint16"), "f": ("f", "float32")}


# Lead 6 (AE3 cards 36b and 36d on unit 1): a load that does not fit the AE3's heap can also end in ml.Model's own
# "ValueError: Failed to allocate tensors" (ml/model.py, line 36, on the board). That is no room as MemoryError is;
# any other ValueError stays a fault (re-raised, so the stage does not answer).
NO_ROOM_WORDS = "Failed to allocate tensors"
TOGETHER_STAGES = [STAGES[0], ("load together", """
paths = %(paths)r
ms = []
no_room = None
try:
    for p in paths:
        ms.append(ml.Model(p))
        gc.collect()
except (MemoryError, ValueError) as e:
    if isinstance(e, ValueError) and %(no_room_words)r not in str(e):
        raise
    no_room = str(len(ms)) + ' of ' + str(len(paths)) + ' loaded, then ' + type(e).__name__ + ': ' + str(e)
    ms = []
gc.collect()
print('NB:' + json.dumps({'stage': %(k)d, 'mem_after_load': gc.mem_free(), 'no_room': no_room}))
"""), ("time each, all loaded", """
out = []
low = gc.mem_free()
for m in ms:""" + _IMAGE + _WINDOW + """
    out.append(one)
    low = min(low, gc.mem_free())
    img = b = None
    gc.collect()
print('NB:' + json.dumps({'stage': %(k)d, 'models': out, 'mem_after': low}))
""")]
# Lead 6 (card 43b, QE 13's run check): stage 2 no longer loads each model and makes its input before the timed
# sequence (43b: that pre-pass held 608,256 B of inputs over three loads, then the first model's load in stage 3 failed
# "Failed to allocate tensors", where 43a's 477,184 B did not). Nothing is loaded before stage 3, which loads a model,
# then makes its input, runs it and frees both, one model at a time. The sequence is its own request, so its own
# `mpremote exec`, which soft-resets the board first: after a failed "together" it starts on a fresh heap.
SEQUENCE_STAGES = [STAGES[0], ("the paths, nothing loaded before the sequence", """
paths = %(paths)r
no_room = None
print('NB:' + json.dumps({'stage': %(k)d, 'inputs': [], 'no_room': no_room}))
"""), ("load, run and unload each, timed as a whole", """
steps = []
low = gc.mem_free()
aside = 0
t_all = time.ticks_us()
for k in range(len(paths) if no_room is None else 0):
    t0 = time.ticks_us()
    try:
        m = ml.Model(paths[k])
    except (MemoryError, ValueError) as e:
        if isinstance(e, ValueError) and %(no_room_words)r not in str(e):
            raise
        m = None
        if k == 0:
            no_room = 'even one alone does not load (0 of ' + str(len(paths)) + ' did): ' + str(e)
        else:
            no_room = str(k) + ' of ' + str(len(paths)) + ' ran, then ' + paths[k] + ' did not load after them: ' + str(e)
        break
    load_us = time.ticks_diff(time.ticks_us(), t0)
    t1 = time.ticks_us()""" + _IMAGE + """
    aside += time.ticks_diff(time.ticks_us(), t1)
    low = min(low, gc.mem_free())""" + _WINDOW + """
    low = min(low, gc.mem_free())
    t1 = time.ticks_us()
    img = b = None
    gc.collect()
    aside += time.ticks_diff(time.ticks_us(), t1)
    t0 = time.ticks_us()
    m = None
    gc.collect()
    one.update({'load_us': load_us, 'unload_us': time.ticks_diff(time.ticks_us(), t0)})
    steps.append(one)
us_all = time.ticks_diff(time.ticks_us(), t_all) - aside
print('NB:' + json.dumps({'stage': %(k)d, 'steps': steps, 'us_all': us_all, 'mem_low': low, 'no_room': no_room}))
""")]

# QE 14 (PR 208 nit; D108): when a later model of the sequence does not load after the others, it is asked alone in a
# fresh exec (soft reset first): failing there too, it is "even one alone does not load" (the answer one kind only), as
# stage 2's pre-pass used to show; loading there, the sequence's failure stays "did not load after them".
ALONE_STAGES = [STAGES[0], ("load alone", """
alone = None
try:
    m = ml.Model(%(path)r)
except (MemoryError, ValueError) as e:
    if isinstance(e, ValueError) and %(no_room_words)r not in str(e):
        raise
    alone = str(e)
m = None
gc.collect()
print('NB:' + json.dumps({'stage': %(k)d, 'alone': alone}))
""")]
AFTER_THEM = re.compile(r"^\d+ of \d+ ran, then (\S+) did not load after them: ")


def board_json(out):
    """The JSON a board script printed after MARK, or None."""
    for line in reversed(out.splitlines()):
        if line.startswith(MARK):
            try:
                return json.loads(line[len(MARK):])
            except ValueError:
                return None
    return None


def sha256_head(path, n):
    """sha256 of the first n bytes of a file (a read-back runs to the partition's end and beyond)."""
    h, left = hashlib.sha256(), n
    with open(path, "rb") as f:
        while left > 0:
            block = f.read(min(1 << 20, left))
            if not block:
                break
            h.update(block)
            left -= len(block)
    return h.hexdigest(), n - left


BY_ID = re.compile(r"usb-[^\s\"'/]*?-if\d\d")      # a /dev/serial/by-id name: it holds the board's USB serial


def mask_ports(text):
    """QE 10 (PR 129 nit), QE 11 (card 10): no by-id port name in agent.log, an answer or run.json, as it carries the
    board's serial. It reads <N6 port>, <AE3 port> or <by-id port>."""
    def name(m):
        n = m.group(0)
        return "<N6 port>" if "Pyboard" in n else "<AE3 port>" if "OpenMV_Camera" in n else "<by-id port>"
    return BY_ID.sub(name, text)


# --- D126 (Lead call, Build 2 lead 8): a wedged USB CDC data path is cleared by a reset of that board's USB device ---
# Rig test 6, cards 58-60: after a session ends the board's MCU keeps running but its CDC data path stops answering
# (mpremote prints b'' and "could not enter raw repl"); a USB port reset (no power loss) brings it back at once.
USBDEVFS_RESET = 0x5514        # _IO('U', 20), linux/usbdevice_fs.h (as nereus-camera-test-rig's scripts/board_probe.py,
#                                which measured it 5 of 5 on a healthy AE3, no root with the plugdev udev rule)
REENUM_S = 15.0                # the board's port back after the reset (board_probe.py waits 15 s; it took ~1.1 s)
RESET_SETTLE_S = (1.0, 0.5)    # before looking for the port (the old link may not have dropped yet), and after it is back
#                                (cdc_acm binding; board_probe.py's 0.3 s polls + 0.5 s)
WEDGE = "could not enter raw repl"


def wedged(out):
    """The CDC wedge's signature in mpremote's output: a line b'' (no byte came back) and "could not enter raw repl"."""
    return WEDGE in out and any(line.strip() == "b''" for line in out.splitlines())


class UsbLayer:
    """The Pi's USB for D126 (Linux sysfs and usbdevfs; the tests pass a fake). Only the one device behind a board's own
    serial port is ever looked up or reset: never a hub, never another device, never power. `root` is "" on the Pi
    (tests point it at a folder standing for /sys)."""

    def __init__(self, root=""):
        self.root = root

    def device(self, port):
        """The USB device behind `port` (a /dev/serial/by-id link): {"sys", "bus", "dev", "node"}, or None when the port
        is not there (the board is not enumerated)."""
        if not os.path.exists(port):
            return None
        tty = os.path.basename(os.path.realpath(port))
        iface = os.path.realpath(f"{self.root}/sys/class/tty/{tty}/device")      # .../3-1:1.0, the board's CDC interface
        dev = os.path.dirname(iface)                                    # .../3-1, the board's USB device
        try:
            with open(os.path.join(dev, "busnum")) as f:
                bus = int(f.read())
            with open(os.path.join(dev, "devnum")) as f:
                num = int(f.read())
        except (OSError, ValueError):
            return None
        return {"sys": os.path.basename(dev), "bus": bus, "dev": num, "node": "/dev/bus/usb/%03d/%03d" % (bus, num)}

    def reset(self, node):
        """USBDEVFS_RESET on one device node (needs write access to it: the plugdev udev rule, no sudo)."""
        fd = os.open(node, os.O_WRONLY)
        try:
            fcntl.ioctl(fd, USBDEVFS_RESET, 0)
        finally:
            os.close(fd)


USB = UsbLayer()


N6_PORT_NAME = "Pyboard"       # RESTORE.md: the N6's /dev/serial/by-id name holds Pyboard, the AE3's OpenMV_OpenMV_Camera


class N6:
    """The N6 on the Pi's USB. Found by asking it (omv.board_type(), D81), and only ports whose name holds Pyboard
    are ever asked: the AE3's port is never touched on this route (QE PR 123: one operation at a time on the AE3).
    Every dfu-util call names the N6's bootloader by its serial (-S), the one recorded with the backup, and refuses
    when more than one 37c5:9206 device is present (QE PR 123)."""
    NAME, PORT_NAME = "N6", None             # PORT_NAME None: N6_PORT_NAME (a module name the tests patch)
    DFU_ID, ROMFS_ALT, BOOT_ALT, PREFIX = N6_DFU, ROMFS_ALT, BOOT_ALT, "n6"    # S7 bite 5b: the AE3 has its own
    may_write = False    # D230: True only once an N6 said it runs the stock firmware and we then sent it to its bootloader

    def __init__(self, folder, mpremote, dfu_util, ports_glob, alive):
        self.folder, self.mpremote, self.dfu_util, self.ports_glob = folder, mpremote, dfu_util, ports_glob
        self.alive, self.port, self.serial = alive, None, None
        self.no_go, self.whose = None, None      # D230: why this N6 is left alone; what WHOSE_SCRIPT answered
        self.usb_resets = []                     # D126: this step's resets, taken into its answer by serve()

    def waiting(self, last):
        """One second of a wait for the bootloader or the boot, with an alive line every ALIVE_S seconds (QE PR 123:
        the laptop's 60 s of silence must not end a wait that is up to 60 s long itself)."""
        time.sleep(1)
        if time.monotonic() - last >= ALIVE_S:
            self.alive(0)
            return time.monotonic()
        return last

    def masked(self, text):
        """No board serial in agent.log or in an answer (QE PR 126 nit 1: the run folder must not carry the unit's
        serial either): ours reads <n6_dfu_serial>, any other only by its last 4 digits."""
        if self.serial:
            text = text.replace(self.serial, f"<{self.PREFIX}_dfu_serial>")
        return mask_ports(re.sub(r'serial="([^"<]*)"', lambda m: f'serial="…{m.group(1)[-4:]}"', text))

    def run(self, argv, limit_s, tail=1500, answered_quiet_s=None):
        """One tool call; its command line, exit code and output go to stderr, which is the run's agent.log (QE 10:
        dfu-util's own words must be kept). D126: an mpremote call that finds the board's CDC path wedged (b'', "could
        not enter raw repl") while its port is still there resets that board's USB device once and runs the call once
        more; a second wedge stops."""
        rc, out = self.call(argv, limit_s, tail, answered_quiet_s)
        mp = bool(argv) and argv[0] == self.mpremote and "connect" in argv
        if mp and rc is None and "exec" in argv and board_json(out) is not None:
            # D140 (the Pi 5 station, 2026-12-08: about every second mpremote session to the N6 and the AE3 printed its
            # answer and then never ended; the first session after a USB reset always ended): the answer is kept, and
            # the board's USB device is reset so the next session starts clean
            port = argv[argv.index("connect") + 1]
            if self.usb_reset(port, why="its exec printed its answer, then did not end (D140)"):
                return 0, out
            return rc, out
        if mp and rc is None and board_json(out) is None and os.path.exists(argv[argv.index("connect") + 1]):
            # D140: a session that stalled before any answer, with the port still there: one USB reset, one more try
            port = argv[argv.index("connect") + 1]
            if self.usb_reset(port, why="its session stalled with no answer (D140)"):
                return self.call(argv, limit_s, tail, answered_quiet_s)
            return rc, out
        if mp and wedged(out):
            port = argv[argv.index("connect") + 1]
            if self.usb_reset(port):
                rc, out = self.call(argv, limit_s, tail)
                if wedged(out):
                    raise Stop(NO_ANSWER, f"the {self.NAME} still does not answer after one USB reset of its device "
                                          f"(D126): its USB data path is wedged and the reset did not clear it. "
                                          f"Nothing more is sent to it. Recovery: power-cycle the {self.NAME} (a "
                                          "reviewed card), then run the card again as a new card", usb_reset=True)
        return rc, out

    def usb_reset(self, port, why="read b'' (USB data path wedged)"):
        """D126: reset the USB device behind `port` (this board only), log board, port, device and time, and wait for
        the port to come back. False when the port is gone (not enumerated: nothing is reset; the caller judges)."""
        dev = USB.device(port)
        if dev is None:
            return False
        sys.stderr.write(self.masked(f"[{time.strftime('%H:%M:%S')}] D126: the {self.NAME} on {port} {why}: USB reset "
                                     f"of its device {dev['sys']} ({dev['node']}) only\n"))
        sys.stderr.flush()
        try:
            USB.reset(dev["node"])
        except OSError as e:
            raise Stop(NO_ANSWER, f"the {self.NAME}'s USB data path is wedged (b''), and the USB reset of its device "
                                  f"{dev['node']} was refused: {e}. Nothing was reset. Recovery: the agent's user needs "
                                  "write access to the board's USB node (the plugdev udev rule for 37c5 devices; a "
                                  f"write under /etc, so a reviewed card), or power-cycle the {self.NAME} (a reviewed "
                                  "card)", usb_reset=False) from None
        time.sleep(RESET_SETTLE_S[0])
        deadline, last = time.monotonic() + REENUM_S, time.monotonic()
        while not os.path.exists(port):
            if time.monotonic() >= deadline:
                raise Stop(NO_ANSWER, f"the {self.NAME}'s port did not come back within {REENUM_S:g} s of the USB reset "
                                      f"of its device {dev['node']} (D126). Recovery: power-cycle the {self.NAME} (a "
                                      "reviewed card)", usb_reset=True)
            last = self.waiting(last)
        time.sleep(RESET_SETTLE_S[1])
        self.usb_resets.append({"board": self.NAME, "device": dev["sys"], "at": time.strftime("%H:%M:%S")})
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] D126: the {self.NAME}'s port is back; the step runs once more\n")
        sys.stderr.flush()
        return True

    def call(self, argv, limit_s, tail=1500, answered_quiet_s=None):
        started, t0 = time.strftime("%H:%M:%S"), time.monotonic()
        rc, out = run_steps(argv, None, self.alive, self.folder, limit_s, tail, answered_quiet_s)
        shown = [a if len(a) < 200 else a[:60] + f"… ({len(a)} chars)" for a in argv]     # scripts are long
        took = time.monotonic() - t0               # the probe (builder 5): the end time alone misled a reading
        sys.stderr.write(self.masked(f"[{time.strftime('%H:%M:%S')}] $ {' '.join(shown)}\nexit {rc} ({took:.2f} s; "
                                     f"started {started})\n{out.rstrip()}\n"))
        sys.stderr.flush()
        return rc, out

    def exec(self, port, code, limit_s=TOOL_S):
        """A short question (find, info, listings): D140 ends it ANSWERED_QUIET_S after its answer if it does not end."""
        return self.run([self.mpremote, "connect", port, "exec", code], limit_s, answered_quiet_s=ANSWERED_QUIET_S)

    def asks_n6(self, port):
        code, out = self.exec(port, "import omv; print('NB:' + omv.board_type())", 15)
        return code == 0 and (MARK + self.NAME) in out

    def listen(self, port):
        """D230: before the first question to a port, since a question stops the camera program running there."""
        if held_by_another(port) or (words := heard(port, LISTEN_S)) is None:
            self.no_go = Stop(NO_ANSWER, BUSY_REFUSED, written=False)
        elif BM_LINE.search(words):
            self.no_go = Stop(NOT_STOCK, BM_REFUSED, written=False)
        if self.no_go:
            raise self.no_go

    def ports(self):
        port_name = self.PORT_NAME or N6_PORT_NAME
        return sorted(p for p in glob.glob(self.ports_glob) if port_name in os.path.basename(p))

    def only_one(self):
        """D230: the board that answers must be the board that is written to, so one N6 at a time, running or in its
        bootloader -> True when it is in its bootloader."""
        waiting = self.in_dfu()
        if len(self.ports()) + waiting > 1:
            raise Stop(NOT_STOCK, TWO_REFUSED, written=False)
        return waiting

    def restart(self, port):
        """D230: a refused board is reset, so its own program, which our question stopped, runs again. Nothing is asked
        of it afterwards; its port is waited for only so that what comes next finds it."""
        self.run([self.mpremote, "connect", port, "reset"], TOOL_S)
        time.sleep(RESET_SETTLE_S[0])
        deadline = time.monotonic() + REENUM_S
        while not os.path.exists(port) and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(RESET_SETTLE_S[1])

    def ask_whose(self):
        """D230: which firmware this N6 runs -> "" (the stock build) or why nothing may be written to it. The BM camera's,
        or one that does not say, is a Stop: it is restarted and not touched any more."""
        if self.no_go:
            raise self.no_go
        if self.whose is None:
            port = self.find()
            rc, out = self.exec(port, WHOSE_SCRIPT)
            got = board_json(out)
            bm = got.get("bm") if rc == 0 and isinstance(got, dict) else None
            if bm not in NO_BM or got.get("bmcam"):               # bmcam, an extra sign: their folder on the card
                theirs = bm == "yes" or bm in NO_BM
                self.no_go = Stop(NOT_STOCK, BM_REFUSED if theirs else SILENT_REFUSED, written=False)
                self.restart(port)
                raise self.no_go
            self.whose = got
        got = self.whose
        same = ({**got, "openmv": str(got.get("openmv")).lstrip("vV")}.items() >= STOCK_N6.items()
                and str(got.get("firmware")).endswith(STOCK_N6_VERSION))
        return "" if same else UNKNOWN_REFUSED

    def only_stock(self):
        """D230: called before every write. Goes on only for an N6 that is positively the stock build, and the only one
        there; one in its bootloader is booted first (a read, no write), so it can be asked. `enter_dfu` then allows the
        write. Once that is done the pinned serial is known to be this board's, and -S keeps every write to it."""
        if self.may_write:
            return
        if self.only_one():
            self.boot()
            if self.only_one():                    # it is still, or again, in its bootloader: nobody was asked
                raise Stop(NOT_STOCK, SILENT_REFUSED, written=False)
        why = self.ask_whose()
        if why:
            self.restart(self.port)
            raise Stop(NOT_STOCK, why, written=False)

    def find(self):
        if self.no_go:
            raise self.no_go
        if self.port:                              # once found, only the board's own port is asked (never the other's)
            if os.path.exists(self.port) and self.asks_n6(self.port):
                return self.port
            raise Stop(NO_ANSWER, f"the {self.NAME} does not answer on {os.path.basename(self.port)}")
        port_name, ports = self.PORT_NAME or N6_PORT_NAME, self.ports()
        for p in ports:
            self.listen(p)
            if self.asks_n6(p):
                self.port = p
                return p
        raise Stop(NO_ANSWER, f"no {self.NAME} answered on the Pi's USB (asked {len(ports)} {port_name} port(s): "
                              f"{', '.join(os.path.basename(p) for p in ports) or 'none'}). {self.lost_hint()}")

    def lost_hint(self):
        return "It may be in its bootloader: a restore-only card writes the backup and boots it"

    def script(self, code, limit_s=TOOL_S):
        rc, out = self.exec(self.find(), code, limit_s)
        found = board_json(out)
        if rc is None:
            raise Stop(NO_ANSWER, f"the {self.NAME} did not finish its script in {limit_s:g} s: {out.strip()[-400:]}")
        if rc != 0 or found is None:
            raise Stop(LOAD_FAILED, f"the {self.NAME}'s script failed (exit {rc}): {out.strip()[-600:]}")
        return found

    def rom(self):
        return self.script(ROM_SCRIPT)

    def stage(self, k, name, code, limit_s, resume, port, names):
        """Stage k of the timing (STAGES): its own exec on `port`, found once before stage 1; nothing else is sent to
        the board between stages (QE PR 130: any exec without `resume`, find()'s own question included, soft-resets
        it and wipes what the stages before defined). Its marker must come back. A failure is named by the last
        stage that answered: board_reset when the N6 then shows its bootloader or its port is gone (card 6),
        no_answer on a timeout, else script_failed with the board's own words."""
        argv = [self.mpremote, "connect", port, *(["resume"] if resume else []), "exec", code]
        rc, out = self.run(argv, limit_s, tail=3000)
        found = board_json(out)
        if rc == 0 and found is not None and found.get("stage") == k:
            return {key: v for key, v in found.items() if key != "stage"}
        last = f"stage {k - 1} ({names[k - 2]})" if k > 1 else "none"
        where = f"stage {k} ({name}) did not answer; the last stage that answered: {last}"
        extra = {"stage_failed": k, "stage_name": name, "last_stage": k - 1}
        if found is not None and found.get("stage") == k:      # QE 11, card 10: it printed its marker, then hung
            extra["printed"] = True
            where = (f"stage {k} ({name}) printed its marker ({json.dumps(found)}) but its exec did not end"
                     f"{'' if rc is None else f' cleanly (exit {rc})'}; the last stage that ended: {last}")
        if rc is None:
            raise Stop(NO_ANSWER, f"{where}: no end within {limit_s:g} s. {out.strip()[-400:]}", **extra)
        gone = not os.path.exists(port)
        try:
            in_dfu = self.in_dfu()
        except Stop:
            in_dfu = True                            # a bootloader is there, whoever's: the board is not running
        if gone or in_dfu:
            raise Stop(BOARD_RESET, f"{where}: the {self.NAME} reset itself ({'its port dropped' if gone else 'it'}"
                                    f"{' and it is in its bootloader' if in_dfu else ''}). Board output: "
                                    f"{out.strip()[-600:]}", **extra)
        raise Stop(SCRIPT_FAILED, f"{where}: the board's own words: {out.strip()[-800:]}", **extra)

    def one_exec(self, stages, limit_s, port, reset_end=False):
        """Lead call (lead 2, 2026-11-28, the hang probe): every stage in ONE exec, as the earlier work's deploy_probe.py
        ran (one session; no reconnect between stages). Each stage still prints its marker, so a failure is named by the
        last marker that came; one that printed every marker and did not end says so (`printed`)."""
        rc, out = self.run([self.mpremote, "connect", port, "exec", "\n".join(code for _, code in stages)], limit_s,
                           tail=6000)
        got, seen = {}, 0
        for line in out.splitlines():
            if not line.startswith(MARK):
                continue
            try:
                found = json.loads(line[len(MARK):])
            except ValueError:
                continue
            if isinstance(found, dict) and found.get("stage") == seen + 1:
                seen += 1
                got.update({key: v for key, v in found.items() if key != "stage"})
        names = [name for name, _ in stages]
        if seen == len(stages) and (rc == 0 or reset_end):
            return got                  # reset_end (Q3): the last stage resets the board, so the exec ends with an error
        words = out.strip()[-600:]
        if seen == len(stages):                     # every marker came, then the exec did not end
            raise Stop(NO_ANSWER if rc is None else SCRIPT_FAILED,
                       f"one exec: every stage printed its marker (the last: {seen}, {names[-1]}) but the exec did not "
                       f"end{'' if rc is None else f' cleanly (exit {rc})'}: {words}", stage_failed=seen,
                       stage_name=names[-1], last_stage=seen - 1, printed=True, one_exec=True)
        k = seen + 1
        where = (f"one exec: stage {k} ({names[k - 1]}) did not answer; the last stage that answered: "
                 f"{f'stage {seen} ({names[seen - 1]})' if seen else 'none'}")
        extra = {"stage_failed": k, "stage_name": names[k - 1], "last_stage": seen, "one_exec": True}
        if rc is None:
            raise Stop(NO_ANSWER, f"{where}: no end within {limit_s:g} s. {words}", **extra)
        gone = not os.path.exists(port)
        try:
            in_dfu = self.in_dfu()
        except Stop:
            in_dfu = True
        if gone or in_dfu:
            raise Stop(BOARD_RESET, f"{where}: the {self.NAME} reset itself. Board output: {words}", **extra)
        raise Stop(SCRIPT_FAILED, f"{where}: the board's own words: {words}", **extra)

    def dfu(self, *args):
        """A dfu-util command line for the pinned board only."""
        if not self.serial:
            raise Stop(LOAD_FAILED, f"no DFU serial was given for the {self.NAME}: nothing is written to an unpinned "
                                    "device")
        return [self.dfu_util, "-d", self.DFU_ID, "-S", self.serial, *args]

    def in_dfu(self):
        """True when exactly one bootloader of this kind is present, it is ours (its serial) and its ROMFS alt is
        named ROMFS0 (the N6: 37c5:9206, alt 3; the AE3: 37c5:96e3, alt 6)."""
        return self.pinned_dfu()

    def refused(self, out):
        """QE 13's card 37a check: dfu-util saw the bootloader but the OS refused it to the agent's user
        (`Cannot open DFU device 37c5:9206 found on devnum 8 (LIBUSB_ERROR_ACCESS)`). That is said as it is, at the
        first refusal, never as "did not appear"."""
        line = next((l.strip() for l in out.splitlines() if "LIBUSB_ERROR_ACCESS" in l), None)
        if line:
            raise Stop(NO_ANSWER, f"the {self.NAME}'s bootloader ({self.DFU_ID}) is on the USB, but dfu-util was "
                                  f"refused access to it: {line}. dfu-util wrote nothing in this step. Recovery: the Pi "
                                  f"needs a udev rule for {self.DFU_ID} that gives the agent's user access to it (the "
                                  "ADIN_SPI_OpenMV repo's pi/ae3_flash/99-openmv-dfu.rules gives every 37c5 device "
                                  "mode 0664, group plugdev), then a udev reload; that is a write under /etc, so a "
                                  "reviewed card of its own. Then run the card "
                                  f"again as a new card. The {self.NAME} stays in its bootloader until then: a "
                                  "restore-only card boots it once access works")

    def pinned_dfu(self):
        DFU = self.DFU_ID
        rc, out = self.run([self.dfu_util, "-d", DFU, "-l"], TOOL_S)
        self.refused(out)
        lines = [l for l in out.splitlines() if l.startswith("Found DFU") and DFU in l.lower()]
        if rc != 0 or not lines:
            return False
        field = lambda key, line: (re.search(key + r'="([^"]*)"', line) or re.search(r"(.*)", line)).group(1)
        devices = {field("path", l) for l in lines}             # one line per alt; one path per device
        serials = {field("serial", l) for l in lines}
        if len(devices) != 1 or len(serials) != 1:
            raise Stop(LOAD_FAILED, f"{len(devices)} {self.NAME} bootloaders ({DFU}) are on the USB: nothing is written "
                                    f"until only the bench {self.NAME} is in its bootloader. If ours was sent there, it "
                                    "stays in it: a restore-only card boots it once the other device is gone")
        if serials != {self.serial}:
            raise Stop(LOAD_FAILED, f"the {self.NAME} bootloader on the USB has a serial ending "
                                    f"{sorted(serials)[0][-4:]}, not [bench] {self.PREFIX}_dfu_serial: another board; "
                                    "nothing is written. If ours was sent to its bootloader, it stays there: a "
                                    "restore-only card boots it once the other is gone")
        return any(f'alt={self.ROMFS_ALT}, name="ROMFS0"' in l for l in lines)

    def enter_dfu(self):
        """The board's bootloader, with its ROMFS alt named ROMFS0 (checked on the day, as RESTORE.md says)."""
        there = self.in_dfu() if self.may_write else self.only_one()
        if there and self.may_write:
            return
        if not self.may_write and (there or self.whose is None):      # D230: a bootloader we did not send it to
            raise Stop(NOT_STOCK, SILENT_REFUSED, written=False)
        self.exec(self.find(), "import machine; machine.bootloader()", 15)   # an error as the port drops is normal
        deadline, last = time.monotonic() + BACK_S, time.monotonic()
        while time.monotonic() < deadline:
            if self.in_dfu() and (self.may_write or not self.ports()):
                self.may_write = True              # D230: the one that answered is gone, and this one came in its place
                return
            last = self.waiting(last)
        if not self.may_write and self.ports() and self.in_dfu():
            raise Stop(NOT_STOCK, TWO_REFUSED, written=False)
        raise Stop(NO_ANSWER, f"the {self.NAME}'s bootloader ({self.DFU_ID}, alt {self.ROMFS_ALT} = ROMFS0) did not "
                              f"appear within {BACK_S:g} s of machine.bootloader(). The {self.NAME} may be in its "
                              "bootloader anyway: a restore-only card writes the backup and boots it")

    def write(self, path, alt=None):
        alt = self.ROMFS_ALT if alt is None else alt
        if alt != self.ROMFS_ALT:                  # D82: alt 0 (and every other alt) is never written
            raise Stop(LOAD_FAILED, f"refused: only alt {self.ROMFS_ALT} (ROMFS0) is ever written, not alt {alt}")
        if not self.may_write:
            raise Stop(NOT_STOCK, SILENT_REFUSED, written=False)
        rc, out = self.run(self.dfu("-a", str(self.ROMFS_ALT), "-D", path), FLASH_S)
        if rc != 0:
            raise Stop(LOAD_FAILED, f"dfu-util could not write ROMFS0 (exit {rc}): {out.strip()[-400:]}")

    def read_back(self, n):
        """sha256 of the first n bytes of ROMFS0 read back over DFU (verify by read-back, not by 'Download done')."""
        check = os.path.join(self.folder, "models", f"{self.PREFIX}_readback.bin")
        if os.path.exists(check):
            os.remove(check)                       # dfu-util does not write over a file
        rc, out = self.run(self.dfu("-a", str(self.ROMFS_ALT), "-U", check), FLASH_S)
        try:
            if rc != 0 or not os.path.isfile(check):
                raise Stop(READBACK, f"dfu-util could not read ROMFS0 back (exit {rc}): {out.strip()[-400:]}")
            have, got = sha256_head(check, n)
            if got < n:
                raise Stop(READBACK, f"the read-back holds {got:,} bytes, fewer than the {n:,} written")
            return have
        finally:
            if os.path.exists(check):
                os.remove(check)

    def settle(self):
        """Wait up to SETTLE_S for the N6 to answer on its port, asking once a second; returns quietly either way, so
        the caller then judges what is there (its port, its bootloader, or nothing). Only the N6's port is asked."""
        deadline, last = time.monotonic() + SETTLE_S, time.monotonic()
        while True:
            try:
                self.find()
                return
            except Stop:
                if self.no_go or time.monotonic() >= deadline:
                    return
                last = self.waiting(last)

    def boot(self):
        """Leave the bootloader (a read with -R: the N6's alt 2, the AE3's TOC, alt 4; exit 251 is normal), then wait
        for the board to answer."""
        junk = os.path.join(self.folder, "models", f"{self.PREFIX}_boot.bin")
        if os.path.exists(junk):
            os.remove(junk)
        self.run(self.dfu("-a", str(self.BOOT_ALT), "-U", junk, "-R"), FLASH_S)
        if os.path.exists(junk):
            os.remove(junk)
        deadline, last = time.monotonic() + BACK_S, time.monotonic()
        while time.monotonic() < deadline:
            try:
                return self.find()
            except Stop:
                if self.no_go:
                    raise
                last = self.waiting(last)
        raise Stop(NO_ANSWER, f"the {self.NAME} did not answer within {BACK_S:g} s of leaving its bootloader")

    def flash(self, path, length, want, rom):
        """Write `path` to ROMFS0, read it back (compare capped at `length`), boot, and check /rom against `rom`."""
        self.enter_dfu()
        self.write(path)
        have = self.read_back(length)
        if have != want:
            raise Stop(READBACK, f"ROMFS0 read back differs: sha256 {have[:16]}… of the first {length:,} bytes, "
                                 f"written {want[:16]}…")
        self.boot()
        listing = self.rom()
        if listing != rom:
            missing = sorted(set(rom) - set(listing))
            extra = sorted(set(listing) - set(rom))
            sizes = sorted(k for k in set(rom) & set(listing) if rom[k] != listing[k])
            raise Stop(LOAD_FAILED, f"/rom does not list the image: missing {missing}, extra {extra}, "
                                    f"other size {sizes}")
        return have, listing


# --- the AE3, the /flash route (S7 bite 5a, D82) ---
AE3_PORT_NAME = "OpenMV_OpenMV_Camera"   # RESTORE.md: the AE3's /dev/serial/by-id name
AE3_DFU = "37c5:96e3"          # its bootloader (RESTORE.md): BOOT(0) HP(1) HE(2) ROMFS1(3) TOC(4) RWFS(5) ROMFS0(6) RECOVERY(7)
AE3_ROMFS_ALT = 6              # S7 bite 5b: the ONLY alt written on the AE3 (the board's own listing, rig backup dfu_list.txt)
AE3_BOOT_ALT = 4               # a read of TOC with -R boots the app (RESTORE.md "AE3: restore a partition"; flash_ae3.py)
AE3_ALTS = (AE3_ROMFS_ALT, AE3_BOOT_ALT)   # the only alts ever selected: never BOOT (0), never RECOVERY (7): RESTORE.md
ROM_NAME = re.compile(r"^[A-Za-z0-9._-]{1,120}\.tflite$")   # a /rom name the AE3's timing may open
FLASH_NAME = re.compile(r"^nb_[A-Za-z0-9._-]{1,120}\.tflite$")   # ours on /flash: nb_ first, nothing else is touched
COPY_S = 300.0                 # one mpremote cp of a model file (a few MB over USB serial)
FAT_BLOCK = 4096               # /flash's block size (statvfs, rig backup cameras/ae3/info_pass1.txt)
FLASH_SCRIPT = """
import os, gc, json
gc.collect()
st = os.statvfs('/flash')
r = {'heap_free': gc.mem_free(), 'flash_free': st[0] * st[3], 'flash': {}}
for n in os.listdir('/flash'):
    s = os.stat('/flash/' + n)
    if not s[0] & 0x4000:
        r['flash'][n] = s[6]
print('NB:' + json.dumps(r))
"""
# D82: the file's size and sha256 computed ON the AE3 before ml.Model opens it (a truncated file hangs the AE3)
FILE_SCRIPT = """
import os, json, hashlib, binascii
try:
    size = os.stat(%(path)r)[6]
except OSError:
    size = None
sha = None
if size is not None:
    h = hashlib.sha256()
    with open(%(path)r, 'rb') as f:
        while True:
            b = f.read(4096)
            if not b:
                break
            h.update(b)
    sha = binascii.hexlify(h.digest()).decode()
print('NB:' + json.dumps({'size': size, 'sha256': sha}))
"""

# The session-hang probe, Q3 (lead 2 and QE 12, 2026-11-28): the card's last one-exec timing also frees the model,
# removes our nb_ files from /flash, prints the listing with its marker, then hard-resets the board, so no new mpremote
# session ever opens on an AE3 that has run ml.Model since its last boot. The port then drops: the exec's error is the
# expected end only after this marker. A stall before it leaves the file: the removal card is the way back, as before.
END_STAGE = ("end in exec", """
del m
gc.collect()
import os, machine
for n in %(remove)r:
    try:
        os.remove('/flash/' + n)
    except OSError:
        pass
r = {}
for n in os.listdir('/flash'):
    s = os.stat('/flash/' + n)
    if not s[0] & 0x4000:
        r[n] = s[6]
print('NB:' + json.dumps({'stage': %(k)d, 'asked': %(remove)r, 'flash': r}))
time.sleep_ms(200)
machine.reset()
""")

# Q2: the window's exec frees the model before the session closes (one variable: teardown of a live model in the soft
# reset that the next session sends).
FREE_STAGE = ("free the model", """
del m
gc.collect()
print('NB:' + json.dumps({'stage': %(k)d, 'freed': True, 'mem_free': gc.mem_free()}))
""")
SESSION_MAX = 30          # Q0/Q1: short sessions per call; the card's cap


class AE3(N6):
    """The AE3 on the Pi's USB (S7 bite 5a): found by asking it, only on ports whose name holds OpenMV_OpenMV_Camera
    (so the N6 is never asked). On the /flash route nothing but our own nb_*.tflite files is written; its bootloader is
    only listed (to tell a board that reset itself), never written. No DFU serial is needed."""
    NAME, PORT_NAME = "AE3", AE3_PORT_NAME
    DFU_ID, ROMFS_ALT, BOOT_ALT, PREFIX = AE3_DFU, AE3_ROMFS_ALT, AE3_BOOT_ALT, "ae3"
    may_write = True                         # D230 is about the N6: the BM camera firmware is an N6 one

    def listen(self, port):
        pass

    def only_one(self):
        return self.in_dfu()

    def only_stock(self):
        pass

    def lost_hint(self):
        return ("It may be in its bootloader: `usbreset 37c5:96e3` boots it, else power-cycle it (RESTORE.md, "
                "\"AE3: restore a partition\")")

    def in_dfu(self):
        """True when an AE3 bootloader is on the USB. With the AE3's DFU serial (the ROMFS0 route, bite 5b) it is the
        N6's pinned check (one bootloader, ours, alt 6 named ROMFS0); without it a read-only listing (the /flash
        route writes nothing over DFU; the listing only tells a board that reset itself)."""
        if self.serial:
            return self.pinned_dfu()
        rc, out = self.run([self.dfu_util, "-d", AE3_DFU, "-l"], TOOL_S)
        self.refused(out)
        return rc == 0 and any(l.startswith("Found DFU") and AE3_DFU in l.lower() for l in out.splitlines())

    def dfu(self, *args):
        """dfu-util for the pinned AE3, only ever selecting alt 6 (ROMFS0) or alt 4 (TOC, a read that boots)."""
        alts = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "-a"]
        if len(alts) != 1 or int(alts[0]) not in AE3_ALTS:
            raise Stop(LOAD_FAILED, f"refused: on the AE3 only alts {AE3_ALTS} are selected (never BOOT, never "
                                    f"RECOVERY), not {alts}")
        if "-D" in args and int(alts[0]) != AE3_ROMFS_ALT:
            raise Stop(LOAD_FAILED, f"refused: on the AE3 only alt {AE3_ROMFS_ALT} (ROMFS0) is ever written")
        return super().dfu(*args)

    def listing(self):
        return self.script(FLASH_SCRIPT)

    def file(self, name):
        return self.script(FILE_SCRIPT % {"path": "/flash/" + name})

    def remove(self, name):
        """Our file off /flash (mpremote rm), then checked gone. A file that is not there is already removed."""
        if not FLASH_NAME.match(name):
            raise Stop(LOAD_FAILED, f"refused: {name!r} is not one of ours (nb_*.tflite); nothing is removed")
        try:
            there = self.listing()["flash"]
        except Stop as e:                          # e.g. it reset into its bootloader: say how it comes back
            raise Stop(RESTORE_FAILED, f"/flash/{name} could not be removed: {e}. {self.lost_hint()}") from None
        if name in there:
            rc, out = self.run([self.mpremote, "connect", self.find(), "rm", ":/flash/" + name], TOOL_S)
            if rc != 0:
                raise Stop(RESTORE_FAILED, f"mpremote could not remove /flash/{name} (exit {rc}): {out.strip()[-300:]}")
        left = self.listing()["flash"]
        if name in left:
            raise Stop(RESTORE_FAILED, f"/flash/{name} is still on the AE3 after mpremote rm")
        return left


def check_memory(what):
    """The D89 floor: refuse `what` when free memory is known and under 50 MB (unknown on the laptop: no check)."""
    free = proc_kib("/proc/meminfo", "MemAvailable")
    if free is not None and free < MEM_FLOOR:
        raise Stop(LOW_MEMORY, f"only {free / 1048576:.1f} MB free on the Pi (MemAvailable); {what} needs at least "
                               f"{MEM_FLOOR // 1048576} MB free (D89)")
    return free


# --- the INA3221 power monitor (S7 bite 7, D86; lead 6: unit 2 has the earlier rig's Adafruit INA3221) ---
# Reused from ADIN_SPI_OpenMV pi/workbench/power_log.py @ 994b8c2 (read at its source): the register map and scaling
# (verified there against Adafruit_CircuitPython_INA3221, 2026-08-23), read16 / write16's byte swap, to_signed,
# read_channel, the probe (manufacturer id 0xFE must read 0x5449, "TI", before any reading is believed) and the
# config 0x7527 with its read-back. Changed: the config is written only when it differs (and both values are
# reported); rows go to memory, not a file; a channel comes from the request only (the laptop's config), never a
# default.
INA_REG_CONFIG, INA_REG_MANUF_ID, INA_REG_DIE_ID = 0x00, 0xFE, 0xFF
INA_REG_SHUNT, INA_REG_BUS = {1: 0x01, 2: 0x03, 3: 0x05}, {1: 0x02, 2: 0x04, 3: 0x06}
INA_MANUF = 0x5449              # "TI"
INA_SHUNT_OHMS = 0.05           # Adafruit board: built-in 0.05 ohm 1 %
INA_SHUNT_V_PER_LSB, INA_BUS_V_PER_LSB = 40e-6, 8e-3      # after >> 3
INA_CONFIG = 0x7527             # ch1-3 on, average of 16, 1.1 ms conversions, continuous shunt + bus
METER_FAILED = "meter_failed"


def ina_read16(bus, addr, reg):
    raw = bus.read_word_data(addr, reg)              # little-endian word
    return ((raw & 0xFF) << 8) | (raw >> 8)          # the chip is big-endian


def ina_write16(bus, addr, reg, value):
    bus.write_word_data(addr, reg, ((value & 0xFF) << 8) | (value >> 8))


def ina_signed(v):
    return v - 0x10000 if v & 0x8000 else v


def ina_channel(bus, addr, ch):
    """(volts, mA) of one channel."""
    sh = ina_signed(ina_read16(bus, addr, INA_REG_SHUNT[ch])) >> 3
    bu = ina_signed(ina_read16(bus, addr, INA_REG_BUS[ch])) >> 3
    return bu * INA_BUS_V_PER_LSB, sh * INA_SHUNT_V_PER_LSB / INA_SHUNT_OHMS * 1000.0


class FakeSMBus:
    """Tests only (`--fake-i2c <manuf id>`): an INA3221's registers; the channels read `FakeSMBus.mw` at 5.0 V."""
    manuf, mw = INA_MANUF, {1: 200.0, 2: 1000.0, 3: 0.0}

    def __init__(self, busnum):
        self.config = 0x7127                          # the chip's power-on value

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read_word_data(self, addr, reg):
        if reg == INA_REG_MANUF_ID:
            v = self.manuf
        elif reg == INA_REG_DIE_ID:
            v = 0x3220
        elif reg == INA_REG_CONFIG:
            v = self.config
        else:
            ch = 1 + (reg - 1) // 2
            v = (round(5.0 / INA_BUS_V_PER_LSB) << 3 if reg in INA_REG_BUS.values() else
                 round(self.mw[ch] / 5.0 / 1000.0 * INA_SHUNT_OHMS / INA_SHUNT_V_PER_LSB) << 3) & 0xFFFF
        return ((v & 0xFF) << 8) | (v >> 8)

    def write_word_data(self, addr, reg, value):
        if reg == INA_REG_CONFIG:
            self.config = ((value & 0xFF) << 8) | (value >> 8)


class PowerMonitor:
    """The INA3221 on the Pi's I2C, read in a thread at `hz` while a card runs; rows kept until `stop`."""
    smbus = None                                      # FakeSMBus in tests; smbus2.SMBus on the Pi

    def __init__(self):
        self.thread, self.rows, self.halt, self.error = None, [], threading.Event(), None

    def start(self, req):
        addr, busnum, ch, hz = int(req["address"], 0), int(req.get("bus", 1)), int(req["channel"]), float(req["hz"])
        if ch not in INA_REG_SHUNT:
            raise Stop(METER_FAILED, f"INA3221 channel must be 1, 2 or 3, not {ch}: nothing was read")
        if self.thread and self.thread.is_alive():
            raise Stop(METER_FAILED, "the power monitor is already logging; stop it first")
        cls = self.smbus
        if cls is None:
            try:
                from smbus2 import SMBus as cls
            except ImportError:
                raise Stop(METER_FAILED, "python3 smbus2 is not installed on the Pi (installing it is a rig change, "
                                         "on a reviewed card): nothing was read") from None
        bus = cls(busnum)
        try:
            manuf, die = ina_read16(bus, addr, INA_REG_MANUF_ID), ina_read16(bus, addr, INA_REG_DIE_ID)
        except OSError as e:
            raise Stop(METER_FAILED, f"no answer from I2C bus {busnum} address {addr:#04x} ({e}): wiring, or I2C "
                                     "not enabled; nothing was read") from None
        if manuf != INA_MANUF:
            raise Stop(METER_FAILED, f"{addr:#04x} on bus {busnum} gives manufacturer id {manuf:#06x}, not "
                                     f"{INA_MANUF:#06x} (TI): it is not an INA3221, so no reading is believed")
        before = ina_read16(bus, addr, INA_REG_CONFIG)
        if before != INA_CONFIG:
            ina_write16(bus, addr, INA_REG_CONFIG, INA_CONFIG)
        after = ina_read16(bus, addr, INA_REG_CONFIG)
        if after != INA_CONFIG:
            raise Stop(METER_FAILED, f"the INA3221's config reads {after:#06x} after writing {INA_CONFIG:#06x}: a "
                                     "wiring or chip fault; nothing was logged")
        self.rows, self.error = [], None
        self.halt.clear()

        def loop():
            period = 1.0 / hz
            while not self.halt.is_set():
                ts = time.time()
                try:
                    v, ma = ina_channel(bus, addr, ch)
                except OSError as e:          # kept, and said at stop: the rows so far stay
                    self.error = f"reading channel {ch} failed after {len(self.rows)} rows: {e}"
                    return
                self.rows.append({"ts": round(ts, 4), "ch": ch, "V": round(v, 3), "mA": round(ma, 2),
                                  "mW": round(v * ma, 2)})
                self.halt.wait(max(0.0, period - (time.time() - ts)))

        self.thread = threading.Thread(target=loop, name="ina3221", daemon=True)
        self.thread.start()
        return {"manuf": f"{manuf:#06x}", "die": f"{die:#06x}", "config_before": f"{before:#06x}",
                "config_after": f"{after:#06x}", "address": f"{addr:#04x}", "bus": busnum, "channel": ch, "hz": hz}

    def stop(self, req):
        self.halt.set()
        if self.thread:
            self.thread.join(timeout=5)
        rows, self.rows = self.rows, []
        return {"rows": rows, "error": self.error}


class Agent:
    def __init__(self, folder, runtime="litert", mpremote="mpremote", dfu_util="dfu-util", ports_glob=N6_PORTS):
        self.folder = os.path.abspath(folder)
        self.models_dir = os.path.join(self.folder, "models")
        self.runtime = RUNTIMES[runtime]()
        self.loaded = {}          # name -> (runtime model, threads)
        self.mem_before_load = self.mem_after_load = None
        self.alive = lambda done: None
        self.n6 = N6(self.folder, mpremote, dfu_util, ports_glob, lambda done: self.alive(done))
        self.ae3 = AE3(self.folder, mpremote, dfu_util, ports_glob, lambda done: self.alive(done))
        self.power = PowerMonitor()                   # S7 bite 7: the INA3221, when a card's meter is one

    def handle(self, req):
        op = req.get("op")
        kind = req.get("kind", "pi")
        if kind in ("n6", "ae3") and op in ("together", "sequence"):        # S7 bite 6b
            board = self.n6 if kind == "n6" else self.ae3
            if req.get("dfu_serial"):
                board.serial = str(req["dfu_serial"])
            return self._several(board, req, op)
        if kind in ("n6", "ae3") and op in ("image_info", "images"):         # D116a
            board = self.n6 if kind == "n6" else self.ae3
            if req.get("dfu_serial"):
                board.serial = str(req["dfu_serial"])
            return getattr(self, "camera_" + op)(board, req)
        if kind == "n6" and op in ("info", "load", "time", "reset", "restore", "hard_reset"):
            if req.get("dfu_serial"):
                self.n6.serial = str(req["dfu_serial"])
            return getattr(self, "n6_" + op)(req)
        if kind == "ae3" and op in ("info", "load", "time", "reset", "remove", "hard_reset", "restore", "sessions"):
            self.ae3.serial = str(req["dfu_serial"]) if req.get("dfu_serial") else None   # bite 5b: ROMFS0 only
            return getattr(self, "ae3_" + op)(req)
        fn = getattr(self, "op_" + str(op), None)
        if fn is None:
            raise Stop(LOAD_FAILED, f"unknown op {op!r}")
        if op in ("info", "load", "time", "reset", "together", "sequence", "infer") and kind != "pi":
            raise Stop(NOT_BUILT, f"no {kind} route in this agent; it runs the Pi, the N6 and the AE3")
        return fn(req)

    # --- the N6 (S7 bite 4b) ---
    def _n6_file(self, name, want):
        path = os.path.join(self.models_dir, file_name(name))
        if not os.path.isfile(path):
            raise Stop(LOAD_FAILED, f"{name} is not in {self.models_dir}: the copy did not arrive", written=False)
        have = sha256(path)
        if have != want:
            raise Stop(READBACK, f"{name} on the Pi has sha256 {have[:16]}…, the laptop sent {want[:16]}…",
                       written=False)
        return path

    def op_file_sha256(self, req):
        """sha256 of a file in models/, or None: the laptop copies the N6 backup only when it is not there already."""
        path = os.path.join(self.models_dir, file_name(req["name"]))
        return {"sha256": sha256(path) if os.path.isfile(path) else None}

    def n6_info(self, req):
        if self.n6.only_one():                       # left in its bootloader (a Cancel, a dropped link): a normal start
            return {"kind": "n6", "state": "bootloader", "board_type": "N6", "firmware": None, "mem_free": None,
                    "rom": None, "model_area_bytes": PARTITION}
        why = self.n6.ask_whose()                  # D230: also what the pre-check shows
        found = self.n6.script(INFO_SCRIPT)
        rom = self.n6.rom()
        if why:
            self.n6.restart(self.n6.port)
        return {"kind": "n6", **found, **({"write_refused": why} if why else {}), "rom": rom,
                "port": os.path.basename(self.n6.port or ""), "model_area_bytes": PARTITION}

    def n6_load(self, req):
        """Write our image (the base's entries + ours, D82a, D82h) to ROMFS0 and check it. Both files are checked
        before anything is written; a Stop says whether the write had started ("written"), so the laptop knows
        whether the restore must run."""
        return self._romfs_load(self.n6, req)

    def _romfs_load(self, board, req):
        image = self._n6_file(req["image"], req["image_sha256"])
        self._n6_file(req["backup"], req["backup_sha256"])       # the way back is on the Pi before the first write
        if os.path.getsize(image) != int(req["image_len"]) or int(req["image_len"]) > PARTITION:
            raise Stop(LOAD_FAILED, f"the image is {os.path.getsize(image):,} bytes, the laptop said "
                                    f"{req['image_len']:,} (model area {PARTITION:,})", written=False)
        try:
            board.only_stock()
            board.enter_dfu()
        except Stop as e:
            e.extra["written"] = False
            raise
        try:
            have, listing = board.flash(image, int(req["image_len"]), req["image_sha256"], req["rom"])
        except Stop as e:
            e.extra["written"] = True
            raise
        return {"loaded": sorted(req.get("ours", [])), "route": f"ROMFS0, DFU alt {board.ROMFS_ALT}",
                "readback_sha256": have, "rom": listing, "port": os.path.basename(board.port or "")}

    def n6_restore(self, req):
        """The restore's image (the backup's partition, or D82g's stock image) into ROMFS0, read back (capped at its
        length), booted, /rom equal to its listing."""
        return self._romfs_restore(self.n6, req)

    def _romfs_restore(self, board, req):
        board.only_stock()
        try:
            backup = self._n6_file(req["backup"], req["backup_sha256"])
            length = int(req.get("length", PARTITION))       # D82g: the stock image is shorter than the partition
            if os.path.getsize(backup) != length or length > PARTITION:
                raise Stop(RESTORE_FAILED, f"the restore's image on the Pi is {os.path.getsize(backup):,} bytes, not "
                                           f"the {length:,} the laptop sent (model area {PARTITION:,})")
            have, listing = board.flash(backup, length, req["backup_sha256"], req["rom"])
        except Stop as e:
            raise Stop(RESTORE_FAILED, f"the restore of ROMFS0 did not finish: {e}") from None
        return {"restored": True, "readback_sha256": have, "rom": listing}

    def n6_time(self, req):
        """One window in STAGES; a failure says which stage was the last to answer (and its stop rule)."""
        return self._time(self.n6, "/rom/" + req["rom_name"], req, csi_first=req.get("csi_first"))

    def _time(self, board, path, req, csi_first=False):
        n = int(req["n"])
        if n < 1:
            raise Stop(LOAD_FAILED, "a window needs at least one inference")
        fill = {"path": path, "n": n, "seed": SEED, "a": LCG_A, "c": LCG_C, "m": LCG_M}
        stages = STAGES[:1] + (CSI_STAGES if csi_first else []) + STAGES[1:]      # D83c (the N6 only)
        if req.get("each"):                          # each inference kept (lead 6): the last stage swapped
            stages = stages[:-1] + [EACH_STAGE]
        end = req.get("end_in_exec")
        if end:                                      # Q3: only an AE3 /flash timing in one exec, only our own files
            remove = list(req.get("remove") or [])
            if board is not self.ae3 or not req.get("one_exec") or not path.startswith("/flash/") or not remove \
                    or not all(FLASH_NAME.match(r) for r in remove):
                raise Stop(LOAD_FAILED, "refused: the end in exec is an AE3 /flash timing in one exec that removes "
                                        "only our nb_*.tflite files")
            fill["remove"] = remove
            stages = stages + [END_STAGE]
        elif req.get("free_first"):                  # Q2: only on the AE3, in one exec
            if board is not self.ae3 or not req.get("one_exec"):
                raise Stop(LOAD_FAILED, "refused: freeing the model first is an AE3 timing in one exec")
            stages = stages + [FREE_STAGE]
        got, port = {}, board.find()                 # asked once, before stage 1 (which starts fresh anyway)
        if req.get("one_exec"):                      # the hang probe (Lead call): one session, no reconnects
            got = board.one_exec([(name, code % {**fill, "k": k}) for k, (name, code) in enumerate(stages, 1)],
                                 TOOL_S + 2.0 * (n + 1), port, reset_end=bool(end))   # one stage + the windows
        for k, (name, code) in enumerate(stages if not req.get("one_exec") else [], 1):
            limit = TOOL_S + (2.0 * (n + 1) if k == len(stages) else 0)
            got.update(board.stage(k, name, code % {**fill, "k": k}, limit, resume=k > 1, port=port,
                                   names=[s[0] for s in stages]))
        return {"n": n, "warmups": WARMUPS, "ms_mean": got["us_total"] / n / 1000, "ms_min": got["us_min"] / 1000,
                "ms_max": got["us_max"] / 1000, "mem_before_load": got["mem_before_load"],
                "mem_after_load": got["mem_after_load"], "mem_after": got["mem_after"], "input_shape": got["input_shape"],
                "input_sha256": got.get("input_sha256"), "input_bytes": got.get("input_bytes"),
                "stages": [name for name, _ in stages], "one_exec": bool(req.get("one_exec")),
                **({"ms_each": [u / 1000 for u in got["us_each"]]} if req.get("each") else {}),
                **({"end": self._end_after_reset(got)} if end else {})}

    def _end_after_reset(self, got):
        """Q3: what the end stage printed (our files removed, /flash listed), then the AE3 back on its port after the
        reset, asked by a new session on a board that has just booted."""
        self.ae3.port = None                         # the reset drops it; find it again from scratch
        deadline, last = time.monotonic() + BACK_S, time.monotonic()
        while True:
            try:
                port = self.ae3.find()
                break
            except Stop:
                if time.monotonic() >= deadline:          # QE PR 156 nit 2: say what the marker showed
                    raise Stop(NO_ANSWER, f"our files were removed inside the exec (its listing: "
                                          f"{', '.join(sorted(got.get('flash', {}))) or 'nothing'}), but the AE3 did not "
                                          f"come back within {BACK_S:g} s of its reset. {self.ae3.lost_hint()}",
                               removed_in_exec=True, asked=got.get("asked", []), flash=got.get("flash", {})) from None
                last = self.ae3.waiting(last)
        return {"asked": got.get("asked", []), "flash": got.get("flash", {}), "back": os.path.basename(port)}

    def _several(self, board, req, how):
        """S7 bite 6b: one window of several models on a camera, in one exec (TOGETHER_STAGES or SEQUENCE_STAGES).
        req["models"]: {name: its path on the board, /rom/<name> or /flash/nb_*.tflite (ours only)}. A MemoryError on
        the board is `no_room`; the seeded input of each model comes back for D83a's check on the laptop."""
        names, n = list(req["models"]), int(req["n"])
        paths = [req["models"][k] for k in names]
        bad = [p for p in paths if not ((p.startswith("/rom/") and ROM_NAME.match(p[5:]))
                                        or (p.startswith("/flash/") and FLASH_NAME.match(p[7:])))]
        if bad or not 2 <= len(paths) <= 3 or n < 1:
            raise Stop(LOAD_FAILED, f"refused: several models are 2 or 3 /rom names or our /flash files, n at least 1 "
                                    f"({', '.join(bad) or len(paths)})")
        stages = TOGETHER_STAGES if how == "together" else SEQUENCE_STAGES
        fill = {"paths": paths, "n": n, "seed": SEED, "a": LCG_A, "c": LCG_C, "m": LCG_M,
                "no_room_words": NO_ROOM_WORDS}
        got = board.one_exec([(name, code % {**fill, "k": k}) for k, (name, code) in enumerate(stages, 1)],
                             TOOL_S * len(paths) + 2.0 * (n + 1) * len(paths), board.find())
        if got.get("no_room"):
            no_room = got["no_room"]
            later = AFTER_THEM.match(no_room) if how == "sequence" else None
            if later:                                     # QE 14 (PR 208 nit): that model asked alone, fresh
                path = later.group(1)
                alone = board.one_exec([(name, code % {"path": path, "no_room_words": NO_ROOM_WORDS, "k": k})
                                        for k, (name, code) in enumerate(ALONE_STAGES, 1)], TOOL_S, board.find())
                no_room = (f"even one alone does not load ({path} alone, in a fresh exec: {alone['alone']}); "
                           f"the sequence: {no_room}" if alone.get("alone") else
                           f"{no_room} (it loads alone in a fresh exec)")
            raise Stop(NO_ROOM, f"{board.NAME}: {no_room}", mem_before=got["mem_before_load"])
        ms = lambda t: {"ms_mean": t["us_total"] / n / 1000, "ms_min": t["us_min"] / 1000,   # noqa: E731
                        "ms_max": t["us_max"] / 1000}
        before = got["mem_before_load"]
        if how == "together":
            low = min(got["mem_after_load"], got["mem_after"])
            return {"n": n, "warmups": WARMUPS, "one_exec": True, "mem_before": before, "mem_low": low,
                    "peak_bytes": before - low,
                    "models": {k: {**ms(t), **{x: t[x] for x in ("input_shape", "input_sha256", "input_bytes")}}
                               for k, t in zip(names, got["models"])}}
        # stage 3 makes each input after its model's load (QE 13, PR 174; card 43b): the input timed is that one, D83a
        steps = [{"model": k, "load_ms": t["load_us"] / 1000, "unload_ms": t["unload_us"] / 1000, **ms(t),
                  **{x: t[x] for x in ("input_shape", "input_sha256", "input_bytes")}}
                 for k, t in zip(names, got["steps"])]
        return {"n": n, "warmups": WARMUPS, "one_exec": True, "ms_total": got["us_all"] / 1000, "steps": steps,
                "mem_before": before, "mem_low": got["mem_low"], "peak_bytes": before - got["mem_low"]}

    # --- D116a: real images on a camera ---
    def _camera_path(self, req):
        p = str(req["path"])
        if not ((p.startswith("/rom/") and ROM_NAME.match(p[5:])) or (p.startswith("/flash/") and FLASH_NAME.match(p[7:]))):
            raise Stop(LOAD_FAILED, f"refused: a camera model is a /rom name or our /flash file, not {p!r}")
        return p

    def camera_image_info(self, board, req):
        """The model's input and output tensors as ml.Model reports them (shape, dtype, scale, zero point)."""
        return board.script(IMAGE_INFO_SCRIPT % {"path": self._camera_path(req)})

    # Lead 6 (D116a's amendment): the tile folder is in RAM (/dev/shm, else /tmp when it is a tmpfs), named per run,
    # holds only the card's (Urchinbot) tiles, and is removed in the card's end step (a rig change, logged with its undo)
    def _ram_root(self):
        if RAM_ROOT:                                  # tests only (--ram-root)
            return RAM_ROOT
        try:
            with open("/proc/mounts") as f:
                tmpfs = {line.split()[1] for line in f if len(line.split()) > 2 and line.split()[2] == "tmpfs"}
        except OSError:
            tmpfs = set()
        for root in ("/dev/shm", "/tmp"):
            if root in tmpfs:
                return root
        raise Stop(LOAD_FAILED, "refused: neither /dev/shm nor /tmp is a tmpfs on the Pi; image tiles go only to RAM")

    def _tiles_dir(self, req):
        name = str(req.get("dir", ""))
        if not TILES_DIR.match(name):
            raise Stop(LOAD_FAILED, f"refused: a tile folder is named urchin_tiles_<run>, not {name!r}")
        return os.path.join(self._ram_root(), name)

    def op_tiles_dir(self, req):
        """Make the run's tile folder in RAM (the laptop logs it as a rig change first)."""
        d = self._tiles_dir(req)
        os.makedirs(d, exist_ok=True)
        return {"dir": d}

    def op_tile_put(self, req):
        """One tile's int8 bytes (base64) into the run's tile folder as <k>.bin, checked against its sha256."""
        d, k = self._tiles_dir(req), int(req["k"])
        if not os.path.isdir(d):
            raise Stop(LOAD_FAILED, f"the tile folder {d} does not exist: make it first")
        raw = base64.b64decode(req["b64"])
        if hashlib.sha256(raw).hexdigest() != req["sha256"]:
            raise Stop(INPUT_DIFFERS, f"tile {k + 1} reached the Pi changed (sha256 {hashlib.sha256(raw).hexdigest()[:16]}…)")
        with open(os.path.join(d, f"{k}.bin"), "wb") as f:
            f.write(raw)
        return {"k": k, "bytes": len(raw)}

    def op_tiles_clear(self, req):
        """The card's end step: the run's tile folder removed; says whether it was there."""
        d = self._tiles_dir(req)
        there = os.path.isdir(d)
        shutil.rmtree(d, ignore_errors=True)
        return {"dir": d, "removed": there, "left": os.path.exists(d)}

    def camera_images(self, board, req):
        """One image's tiles through one model in ONE exec: the tiles the laptop put in the run's RAM folder
        (<k>.bin, op_tile_put) are mounted as /remote; the board checks each tile's sha256 against the laptop's before
        its predict (input_differs: it stops) and prints its raw outputs in short numbered lines with a hash each. Tiles
        with missing or bad lines are run again, in a new exec, printing only those lines (IMAGE_RETRIES at most). The
        image's tile files are removed afterwards; the folder stays until the card's end step."""
        path, n, size = self._camera_path(req), int(req["tiles"]), int(req["tile_bytes"])
        tdir = self._tiles_dir(req)
        have = [os.path.getsize(os.path.join(tdir, f"{k}.bin")) if os.path.isfile(os.path.join(tdir, f"{k}.bin")) else None
                for k in range(n)]
        if n < 1 or size < 1 or have != [size] * n:
            raise Stop(LOAD_FAILED, f"the tile folder holds {have}, not {n} tiles of {size:,} bytes")
        shapes = req["output_shape"]
        sizes = [1] * len(shapes)
        for o, sh in enumerate(shapes):
            for v in sh:
                sizes[o] *= int(v)
        chunks = {}                                   # (tile, output, chunk) -> values
        expect = {(t, o, c) for t in range(n) for o in range(len(shapes))
                  for c in range((sizes[o] + IMAGE_CHUNK - 1) // IMAGE_CHUNK)}
        todo, bad_total, runs, marks = [[k, None] for k in range(n)], 0, 0, {}
        try:
            port = board.find()
            while todo:
                script = IMAGE_SCRIPT % {"path": path, "nbytes": size, "chunk": IMAGE_CHUNK, "base": "/remote",
                                         "want": [str(w) for w in req["tile_sha256"]], "todo": todo}
                rc, out = board.run([board.mpremote, "connect", port, "mount", tdir, "exec", script],
                                    TOOL_S + IMAGE_TILE_S * len(todo), tail=1 << 30)
                runs += 1
                bad, marks = self._image_lines(board, out, chunks, sizes, req)
                bad_total += bad
                missing = sorted(expect - set(chunks))
                if rc != 0:                           # an exit 0 whose last marker was cut is a missing line, not a fault
                    self._image_fault(board, port, rc, out, n, missing)
                if not missing:
                    break
                if runs > IMAGE_RETRIES:
                    raise Stop(SCRIPT_FAILED, f"the {board.NAME}'s image exec: {len(missing)} output lines still missing "
                                              f"or cut after {runs} execs ({bad_total} bad lines in all)",
                               tiles_done=n - len({t for t, _, _ in missing}))
                per = {}
                for t, o, c in missing:
                    per.setdefault(t, []).append([o, c])
                todo = [[t, oc] for t, oc in sorted(per.items())]
        finally:
            for k in range(n):
                p = os.path.join(tdir, f"{k}.bin")
                if os.path.exists(p):
                    os.remove(p)
        dtypes, tiles = req["output_dtype"], []
        for t in range(n):
            row = []
            for o in range(len(shapes)):
                code, np_name = OMV_DTYPES[dtypes[o]]
                vals = [v for c in range((sizes[o] + IMAGE_CHUNK - 1) // IMAGE_CHUNK) for v in chunks[(t, o, c)]]
                row.append({"shape": shapes[o], "dtype": np_name,
                            "b64": base64.b64encode(array.array(code, vals).tobytes()).decode("ascii")})
            tiles.append(row)
        return {"tiles": tiles, "mem_after_load": marks.get("mem_after_load"), "mem_after": marks.get("mem_after"),
                "lines": {"execs": runs, "bad": bad_total}}

    def _image_lines(self, board, out, chunks, sizes, req):
        """Each good NV line into `chunks`; returns (lines cut or bad, the NB markers). An NX line is input_differs."""
        n, want, bad, marks = int(req["tiles"]), list(req["tile_sha256"]), 0, {}
        for line in out.splitlines():
            if line.startswith("NV:"):
                try:
                    t, o, c, h, p = line[3:].split(",", 4)
                    t, o, c = int(t), int(o), int(c)
                    vals = json.loads(p)
                    whole = min(IMAGE_CHUNK, sizes[o] - c * IMAGE_CHUNK)
                    if hashlib.sha256(p.encode()).hexdigest()[:8] != h or len(vals) != whole or not 0 <= t < n:
                        raise ValueError
                except (ValueError, IndexError):
                    bad += 1
                    continue
                chunks[(t, o, c)] = vals
            elif line.startswith("NX:"):
                try:
                    x = json.loads(line[3:])
                except ValueError:
                    x = {"t": -1, "sha256": "?", "bytes": "?"}
                k = int(x.get("t", -1))
                raise Stop(INPUT_DIFFERS, f"tile {k + 1} of {n} on the {board.NAME} has sha256 {str(x.get('sha256'))[:16]}… "
                                          f"({x.get('bytes')} bytes read), the laptop sent "
                                          f"{want[k][:16] if 0 <= k < n else '?'}…: the board did not run it")
            elif line.startswith(MARK):
                try:
                    marks.update(json.loads(line[len(MARK):]))
                except ValueError:
                    pass
        return bad, marks

    def _image_fault(self, board, port, rc, out, n, missing):
        done = n - len({t for t, _, _ in missing})
        where = f"the {board.NAME}'s image exec: {done} of {n} tiles came back whole"
        words = out.strip()[-600:]
        if rc is None:
            raise Stop(NO_ANSWER, f"{where}; no end within its time. {words}", tiles_done=done)
        gone = not os.path.exists(port)
        try:
            in_dfu = board.in_dfu()
        except Stop:
            in_dfu = True
        if gone or in_dfu:
            raise Stop(BOARD_RESET, f"{where}, then it reset itself. Board output: {words}", tiles_done=done)
        raise Stop(SCRIPT_FAILED, f"{where} (exit {rc}): the board's own words: {words}", tiles_done=done)

    def n6_reset(self, req):
        rc, out = self.n6.run([self.n6.mpremote, "connect", self.n6.find(), "soft-reset"], TOOL_S)
        if rc != 0:
            raise Stop(NO_ANSWER, f"the N6 did not take a soft reset (exit {rc}): {out.strip()[-300:]}")
        return {"reset": True}

    def n6_hard_reset(self, req):
        """The card's last step (lead 2, after PR 123): `mpremote reset`, so the N6's own main.py runs again and the
        board is left as found. Nothing is asked of it afterwards (that would stop main.py again). A board in its
        bootloader is booted first (a read of alt 2 with -R, no write) when the laptop says our image is not on it
        (QE PR 130: a /rom card's board that reset itself); otherwise it is refused (a restore must come first).
        A board that reset itself is given SETTLE_S to answer on its port first (QE 11, card 8: the bootloader was
        looked for 0.5 s before it showed, and the board came back on its own 2.7 s after the drop)."""
        self.n6.settle()
        if self.n6.in_dfu():
            if not req.get("boot_if_in_bootloader"):
                raise Stop(NO_ANSWER, "the N6 is in its bootloader, not booted: run a restore-only card, which boots it")
            self.n6.boot()                           # no write: the model area is the backup's (nothing of ours there)
        rc, out = self.n6.run([self.n6.mpremote, "connect", self.n6.find(), "reset"], TOOL_S)
        if rc != 0:
            raise Stop(NO_ANSWER, f"the N6 did not take a hard reset (exit {rc}): {out.strip()[-300:]}")
        return {"hard_reset": True, "port": os.path.basename(self.n6.port or "")}

    # --- the AE3, the /flash route (S7 bite 5a, D82) ---
    def ae3_info(self, req):
        if self.ae3.in_dfu():
            return {"kind": "ae3", "state": "bootloader", "board_type": "AE3", "firmware": None, "mem_free": None,
                    "rom": None, "flash": None}
        found = self.ae3.script(INFO_SCRIPT)
        listing = self.ae3.listing()
        return {"kind": "ae3", **found, "port": os.path.basename(self.ae3.port or ""), "rom": self.ae3.rom(),
                "flash": listing["flash"], "flash_free": listing["flash_free"], "heap_free": listing["heap_free"],
                "model_area_bytes": 0}

    def ae3_load(self, req):
        """D82's /flash route: the file (checked on the Pi) goes to /flash only when it is under the AE3's free heap
        (gc.mem_free() before the copy) and fits /flash's free space, under a name of ours that is not there yet;
        then its size and sha256 are computed on the board. A Stop says whether anything was copied ("written").
        Bite 5b: route "romfs0" writes a whole image to ROMFS0 instead (`_romfs_load`)."""
        if req.get("route") == "romfs0":
            return self._romfs_load(self.ae3, req)
        name, flash_name = req["file"], req["flash_name"]
        path = self._n6_file(name, req["sha256"])
        if not FLASH_NAME.match(flash_name):
            raise Stop(LOAD_FAILED, f"refused: {flash_name!r} is not a name of ours (nb_*.tflite)", written=False)
        size = os.path.getsize(path)
        before = self.ae3.listing()
        if flash_name in before["flash"]:
            raise Stop(LOAD_FAILED, f"/flash/{flash_name} is already on the AE3 (an earlier card's end step did not "
                                    "run?): nothing was copied; remove it (mpremote rm) and run again", written=False)
        if size >= before["heap_free"]:
            raise Stop(LOAD_FAILED, f"{name} is {size:,} bytes, not under the AE3's free heap of "
                                    f"{before['heap_free']:,} (gc.mem_free()): ml.Model copies a /flash file into "
                                    "the heap, so it needs the ROMFS0 route (S7 bite 5b). Nothing was copied",
                       written=False, heap_free=before["heap_free"])
        need = -(-size // FAT_BLOCK) * FAT_BLOCK
        if need > before["flash_free"]:
            raise Stop(LOAD_FAILED, f"{name} needs {need:,} bytes of /flash, {before['flash_free']:,} are free: "
                                    "nothing was copied", written=False)
        rc, out = self.ae3.run([self.ae3.mpremote, "connect", self.ae3.find(), "cp", path, ":/flash/" + flash_name],
                               COPY_S)
        if rc != 0:
            raise Stop(LOAD_FAILED, f"mpremote cp to /flash/{flash_name} failed (exit {rc}): {out.strip()[-400:]}",
                       written=True)               # a part of it may be there: the laptop removes it
        got = self.ae3.file(flash_name)
        if got.get("size") != size or got.get("sha256") != req["sha256"]:
            raise Stop(READBACK, f"/flash/{flash_name} on the AE3 is {got.get('size')} bytes with sha256 "
                                 f"{str(got.get('sha256'))[:16]}…, the file is {size:,} bytes, {req['sha256'][:16]}…",
                       written=True)
        return {"loaded": [name], "route": "/flash", "flash_name": flash_name, "bytes": size,
                "board_sha256": got["sha256"], "heap_free": before["heap_free"], "flash_free": before["flash_free"],
                "port": os.path.basename(self.ae3.port or "")}

    def ae3_time(self, req):
        if req.get("rom_name") is not None:                     # bite 5b: a model in /rom (ours, or already there)
            if not ROM_NAME.match(req["rom_name"]):
                raise Stop(LOAD_FAILED, f"refused: {req['rom_name']!r} is not a /rom model name")
            return self._time(self.ae3, "/rom/" + req["rom_name"], req)
        if not FLASH_NAME.match(req["flash_name"]):
            raise Stop(LOAD_FAILED, f"refused: {req['flash_name']!r} is not a name of ours")
        return self._time(self.ae3, "/flash/" + req["flash_name"], req)

    def ae3_restore(self, req):
        """Bite 5b: the AE3's ROMFS0 put back (the backup's partition), as the N6's restore."""
        return self._romfs_restore(self.ae3, req)

    def ae3_remove(self, req):
        """Our files off /flash, each checked gone; the listing after is returned for the run record."""
        if not req["flash_names"]:                  # Q3: removed inside the exec; a fresh session lists /flash
            return {"removed": [], "flash": self.ae3.listing()["flash"]}
        left = {}
        for name in req["flash_names"]:
            left = self.ae3.remove(name)
        return {"removed": sorted(req["flash_names"]), "flash": left}

    def ae3_sessions(self, req):
        """Q0/Q1 (the session-hang probe): k short sessions, each a new soft-resetting `mpremote exec` asking
        omv.board_type(), with its duration, exit code and (on a failure) mpremote's own words; the first that does
        not answer stops the list (the card's stop rule: one stall is enough to count)."""
        k = int(req["k"])
        if not 1 <= k <= SESSION_MAX:
            raise Stop(LOAD_FAILED, f"refused: 1 to {SESSION_MAX} short sessions, not {k}")
        known = self.ae3.port and os.path.exists(self.ae3.port)
        port, done = (self.ae3.port if known else self.ae3.find()), []    # no extra session when the port is known
        for i in range(1, k + 1):
            t0 = time.monotonic()
            rc, out = self.ae3.exec(port, "import omv; print('NB:' + omv.board_type())", 20)
            row = {"i": i, "seconds": round(time.monotonic() - t0, 2), "rc": rc,
                   "ok": rc == 0 and (MARK + "AE3") in out}
            if not row["ok"]:
                row["words"] = self.ae3.masked(out.strip()[-600:])
            done.append(row)
            if not row["ok"]:
                raise Stop(NO_ANSWER, f"short session {i} of {k} did not answer (exit {rc}, {row['seconds']} s): "
                                      f"{row.get('words', '')[-300:]}", sessions=done)
        return {"sessions": done}

    def ae3_reset(self, req):
        rc, out = self.ae3.run([self.ae3.mpremote, "connect", self.ae3.find(), "soft-reset"], TOOL_S)
        if rc != 0:
            raise Stop(NO_ANSWER, f"the AE3 did not take a soft reset (exit {rc}): {out.strip()[-300:]}")
        return {"reset": True}

    def ae3_hard_reset(self, req):
        """The card's last step, as the N6's (D82d): `mpremote reset`, so the AE3's own main.py runs again. A board in
        its bootloader is not booted here (that is RESTORE.md's usbreset): it is a stop."""
        self.ae3.settle()
        if self.ae3.in_dfu():
            raise Stop(NO_ANSWER, "the AE3 is in its bootloader: `usbreset 37c5:96e3` boots it (RESTORE.md)")
        rc, out = self.ae3.run([self.ae3.mpremote, "connect", self.ae3.find(), "reset"], TOOL_S)
        if rc != 0:
            raise Stop(NO_ANSWER, f"the AE3 did not take a hard reset (exit {rc}): {out.strip()[-300:]}")
        return {"hard_reset": True, "port": os.path.basename(self.ae3.port or "")}

    def op_clock(self, req):
        """The Pi's clock, so the laptop can put the power rows on its own clock (QE 13, PR 176, nit 4)."""
        return {"time": time.time()}

    def op_power_start(self, req):
        return self.power.start(req)

    def op_power_stop(self, req):
        return self.power.stop(req)

    def op_hello(self, req):
        return {"agent": VERSION, "python": platform.python_version(), "machine": platform.machine(),
                "system": platform.platform(), "folder": self.folder, "runtime": self.runtime.name}

    def op_info(self, req):
        version = getattr(self.runtime, "version", lambda: self.runtime.name)()
        return {"kind": "pi", "firmware": platform.platform(), "runtime": version,
                "mem_free": proc_kib("/proc/meminfo", "MemAvailable"), "model_area_bytes": 0}

    def op_load(self, req):
        threads = int(req.get("threads", 1))
        self.loaded = {}
        self.mem_before_load = check_memory("a load")
        for name, want in sorted(req["files"].items()):
            path = os.path.join(self.models_dir, file_name(name))
            if not os.path.isfile(path):
                raise Stop(LOAD_FAILED, f"{name} is not in {self.models_dir}: the copy did not arrive")
            have = sha256(path)
            if have != want:
                raise Stop(READBACK, f"{name} on the Pi has sha256 {have[:16]}…, the laptop sent {want[:16]}…")
            try:
                self.loaded[name] = (self.runtime.open(path, threads), threads)
            except Exception as e:                     # the runtime's own words go back to the laptop
                raise Stop(LOAD_FAILED, f"{self.runtime.name} could not load {name}: {type(e).__name__}: {e}")
        self.mem_after_load = proc_kib("/proc/meminfo", "MemAvailable")
        return {"loaded": sorted(self.loaded), "route": "agent folder", "threads": threads,
                "io": {n: self.runtime.describe(m) for n, (m, _) in self.loaded.items()},
                "mem_free": proc_kib("/proc/meminfo", "MemAvailable"), "vm_hwm": proc_kib("/proc/self/status", "VmHWM")}

    def op_time(self, req):
        name, n = req["name"], int(req["n"])
        if name not in self.loaded:
            raise Stop(NOT_LOADED, f"{name} is not loaded on the Pi")
        if n < 1:
            raise Stop(LOAD_FAILED, "a window needs at least one inference")
        model, threads = self.loaded[name]
        check_memory("a window")
        for _ in range(WARMUPS):
            self.runtime.invoke(model)
        each, last = [], time.monotonic()
        for _ in range(n):
            t = time.perf_counter_ns()
            self.runtime.invoke(model)
            each.append((time.perf_counter_ns() - t) / 1e6)
            if len(each) < n and time.monotonic() - last >= ALIVE_S:     # none after the last: the answer follows
                self.alive(len(each))
                last = time.monotonic()
        return {"n": n, "warmups": WARMUPS, "threads": threads, "ms_mean": sum(each) / n, "ms_min": min(each),
                "ms_max": max(each), "mem_before_load": self.mem_before_load, "mem_after_load": self.mem_after_load,
                "mem_after": proc_kib("/proc/meminfo", "MemAvailable"), "vm_hwm": proc_kib("/proc/self/status", "VmHWM"),
                **({"ms_each": each} if req.get("each") else {})}     # the Pi keeps them anyway: no other script

    def op_infer(self, req):
        """D116: one prepared tile through a loaded model. The tile comes base64 in the request with its shape and
        sha256 (checked here first: input_differs); the raw output tensors go back base64 with shape and dtype, as
        the runtime returned them. Nothing is written on the Pi. Line sizes (QE PR 203): a 256 px tile is 196,608
        bytes, about 262 KB of base64 in its request line (416 px: about 692 KB); the nano's three outputs at 256 px
        come back as about 18 KB. The rig card times one tile."""
        name = req["name"]
        if name not in self.loaded:
            raise Stop(NOT_LOADED, f"{name} is not loaded on the Pi")
        hwc = [int(v) for v in req["tile_shape"]]
        raw = base64.b64decode(req["tile_b64"])
        have = hashlib.sha256(raw).hexdigest()
        if len(hwc) != 3 or hwc[2] != 3 or len(raw) != hwc[0] * hwc[1] * 3 or have != req["tile_sha256"]:
            raise Stop(INPUT_DIFFERS, f"the tile the Pi got ({len(raw):,} bytes, sha256 {have[:16]}…) is not the "
                                      f"{hwc} tile the laptop sent (sha256 {str(req['tile_sha256'])[:16]}…)")
        check_memory("an inference")
        model, _ = self.loaded[name]
        t = time.perf_counter_ns()
        try:
            outs = self.runtime.infer(model, raw, hwc)
        except Stop:
            raise
        except Exception as e:                     # the runtime's own words go back to the laptop
            raise Stop(LOAD_FAILED, f"{self.runtime.name} could not run {name} on the tile: {type(e).__name__}: {e}")
        return {"ms": (time.perf_counter_ns() - t) / 1e6, "input_sha256": have,
                "outputs": [{"shape": shape, "dtype": dtype, "b64": base64.b64encode(data).decode("ascii")}
                            for shape, dtype, data in outs]}

    def op_together(self, req):
        """S7 bite 6b: the Pi holds every loaded model in this one process at once (op_load opened them all); each is
        timed as op_time does. No peak of these models: the process's VmHWM (its high-water since it started) is
        kept apart as `process_hwm_bytes`, never as `peak_bytes` (QE 13, PR 174; D83i)."""
        names = list(req["names"])
        missing = [k for k in names if k not in self.loaded]
        if missing:
            raise Stop(NOT_LOADED, f"{', '.join(missing)} not loaded on the Pi")
        models = {k: self.op_time({"name": k, "n": req["n"]}) for k in names}
        return {"n": int(req["n"]), "warmups": WARMUPS, "mem_before": self.mem_before_load,
                "mem_low": min((t["mem_after"] for t in models.values() if t["mem_after"] is not None), default=None),
                "peak_bytes": None, "process_hwm_bytes": proc_kib("/proc/self/status", "VmHWM"),
                "models": {k: {x: t[x] for x in ("ms_mean", "ms_min", "ms_max")} for k, t in models.items()}}

    def op_sequence(self, req):
        """S7 bite 6b: every model closed, then each opened, timed and closed in turn, the whole timed. VmHWM is the
        process's peak since it started (it saw the models loaded together), so a sequence reports no peak."""
        names, n = list(req["names"]), int(req["n"])
        threads = next(iter(self.loaded.values()))[1] if self.loaded else int(req.get("threads", 1))
        self.loaded = {}
        steps, free, start = [], [], time.perf_counter_ns()
        for k in names:
            t0 = time.perf_counter_ns()
            try:
                self.loaded[k] = (self.runtime.open(os.path.join(self.models_dir, file_name(k)), threads), threads)
            except MemoryError as e:
                raise Stop(NO_ROOM, f"the Pi: {k} alone does not load: {e}")
            load_ms = (time.perf_counter_ns() - t0) / 1e6
            t = self.op_time({"name": k, "n": n})
            t0 = time.perf_counter_ns()
            self.loaded = {}
            unload_ms = (time.perf_counter_ns() - t0) / 1e6
            free += [t["mem_after"]] if t["mem_after"] is not None else []
            steps.append({"model": k, "load_ms": load_ms, "unload_ms": unload_ms,
                          **{x: t[x] for x in ("ms_mean", "ms_min", "ms_max")}})
        return {"n": n, "warmups": WARMUPS, "ms_total": (time.perf_counter_ns() - start) / 1e6, "steps": steps,
                "mem_before": self.mem_before_load, "mem_low": min(free, default=None), "peak_bytes": None}

    def op_reset(self, req):
        self.loaded = {}
        return {"reset": True}

    def _install(self, req):
        name = req.get("runtime", "litert")
        if name not in INSTALLS:
            raise Stop(INSTALL_FAILED, f"no install is defined for runtime {name!r}")
        spec = INSTALLS[name]
        venv = os.path.join(self.folder, spec["venv"])
        req_file = os.path.join(self.folder, spec["requirements"])
        if not os.path.isfile(req_file):
            raise Stop(INSTALL_FAILED, f"{spec['requirements']} is not in {self.folder}: copy the agent again")
        return spec, venv, req_file, os.path.join(venv, "installed.json")

    def op_install_status(self, req):
        spec, venv, req_file, record = self._install(req)
        try:
            with open(record) as f:
                done = json.load(f)
        except (OSError, ValueError):
            return {"ready": False, "venv": spec["venv"]}
        return {"ready": done.get("requirements_sha256") == sha256(req_file), "venv": spec["venv"], "installed": done}

    def op_install(self, req):
        """Build the runtime's environment (D89). Every write stays inside the agent's folder: the venv, pip's
        temporary files (TMPDIR) and no cache; pip reads no config file (the Pi's points at piwheels too)."""
        spec, venv, req_file, record = self._install(req)
        check_memory("an install")                    # pip on a 512 MB Pi (QE PR 113 nit 4)
        if os.path.isdir(venv):
            shutil.rmtree(venv)                       # a half-made environment from an earlier try
        tmp = os.path.join(self.folder, "tmp")
        os.makedirs(tmp, exist_ok=True)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.folder, "TMPDIR": tmp,
               "ORT_DISABLE_TELEMETRY": "1",
               "PIP_CONFIG_FILE": os.devnull, "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
               "PYTHONNOUSERSITE": "1"}
        py = os.path.join(venv, "bin", "python")
        steps = [("make the environment", [sys.executable, "-m", "venv", venv]),
                 ("install the pinned packages", [py, "-m", "pip", *PIP_ARGS, req_file])]
        for what, argv in steps:
            code, out = (fake_step(argv, venv) if FAKE_INSTALL else run_steps(argv, env, self.alive, self.folder))
            if code != 0:
                shutil.rmtree(venv, ignore_errors=True)
                hint = (" python3's venv module does not work here; D89: no apt, so the install stops"
                        if what == "make the environment" else "")
                raise Stop(INSTALL_FAILED, f"could not {what} (exit code {code}).{hint}\n{out}")
        listing = ("import json, importlib.metadata as m; print(json.dumps({d.metadata['Name']: [d.version, "
                   "d.metadata.get('License-Expression') or d.metadata.get('License') or ''] for d in m.distributions()}))")
        code, out = fake_step([py, "-c", listing], venv) if FAKE_INSTALL else run_steps([py, "-c", listing], env, self.alive, self.folder)
        packages = json.loads(out.strip().splitlines()[-1]) if code == 0 else {}
        done = {"runtime": req.get("runtime", "litert"), "venv": spec["venv"], "python": os.path.join(spec["venv"], "bin", "python"),
                "requirements_sha256": sha256(req_file), "packages": packages,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        with open(record, "w") as f:
            json.dump(done, f, indent=1)
        shutil.rmtree(tmp, ignore_errors=True)
        return {"built": True, "installed": done}

    def op_bye(self, req):
        return {"bye": True}


def fake_step(argv, venv):
    """--fake-install: the venv is a folder whose python is this one; pip and the listing are pretended."""
    if argv[1:3] == ["-m", "venv"]:
        os.makedirs(os.path.join(venv, "bin"), exist_ok=True)
        os.symlink(sys.executable, os.path.join(venv, "bin", "python"))
        return 0, ""
    if "-c" in argv:
        return 0, json.dumps({"ai-edge-litert": ["2.2.0", "Apache 2.0"]})
    return 0, "pretended: " + " ".join(argv[1:])


def masked_json(agent, obj):
    """An answer with no board serial and no by-id port name anywhere in it (its `port` fields included)."""
    return json.loads(agent.n6.masked(json.dumps(obj)))


def usb_resets(agent):
    """QE 14 on PR 270 (D126): a step whose board needed a USB reset says so in its own answer (the laptop keeps a time
    answer in timing.jsonl), so a window timed after a reset can be told apart. Each reset is reported once."""
    done = []
    for board in (agent.n6, agent.ae3):
        done += board.usb_resets
        board.usb_resets = []
    return {"usb_reset": True, "usb_resets": done} if done else {}


def serve(agent, lines, write):
    """Answer each request line; a request that cannot be read is answered too, never silently dropped."""
    for line in lines:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("not an object")
            rid = req.get("id")
        except ValueError:
            write({"id": None, "ok": False, "stop": LOAD_FAILED, "error": "the request is not a JSON object"})
            continue
        agent.alive = lambda done, rid=rid: write({"id": rid, "alive": True, "done": done})
        try:
            answer = {"id": rid, "ok": True, **agent.handle(req)}
            write(masked_json(agent, {**answer, **usb_resets(agent)}))
        except Stop as e:
            write({**e.extra, **usb_resets(agent), "id": rid, "ok": False, "stop": e.stop, "error": agent.n6.masked(str(e))})
        except Exception as e:                         # a fault in the agent itself: reported, the agent keeps going
            write({"id": rid, "ok": False, "stop": LOAD_FAILED, "error": f"agent fault: {type(e).__name__}: {e}"})
        if req.get("op") == "bye":
            return


def main(argv):
    global ALIVE_S
    folder = argv[1]
    opt = lambda name, default: argv[argv.index(name) + 1] if name in argv else default
    runtime = opt("--runtime", "litert")
    ALIVE_S = float(opt("--alive-s", ALIVE_S))
    FakeRuntime.ms = float(opt("--fake-ms", 0))          # tests only: how long one fake inference takes
    if "--fake-i2c" in argv:                             # tests only: a fake INA3221 with this manufacturer id
        FakeSMBus.manuf = int(opt("--fake-i2c", hex(INA_MANUF)), 0)
        PowerMonitor.smbus = FakeSMBus
    global FAKE_INSTALL
    FAKE_INSTALL = "--fake-install" in argv
    os.makedirs(os.path.join(folder, "models"), exist_ok=True)
    mpremote = os.path.expanduser("~/mpv/bin/mpremote")             # the Pi's mpremote (RESTORE.md)
    tools = {"mpremote": opt("--mpremote", mpremote if os.path.exists(mpremote) else "mpremote"),
             "dfu_util": opt("--dfu-util", "dfu-util"), "ports_glob": opt("--ports", N6_PORTS)}
    global PARTITION, BACK_S, SETTLE_S, TOOL_S, RAM_ROOT, LISTEN_S
    LISTEN_S = float(opt("--listen-s", LISTEN_S))                 # tests only
    RAM_ROOT = opt("--ram-root", "")                              # tests only: a scratch folder stands for /dev/shm
    TOOL_S = float(opt("--tool-s", TOOL_S))                       # tests only: a hang found in seconds
    PARTITION = int(opt("--partition", PARTITION))                # tests only: a small fake model area
    BACK_S = float(opt("--back-s", BACK_S))
    SETTLE_S = float(opt("--settle-s", SETTLE_S))

    def write(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    serve(Agent(folder, runtime, **tools), sys.stdin, write)


if __name__ == "__main__":
    main(sys.argv)

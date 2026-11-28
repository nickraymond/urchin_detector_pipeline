"""A fake AE3 for the bench agent's tests (S7 bite 5a): `python fake_ae3.py <state dir> mpremote|dfu-util <args>`.

It answers the command lines the agent's /flash route uses (mpremote exec / resume exec / cp / rm / reset, dfu-util -l)
over <state>/flash/, a folder that stands for the AE3's /flash. State files: `mode` (app | dfu), `faults.json`,
`calls.log` (one JSON argv per call), `heap` (gc.mem_free(), default 4,000,000), `session` (the timing's stages, as
the fake N6). Faults: cp_fails (n copies fail after writing half the file), corrupt_copy (n copies flip a byte),
rm_fails, rm_keeps (rm says done and leaves the file), reset_at_stage (the timing's stage k drops the board into its
bootloader), flash_free (bytes). A port whose name holds Pyboard (the N6) answers only "NB:N6".
"""

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.bench.agent.bench_agent import synthetic_bytes  # noqa: E402

ROM = {"fomo_face_detection.tflite": 37680, "person_detect.tflite": 244256}


class State:
    def __init__(self, d):
        self.d = Path(d)
        (self.d / "flash").mkdir(exist_ok=True)

    def get(self, name, default=""):
        p = self.d / name
        return p.read_text() if p.is_file() else default

    def put(self, name, text):
        (self.d / name).write_text(text)

    @property
    def faults(self):
        return json.loads(self.get("faults.json", "{}"))

    def take(self, fault):
        f = self.faults
        if f.get(fault, 0) > 0:
            f[fault] -= 1
            self.put("faults.json", json.dumps(f))
            return True
        return False


def flash_path(s, target):
    name = target.split(":/flash/", 1)[1] if target.startswith(":/flash/") else None
    return s.d / "flash" / name if name and "/" not in name else None


def stage(s, k, code):
    if k > 1 and s.get("session", "0") != str(k - 1):
        print(f"Traceback (most recent call last):\nNameError: name '{'ml' if k == 2 else 'm'}' isn't defined")
        return 1
    if s.faults.get("reset_at_stage") == k:
        s.put("mode", "dfu")
        print("Traceback (most recent call last):\nOSError: [Errno 5] Input/output error")
        return 1
    kind = ("model" if "ml.Model(" in code else "shape" if "m.input_shape" in code else "image" if "img.bytearray()" in code
            else "windows" if "ticks_us" in code else "predict" if "m.predict" in code else "import")
    answers = {"import": {"mem_before_load": int(s.get("heap", "4000000"))}, "shape": {"input_shape": [1, 8, 8, 3]},
               "predict": {}}
    if kind == "model":
        path = re.search(r"ml\.Model\('([^']+)'\)", code).group(1)
        f = s.d / "flash" / path[len("/flash/"):] if path.startswith("/flash/") else None
        if not f or not f.is_file():
            print(f"Traceback (most recent call last):\nOSError: [Errno 2] ENOENT {path}")
            return 1
        s.put("model", path)
        answers["model"] = {"mem_after_load": int(s.get("heap", "4000000")) - f.stat().st_size}
    if kind == "image":
        image = synthetic_bytes(8, 8, 3)
        answers["image"] = {"input_sha256": hashlib.sha256(image).hexdigest(), "input_bytes": len(image)}
    if kind == "windows":
        n = int(re.search(r"for _ in range\((\d+)\):\n    t = time", code).group(1))
        answers["windows"] = {"us_total": 26_400 * n, "us_min": 26_300, "us_max": 26_500, "mem_after": 3_000_000}
    s.put("session", str(k))
    print("NB:" + json.dumps({"stage": k, **answers[kind]}))
    return 0


def mpremote(s, args):
    port = args[1]
    if "Pyboard" in port:                              # the N6: answers who it is; nothing else may be asked of it
        print("NB:N6")
        return 0
    if s.get("mode", "app") != "app" or not Path(port).exists():
        print(f"mpremote: failed to access {port} (it may be in use by another program)")
        return 1
    resume = args[2:3] == ["resume"]
    rest = args[3:] if resume else args[2:]
    verb, files = rest[0], s.d / "flash"
    if not resume:
        s.put("session", "0")
    if verb in ("soft-reset", "reset"):
        return 0
    if verb == "cp":
        src, dst = Path(rest[1]), flash_path(s, rest[2])
        data = src.read_bytes()
        if s.take("cp_fails"):
            dst.write_bytes(data[:len(data) // 2])
            print("mpremote: cp: OSError: [Errno 5] EIO")
            return 1
        if s.take("corrupt_copy"):
            data = data[:-1] + bytes([data[-1] ^ 0xFF])
        dst.write_bytes(data)
        return 0
    if verb == "rm":
        f = flash_path(s, rest[1])
        if s.take("rm_fails"):
            print("mpremote: rm: OSError: [Errno 5] EIO")
            return 1
        if s.faults.get("rm_keeps"):
            return 0
        if f and f.is_file():
            f.unlink()
            return 0
        print(f"mpremote: rm: {rest[1]}: No such file or directory")
        return 1
    code = rest[1] if len(rest) > 1 else ""
    if code.count("'stage': ") > 1:                    # one exec: every stage in one script (the hang probe)
        ends = [code.index("\n", m.end()) + 1 if "\n" in code[m.end():] else len(code)
                for m in re.finditer(r"'stage': \d+", code)]
        start = 0
        for end in ends:
            part = code[start:end]
            k = int(re.search(r"'stage': (\d+)", part).group(1))
            if stage(s, k, part):
                return 1
            start = end
        return 0
    if "'stage': " in code:
        return stage(s, int(re.search(r"'stage': (\d)", code).group(1)), code)
    if "os.statvfs('/flash')" in code:
        used = sum(-(-f.stat().st_size // 4096) * 4096 for f in files.iterdir())
        free = int(s.faults.get("flash_free", 5_844_992 - used))
        print("NB:" + json.dumps({"heap_free": int(s.get("heap", "4000000")), "flash_free": free,
                                  "flash": {f.name: f.stat().st_size for f in files.iterdir()}}))
    elif "hashlib.sha256()" in code:
        f = s.d / "flash" / re.search(r"os\.stat\('/flash/([^']+)'\)", code).group(1)
        print("NB:" + json.dumps({"size": f.stat().st_size if f.is_file() else None,
                                  "sha256": hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None}))
    elif "os.listdir('/rom')" in code:
        print("NB:" + json.dumps(ROM))
    elif "firmware" in code:
        print("NB:" + json.dumps({"board_type": "AE3", "firmware": "fake AE3 5.0.1", "machine": "fake AE3",
                                  "mem_free": int(s.get("heap", "4000000"))}))
    elif "omv.board_type()" in code:
        print("NB:AE3")
    else:
        print("fake AE3: unknown script")
        return 1
    return 0


def dfu_util(s, args):
    if "-l" in args and s.get("mode", "app") == "dfu":
        print('Found DFU: [37c5:96e3] ver=0200, devnum=11, cfg=1, intf=0, path="1-1.2", alt=6, name="ROMFS0", '
              'serial="FAKE0AE3SERIAL"')
        return 0
    if "-l" in args:
        return 0
    s.put("dfu_written", "1")                          # the /flash route never writes over DFU: the tests check this
    return 1


def main(argv):
    s = State(argv[1])
    with open(s.d / "calls.log", "a") as f:
        f.write(json.dumps(argv[2:]) + "\n")
    return (mpremote if argv[2] == "mpremote" else dfu_util)(s, argv[3:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""A fake N6 for the bench agent's tests (S7 bite 4b): `python fake_n6.py <state dir> mpremote|dfu-util <args>`.

It answers the command lines the agent uses, as RESTORE.md and ml/README.md show them, over a small fake ROMFS0 held
in <state>/romfs0.bin. State files: `mode` (app | dfu | dead), `faults.json`, `calls.log` (one JSON argv per call).
State: an exec without `resume` clears what the timing's stages defined (mpremote soft-resets first), and a stage
whose predecessor's state is gone fails with a NameError (QE PR 130). Faults: csi_resets (the CSI stage takes the board into DFU), reset_at_stage (the timing's stage k drops the board into DFU), no_bootloader (machine.bootloader() leaves a board that shows nothing), write_fails (n writes fail), corrupt_write (n writes flip a byte), dead_unless_backup (a boot with anything
but backup.bin in ROMFS0 leaves the board answering nothing, neither serial nor DFU), time_fails, hide (a /rom name),
self_recovers [a, b] with reset_at_stage (card 8: the port drops, the bootloader shows a s later, then the board comes
back as its port by itself b s after the drop; a helper process does it, as the kernel would).
"""

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib  # noqa: E402

from app.bench import romfs  # noqa: E402
from tests import fake_images, fake_several  # noqa: E402
from app.bench.agent.bench_agent import synthetic_bytes  # noqa: E402

NAME = "N6"
SERIAL = "FAKE0N6SERIAL"


def dfu_list(path, serial):
    return "".join(f'Found DFU: [37c5:9206] ver=0102, devnum=13, cfg=1, intf=0, path="{path}", alt={a}, name="{n}", '
                   f'serial="{serial}"\n' for a, n in ((3, "ROMFS0"), (2, "FILESYSTEM"), (1, "FIRMWARE"), (0, "BOOTLOADER")))


class State:
    def __init__(self, d):
        self.d = Path(d)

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


RECOVER = """
import sys, time
from pathlib import Path
d, port, a, b = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
time.sleep(a)
(d / "mode").write_text("dfu")
time.sleep(b - a)
(d / "mode").write_text("app")
Path(port).touch()
"""


def mpremote(s, args):
    port = args[1]
    if s.get("mode", "app") == "app" and ("Pyboard" in port) == (NAME == "N6"):   # D116a: the image scripts, run
        done = fake_images.answer(s, args)
        if done is not None:
            return done
    code = args[-1] if args[-2:-1] == ["exec"] else ""
    if code.count("'stage': ") > 1:                    # one exec (D83e): every stage in one script, run in turn
        ends = [code.index("\n", m.end()) + 1 if "\n" in code[m.end():] else len(code)
                for m in re.finditer(r"'stage': \d+", code)]
        start = 0
        for k, end in enumerate(ends, 1):
            head = args[:-2] if k == 1 else [*args[:2], "resume"]   # no soft reset between the stages
            if mpremote(s, [*head, "exec", code[start:end]]):
                return 1
            start = end
        return 0
    resume = args[2:3] == ["resume"]
    rest = args[3:] if resume else args[2:]                         # `resume`: no soft reset (the timing's stages 2-6)
    verb = rest[0]
    code = rest[1] if len(rest) > 1 else ""
    if "OpenMV_Camera" in port:                       # the AE3: answers who it is, nothing else is asked of it
        print("NB:AE3")
        return 0
    if s.get("mode", "app") != "app":
        print(f"mpremote: failed to access {port} (it may be in use by another program)")
        return 1
    if not resume:
        s.put("session", "0")             # mpremote soft-resets the board before an exec without `resume`: state gone
    if verb in ("soft-reset", "reset"):
        return 0
    if "machine.bootloader()" in code:
        s.put("mode", "dead" if s.faults.get("no_bootloader") else "dfu")
        print("Traceback (most recent call last):\nOSError: [Errno 5] Input/output error")
        return 1
    entries, _ = romfs.decode((s.d / "romfs0.bin").read_bytes())
    rom = {e.name: len(e.data) for e in entries if e.name != s.faults.get("hide")}
    if "os.listdir('/rom')" in code:
        print("NB:" + json.dumps(rom))
    elif "'stage': " in code:
        k = int(re.search(r"'stage': (\d)", code).group(1))
        if k > 1 and s.get("session", "0") != str(k - 1):            # what the stage before defined is gone
            print("Traceback (most recent call last):\n  File \"<stdin>\", line 2, in <module>\n"
                  f"NameError: name '{'ml' if k == 2 else 'm'}' isn't defined")
            return 1
        if s.faults.get("hang_after_marker") == k:          # card 10: the marker comes, then the exec never ends
            print("NB:" + json.dumps({"stage": k, "mem_after_load": 25_577_776}), flush=True)
            import time
            time.sleep(30)
            return 0
        if s.faults.get("reset_at_stage") == k and s.faults.get("self_recovers"):   # card 8
            a, b = s.faults["self_recovers"]
            s.put("mode", "dead")
            Path(port).unlink()
            subprocess.Popen([sys.executable, "-c", RECOVER, str(s.d), port, str(a), str(b)], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("Traceback (most recent call last):\nOSError: [Errno 5] Input/output error")
            return 1
        if s.faults.get("reset_at_stage") == k:          # card 6: the board drops into its bootloader mid-script
            s.put("mode", "dfu")
            print("Traceback (most recent call last):\nOSError: [Errno 5] Input/output error")
            return 1
        several = fake_several.answer(s, code, 25_000_000, lambda p: 1000 if p[5:] in rom else None)
        if isinstance(several, str):
            print("Traceback (most recent call last):\n" + several)
            return 1
        if several is not None:                        # S7 bite 6b
            s.put("session", str(k))
            print("NB:" + json.dumps({"stage": k, **several}))
            return 0
        kind = ("csi" if "csi.CSI()" in code else "snap" if "csi0.snapshot()" in code else "model" if "ml.Model(" in code else "shape" if "m.input_shape" in code
                else "image" if "img.bytearray()" in code else "windows" if "ticks_us" in code
                else "predict" if "m.predict" in code else "import")
        if kind == "csi" and s.faults.get("csi_resets"):   # a camera stage that takes the board down
            s.put("mode", "dfu")
            print("Traceback (most recent call last):\nOSError: [Errno 5] Input/output error")
            return 1
        if kind == "model":
            name = re.search(r"ml\.Model\('/rom/([^']+)'\)", code).group(1)
            s.put("model", name)
            if name not in rom or s.faults.get("time_fails"):
                print("Traceback (most recent call last):\nOSError: Failed to load network")
                return 1
        answers = {"import": {"mem_before_load": 25_000_000}, "model": {"mem_after_load": 24_000_000},
                   "shape": {"input_shape": [1, 8, 8, 3]}, "predict": {}, "csi": {}, "snap": {}}
        if kind == "image":
            image = synthetic_bytes(8, 8, 3) + (b"!" if s.faults.get("input_differs") else b"")
            answers["image"] = {"input_sha256": hashlib.sha256(image).hexdigest(), "input_bytes": len(image)}
        if kind == "windows":
            n = int(re.search(r"for _ in range\((\d+)\):\n    t = time", code).group(1))
            answers["windows"] = {"us_total": 10_600 * n, "us_min": 10_500, "us_max": 10_700, "mem_after": 24_000_000}
            if "us_each" in code:                    # each inference kept (lead 6): every 100th is slow, as card 40's
                each = [57_800 if (i + 1) % 100 == 0 else 10_500 for i in range(n)]
                answers["windows"] = {"us_total": sum(each), "us_min": min(each), "us_max": max(each),
                                      "mem_after": 24_000_000, "us_each": each}
        s.put("kinds", s.get("kinds") + kind + " ")
        s.put("session", str(k))
        print("NB:" + json.dumps({"stage": k, **answers[kind]}))
    elif "import bm" in code:                          # D230: whose firmware (faults: bm, bmcam, whose_fails, whose)
        if s.faults.get("whose_fails"):
            print("Traceback (most recent call last):\nMemoryError:")
            return 1
        print("NB:" + json.dumps({"bm": s.faults.get("bm", "no module named 'bm'"), "bmcam": bool(s.faults.get("bmcam")),
                                  "board_type": "N6", "firmware": "3.4.0; OpenMV v5.0.1; MicroPython v1.28.0-64",
                                  "build": "v1.28.0-64 on 2026-09-05", "openmv": "5.0.1", **s.faults.get("whose", {})}))
    elif "firmware" in code:
        print("NB:" + json.dumps({"board_type": "N6", "firmware": "fake N6 5.0.1", "machine": "fake N6",
                                  "mem_free": 25_000_000}))
    elif "omv.board_type()" in code:
        print("NB:N6")
    else:
        print("fake N6: unknown script")
        return 1
    return 0


def dfu_util(s, args):
    serial = s.get("serial", SERIAL)
    if s.get("mode", "app") != "dfu" or ("-S" in args and args[args.index("-S") + 1] != serial):
        print("dfu-util: No DFU capable USB device available")
        return 74
    if "-l" in args and s.faults.get("dfu_access"):           # QE 13, card 37a: no udev rule for 37c5:9206
        print("dfu-util: Cannot open DFU device 37c5:9206 found on devnum 8 (LIBUSB_ERROR_ACCESS)")
        return 74
    if "-l" in args:
        print(dfu_list("1-1.3", serial) + (dfu_list("1-1.4", "SOMEONE_ELSE") if s.faults.get("two_devices") else ""))
        return 0
    alt = int(args[args.index("-a") + 1])
    part = s.d / "romfs0.bin"
    size = len(part.read_bytes())
    if "-D" in args:
        if alt != 3:
            s.put(f"alt{alt}_written", "1")               # the tests check this never happens
            return 0
        if s.take("write_fails"):
            print("dfu-util: Error during download")
            return 74
        data = Path(args[args.index("-D") + 1]).read_bytes()
        new = bytearray(data + b"\xff" * (size - len(data)))
        if s.take("corrupt_write"):
            new[100] ^= 0xFF
        part.write_bytes(bytes(new))
        print("Download done.")
        return 0
    if "-U" in args:
        out = Path(args[args.index("-U") + 1])
        if out.exists():
            print(f"dfu-util: Cannot open file {out} for writing")
            return 74
        out.write_bytes(part.read_bytes() + b"\x00" * 4 if alt == 3 else b"\x00" * 64)
        if "-R" in args:
            ok = not s.faults.get("dead_unless_backup") or part.read_bytes() == (s.d / "backup.bin").read_bytes()
            s.put("mode", "app" if ok else "dead")
            return 251                                    # RESTORE.md: exit 251 after -R is normal
        return 0
    return 1


def follow(s):
    """A board in its bootloader has no serial port; the port comes back when it runs again."""
    held, mode = s.d / "port.held", s.get("mode", "app")
    if mode == "dfu" and not held.exists():
        port = next(s.d.parent.glob("by-id/*Pyboard*N6*"), None)
        if port:
            s.put("port.name", str(port))
            port.rename(held)
    elif mode == "app" and held.exists():
        held.rename(s.get("port.name"))


def main(argv):
    s = State(argv[1])
    follow(s)
    with open(s.d / "calls.log", "a") as f:
        f.write(json.dumps(argv[2:]) + "\n")
    try:
        return (mpremote if argv[2] == "mpremote" else dfu_util)(s, argv[3:])
    finally:
        follow(s)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

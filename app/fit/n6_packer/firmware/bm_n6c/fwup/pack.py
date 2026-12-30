#!/usr/bin/env python3
"""pack.py -- make N6 firmware update files. Formats: fwup_core.h.

  pack.py update --new firmware.bin --sha <git sha> --version <text>
                 [--old <firmware.bin the node runs now>] --out <dir>
      Files for the Spotter's SD card. With --old, a delta (small, one file)
      that only installs on exactly that firmware. Without, the whole
      firmware packed, in as many parts as the link needs.
  pack.py model --tflite <compiled for the N6> --name <text> --classes 1,4
                [--family yolox] [--settings camera_settings.json] --out <dir>
      An ML model for the Spotter's SD card (model_core.h). --classes: the
      permanent class ids (docs/ML_CLASSES.md) in the model's output order.
      The .tflite is what the ST compiler made for the N6, as it would sit in
      /rom, not the one the training gives. --name: up to 64 characters; the
      file's header holds the first 23. --settings: how the camera should use
      the model (docs/MODEL_SETTINGS.md), checked and packed with it as it is.
  pack.py usb --loader loader.bin --new firmware.bin --sha .. --version ..
              --out <file>
      The image to flash over USB (DFU alt 1) once: loader + descriptor +
      firmware.

The delta needs `pip install bsdiff4` (only here, never on the node)."""
import argparse
import bz2
import hashlib
import json
import os
import re
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import mcuimg
from bmcam import modelsettings, sjson

SECTOR = 0x1000
EXEC_SIZE = 0x370000
STAGE_SIZE = 0x1D8000
DESC_AT = 0xF000          # from the start of the loader
EXEC_AT = 0x10000
MODEL_SLOT = 0x144000     # model_core.h
MODEL_LARGE = 0xC00000    # ... for a model that does not fit in a slot; the camera takes it
                          # typed by the Pi only, not by `bridge dfu`
MODEL_PARTS = 80          # what a camera's large area comes to; model_core.h has room for 96
MODEL_SIDE = 256          # pixels of a window: every model of ours takes 256x256
MODEL_ALIGN = 32          # what OpenMV's romfs_config.json gives its N6 models
SPOTTER_MAX = 2048000 - 1024   # the bridge's update area (2,048,000 B) less
                               # room for its own header
# The Spotter gives one file 60 s from the command on: from its card to the
# bridge, from there to the node, restart and confirmation. Measured on the
# bench (2026-12-22): 246,756 B took 27.8 s + 30.3 s, too long. 160 KiB is
# about 39 s.
PART_SIZE = 160 * 1024
# The last file to arrive also has to be unpacked, installed and confirmed in
# its 60 s, so it is a small one: up to this size an update is a single file,
# a larger one ends with a file of at most one sector.
SINGLE_MAX = 32 * 1024


def image(raw, git_sha, version):
    v = version.encode()[:23]
    return struct.pack("<II32s24s", len(raw), git_sha, hashlib.sha256(raw).digest(), v)


def crc(b):
    return struct.pack("<I", zlib.crc32(b))


def deflate(b):
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return c.compress(b) + c.flush()


def delta(old, new):
    """bsdiff's records in one stream, in the order the node uses them.
    Reads the standard BSDIFF40 file: header, then the bzip2 blocks of
    control records (3 x sign-and-size int64), diff bytes and extra bytes."""
    import bsdiff4
    f = bsdiff4.diff(old, new)
    if f[:8] != b"BSDIFF40":
        raise ValueError("bsdiff4 gave %r, want a BSDIFF40 file" % f[:8])
    n_ctrl, n_diff, size = struct.unpack_from("<QQQ", f, 8)
    if size != len(new):
        raise ValueError("bsdiff4 patch is for %d B, want %d" % (size, len(new)))
    ctrl = bz2.decompress(f[32:32 + n_ctrl])
    diff = bz2.decompress(f[32 + n_ctrl:32 + n_ctrl + n_diff])
    extra = bz2.decompress(f[32 + n_ctrl + n_diff:])

    def num(v):
        return -(v & (1 << 63) - 1) if v >> 63 else v

    out, d, e = [], 0, 0
    for rec in struct.iter_unpack("<QQQ", ctrl):
        x, y, seek = map(num, rec)
        out += [struct.pack("<IIi", x, y, seek), diff[d:d + x], extra[e:e + y]]
        d += x
        e += y
    out = b"".join(out)
    if undelta(old, out) != new:
        raise ValueError("the delta does not give the new firmware back")
    return out


def undelta(old, d):
    """What the node does with a delta (fwup_core.c unpack)."""
    out, at, pos = bytearray(), 0, 0
    while pos < len(d):
        x, y, seek = struct.unpack_from("<IIi", d, pos)
        pos += 12
        out += bytes((a + b) & 255 for a, b in zip(d[pos:pos + x], old[at:at + x]))
        out += d[pos + x:pos + x + y]
        pos += x + y
        at += x + seek
    return bytes(out)


def parts(new, git_sha, version, old=None, part_size=PART_SIZE,
          single_max=SINGLE_MAX):
    """-> list of files (bytes), each an MCUboot image for one `bridge dfu`."""
    if len(new) > EXEC_SIZE:
        raise ValueError("firmware is %d B, room for %d" % (len(new), EXEC_SIZE))
    packed = deflate(new if old is None else delta(old, new))
    if len(packed) > STAGE_SIZE:
        raise ValueError("packed firmware is %d B, room for %d" % (len(packed), STAGE_SIZE))
    return split(packed, 1, 0 if old is None else 1,
                 b"\0" * 32 if old is None else hashlib.sha256(old).digest(),
                 image(new, git_sha, version), git_sha, version, part_size, single_max)


def split(packed, kind, codec, base_sha, target, git_sha, version, part_size=PART_SIZE,
          single_max=SINGLE_MAX):
    """The files that carry `packed`: container header (fwup_part_t) and a
    piece each, inside an MCUboot image with Sofar's version note."""
    part_size = part_size // SECTOR * SECTOR
    if len(packed) <= single_max:
        cuts = [0, len(packed)]
    else:
        tail = (len(packed) - 1) // SECTOR * SECTOR
        cuts = list(range(0, tail, part_size)) + [tail, len(packed)]
    n = len(cuts) - 1
    most = MODEL_PARTS if kind == 2 else 32
    if n > most:
        raise ValueError("%d parts, at most %d" % (n, most))
    out = []
    for i in range(n):
        body = packed[cuts[i]:cuts[i + 1]]
        head = struct.pack("<IBBBBB3xIII", 0x5746364E, 1, kind, codec, n, i, cuts[i], len(body), len(packed))
        head += hashlib.sha256(packed).digest() + hashlib.sha256(body).digest() + base_sha + target
        f = mcuimg.wrap(head + crc(head) + body, git_sha, text=version)
        if len(f) > SPOTTER_MAX:
            raise ValueError("part of %d B, the bridge takes %d" % (len(f), SPOTTER_MAX))
        out.append(f)
    return out


# ---- models -----------------------------------------------------------------

def vint(v):
    """MicroPython's ROMFS number: 7 bits a byte, high bit = more follow."""
    out = [v & 0x7F]
    while v > 0x7F:
        v >>= 7
        out.insert(0, 0x80 | v & 0x7F)
    return bytes(out)


def record(kind, payload, at=None, align=1):
    """One ROMFS record (micropython/extmod/vfs_rom.c). With `at`, the offset
    it will sit at, its length field is padded so the payload is aligned."""
    head, size = vint(kind), vint(len(payload))
    pad = 0 if at is None else -(at + len(head) + len(size)) % align
    return head + b"\x80" * pad + size + payload


def romfs(files):
    """A ROM file system with these (name, bytes, alignment) files, whose
    offsets hold when it starts at an aligned address. As OpenMV's
    tools/mkromfs.py lays it out."""
    body = b""
    for name, data, align in files:
        name = vint(len(name)) + name.encode()
        at = 16 + len(body)                     # the header is padded to 16 B
        # The file record's head is padded to a fixed 8 B, so that the data's
        # place does not depend on the length it announces.
        inner = name + record(2, data, at + 8 + len(name), align)
        body += record(5, inner, 0, 8)
    if len(body) % 2:
        body += record(1, b"")
    return record(0x14A6B1, body, 0, 16)


def settings_of(raw):
    """A camera_settings.json's bytes -> what is in it; ValueError for what the camera does not take: the same reader."""
    if len(raw) > modelsettings.MOST:
        raise ValueError("%s: %d B, at most %d" % (modelsettings.NAME, len(raw), modelsettings.MOST))
    try:
        return sjson.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise ValueError("%s: %s" % (modelsettings.NAME, e))


def model_files(tflite, name, classes, family="yolox", settings=None):
    """-> (files for `bridge dfu`, model.json as a dict). settings: the bytes of a camera_settings.json."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        raise ValueError("model name %r: 1 to 64 of A-Z a-z 0-9 . _ -" % name)
    if not classes or len(set(classes)) != len(classes) or \
            not all(isinstance(c, int) and 0 < c < 65536 for c in classes):
        raise ValueError("classes %r: different whole numbers, 1 to 65535" % (classes,))
    md = hashlib.sha256(tflite).hexdigest()[:8]
    info = {"name": name, "md": md, "file": "model.tflite", "classes": list(classes), "family": family}
    files = [("model.json", json.dumps(info).encode(), 1), ("model.tflite", tflite, MODEL_ALIGN)]
    if settings is not None:
        modelsettings.check(settings_of(settings), classes, MODEL_SIDE)
        files.insert(1, (modelsettings.NAME, settings, 1))
    fs = romfs(files)
    if len(fs) > MODEL_LARGE:
        raise ValueError("model needs %d B, the camera has %d" % (len(fs), MODEL_LARGE))
    ident = int(md, 16)
    return split(fs, 2, 2, b"\0" * 32, image(fs, ident, name), ident, name[:23]), info


def descriptor(raw, git_sha, version):
    d = struct.pack("<I", 0x4436464E) + image(raw, git_sha, version)
    return d + crc(d)


def usb_image(loader, raw, git_sha, version):
    if len(loader) > DESC_AT:
        raise ValueError("loader is %d B, room for %d" % (len(loader), DESC_AT))
    if len(raw) > EXEC_SIZE:
        raise ValueError("firmware is %d B, room for %d" % (len(raw), EXEC_SIZE))
    out = loader.ljust(DESC_AT, b"\xff") + descriptor(raw, git_sha, version)
    return out.ljust(EXEC_AT, b"\xff") + raw


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("update", "usb"):
        s = sub.add_parser(name)
        s.add_argument("--new", required=True)
        s.add_argument("--sha", required=True, type=lambda t: int(t[:8], 16))
        s.add_argument("--version", required=True)
        s.add_argument("--out", required=True)
        if name == "usb":
            s.add_argument("--loader", required=True)
        else:
            s.add_argument("--old")
            s.add_argument("--name", default="n6fw")
            s.add_argument("--part-size", type=int, default=PART_SIZE)
    s = sub.add_parser("model")
    s.add_argument("--tflite", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--classes", required=True, type=lambda t: [int(c) for c in t.split(",")])
    s.add_argument("--family", default="yolox")
    s.add_argument("--out", required=True)
    s.add_argument("--settings", help="camera_settings.json for the package")
    s.add_argument("--file", default="n6m", help="start of the file names on the card")
    a = ap.parse_args()
    new = open(a.new, "rb").read() if a.cmd != "model" else None
    if a.cmd == "model":
        fs, info = model_files(open(a.tflite, "rb").read(), a.name, a.classes, a.family,
                               open(a.settings, "rb").read() if a.settings else None)
        os.makedirs(a.out, exist_ok=True)
        files = {os.path.join(a.out, "%s_%d.bin" % (a.file, i + 1)): f for i, f in enumerate(fs)}
        print("model %s: %s" % (a.name, json.dumps(info)))
        if len(a.name) > 23:
            print("the camera's 'n6: model:' lines and staging know it as %s: the same model packed again needs a name "
                  "that differs in these 23 characters" % a.name[:23])
        if a.settings:
            print("settings %s: %s" % (a.settings, hashlib.sha256(open(a.settings, "rb").read()).hexdigest()[:8]))
    elif a.cmd == "usb":
        files = {a.out: usb_image(open(a.loader, "rb").read(), new, a.sha, a.version)}
    else:
        old = open(a.old, "rb").read() if a.old else None
        fs = parts(new, a.sha, a.version, old, a.part_size)
        os.makedirs(a.out, exist_ok=True)
        files = {os.path.join(a.out, "%s_%d.bin" % (a.name, i + 1)): f
                 for i, f in enumerate(fs)}
    for path, data in files.items():
        with open(path, "wb") as f:
            f.write(data)
        print("%s %d B sha256 %s" % (path, len(data), hashlib.sha256(data).hexdigest()))


if __name__ == "__main__":
    main()

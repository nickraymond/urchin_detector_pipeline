#!/usr/bin/env python3
"""mcuimg.py -- wrap a payload in the image format the Spotter's
`bridge dfu` command reads: MCUboot header (image size, version + git SHA),
Sofar's version note, payload, SHA-256 trailer.

The note is needed: the Spotter reads the file on the SD card from the front
until it finds the note's magic number, and takes the version from it. A file
without one ends in "[ERROR] Error updating -3" and nothing reaches the node
(bench, 2026-12-21). It goes first, so the search is short.

Format: MCUboot bootutil/image.h. Checked against two Sofar images (the
mote's bm_mote_v1.0-native_serial_bridge-dbg.elf.dfu.bin and the Spotter's
v2.16.11-3 update.bin): same header size (0x200) and the same place for the
git SHA (ih_ver.iv_build_num). Note: bm_protocol src/lib/common/version.h
(versionNote_t) and cmake/git_version.cmake; same bytes in both images.
"""
import hashlib
import struct

IMAGE_MAGIC = 0x96F3B83D
HEADER_SIZE = 0x200
TLV_INFO_MAGIC = 0x6907
TLV_SHA256 = 0x10
_HDR = "<IIHHIIBBHII"   # magic load hdr prot img flags major minor rev build pad

NOTE_SIZE = 0x100      # the note and zeros up to here, then the payload
NOTE_MAGIC = 0xDF7F9AFDEC06627C


def note(git_sha, version, text):
    """Sofar's versionNote_t. hwVersion 0 = any; flags 1 = engineering."""
    s = text.encode()[:95]
    info = struct.pack("<QIBBBBIH96s", NOTE_MAGIC, git_sha, *version, 0, 1, len(s), s)
    return (struct.pack("<III8s", 8, len(info), 0x10, b"VERSION") + info
            ).ljust(NOTE_SIZE, b"\0")


def wrap(payload, git_sha, version=(0, 1, 0), text="n6"):
    """The MCUboot image (bytes) carrying the note and `payload`."""
    major, minor, rev = version
    payload = note(git_sha, version, text) + payload
    head = struct.pack(_HDR, IMAGE_MAGIC, 0, HEADER_SIZE, 0, len(payload), 0,
                       major, minor, rev, git_sha, 0)
    head += b"\xff" * (HEADER_SIZE - len(head))
    body = head + payload
    tlv = struct.pack("<BBH", TLV_SHA256, 0, 32) + hashlib.sha256(body).digest()
    return body + struct.pack("<HH", TLV_INFO_MAGIC, 4 + len(tlv)) + tlv


def parse(image):
    """Header fields, payload and whether the SHA-256 trailer matches.
    Raises ValueError on anything that is not an MCUboot image."""
    if len(image) < 32:
        raise ValueError("mcuimg: %d bytes is shorter than a header" % len(image))
    (magic, _load, hdr, prot, size, flags, major, minor, rev, build,
     _pad) = struct.unpack_from(_HDR, image)
    if magic != IMAGE_MAGIC:
        raise ValueError("mcuimg: magic %08x, want %08x" % (magic, IMAGE_MAGIC))
    end = hdr + size
    if end + 4 > len(image):
        raise ValueError("mcuimg: image cut short (%d of %d bytes)" % (len(image), end))
    off = end + prot
    tmagic, total = struct.unpack_from("<HH", image, off)
    if tmagic != TLV_INFO_MAGIC or off + total > len(image):
        raise ValueError("mcuimg: bad trailer")
    sha_ok = None
    pos = off + 4
    while pos + 4 <= off + total:
        kind, n = struct.unpack_from("<HH", image, pos)
        if kind == TLV_SHA256:
            sha_ok = image[pos + 4:pos + 4 + n] == hashlib.sha256(image[:off]).digest()
        pos += 4 + n
    return {"version": (major, minor, rev), "git_sha": build, "flags": flags,
            "payload": image[hdr + NOTE_SIZE:end], "sha_ok": sha_ok}

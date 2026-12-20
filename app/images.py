"""One helper for every pixel read of a frame (DESIGN D27): applies the EXIF orientation, so
SAM, the masks and the pages all see the same upright image. Still images stay byte-for-byte
copies on disk (D21); only what is read from them is turned upright."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def open_upright(path: Path) -> Image.Image:
    """The decoded image, turned upright by its EXIF orientation (no-op without one)."""
    with Image.open(path) as im:
        im.load()
        return ImageOps.exif_transpose(im)


def upright(im: Image.Image) -> Image.Image:
    """The same for an image that is already open."""
    return ImageOps.exif_transpose(im)


def upright_size(path: Path) -> tuple[int, int]:
    """(width, height) of the upright image, from the file's header alone."""
    with Image.open(path) as im:
        turned = im.getexif().get(0x0112) in (5, 6, 7, 8)
        return (im.height, im.width) if turned else im.size

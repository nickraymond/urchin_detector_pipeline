"""Urchin Detector app icon (Nick, 2026-12-12: "a fun urchin icon in my brand colors").

Writes icon_v1.svg and icon_v2.svg beside this file. Colours from docs/STYLE_GUIDE.md: urchin #e0218a,
sea star violet #7c3aed, Fuchsia #c026d3, teal #0f9f8c, ground #f3f3f5, ink #141414. Square edges (style rule 1).
make_launchers.sh turns the 1024 px PNG of each into the .icns that macOS shows in Launchpad and the Dock.

    python tools/launcher/icon.py
"""

from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
URCHIN, VIOLET, FUCHSIA, TEAL, GROUND, INK = "#e0218a", "#7c3aed", "#c026d3", "#0f9f8c", "#f3f3f5", "#141414"


def spines(cx: float, cy: float, r_in: float, r_out: float, n: int, width: float, colour: str, phase: float) -> str:
    out = []
    for i in range(n):
        a = phase + 2 * math.pi * i / n
        # every third spine a little longer: a hand-drawn, wobbly urchin rather than a gear
        r2 = r_out * (1.08 if i % 3 == 0 else 1.0)
        x0, y0 = cx + r_in * math.cos(a), cy + r_in * math.sin(a)
        x1, y1 = cx + r2 * math.cos(a), cy + r2 * math.sin(a)
        out.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{colour}" '
                   f'stroke-width="{width}" stroke-linecap="square"/>')
    return "\n".join(out)


def svg(version: str) -> str:
    cx, cy = 500, 500
    badge = TEAL if version == "v2" else INK
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
<rect x="100" y="100" width="824" height="824" fill="{GROUND}"/>
<rect x="100" y="100" width="824" height="824" fill="none" stroke="#dcdce1" stroke-width="6"/>
{spines(cx, cy, 120, 300, 28, 14, VIOLET, 0.11)}
{spines(cx, cy, 110, 255, 28, 16, FUCHSIA, 0.0)}
{spines(cx, cy, 100, 215, 14, 18, URCHIN, 0.22)}
<circle cx="{cx}" cy="{cy}" r="150" fill="{URCHIN}"/>
<circle cx="{cx - 30}" cy="{cy - 40}" r="150" fill="{FUCHSIA}" opacity="0.35"/>
<circle cx="{cx}" cy="{cy}" r="150" fill="none" stroke="{INK}" stroke-width="10"/>
<circle cx="{cx - 52}" cy="{cy - 12}" r="30" fill="#ffffff"/>
<circle cx="{cx + 52}" cy="{cy - 12}" r="30" fill="#ffffff"/>
<circle cx="{cx - 44}" cy="{cy - 4}" r="15" fill="{INK}"/>
<circle cx="{cx + 60}" cy="{cy - 4}" r="15" fill="{INK}"/>
<path d="M {cx - 40} {cy + 50} Q {cx} {cy + 85} {cx + 40} {cy + 50}" fill="none" stroke="{INK}" stroke-width="10" stroke-linecap="square"/>
<rect x="744" y="804" width="180" height="120" fill="{badge}"/>
<text x="834" y="888" font-family="SF Mono, Menlo, monospace" font-size="72" font-weight="700" fill="#ffffff" text-anchor="middle">{version}</text>
</svg>
"""


def main() -> None:
    for v in ("v1", "v2"):
        (HERE / f"icon_{v}.svg").write_text(svg(v))
        print(HERE / f"icon_{v}.svg")


if __name__ == "__main__":
    main()

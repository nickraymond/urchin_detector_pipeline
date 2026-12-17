"""Read config.local.toml. Never raises: every problem becomes a plain message with a fix,
which the dashboard shows in the browser (SPEC constraint 7: the terminal only starts the app)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from app.bench import units as bench_units
from app.cloud import settings as cloud_settings

DEFAULT_PATH = Path("config.local.toml")
DEFAULT_TOOLS_DIR = Path.home() / "NereusData" / "urchin_detector_pipeline" / "tools"


@dataclass
class Config:
    path: Path
    data_dir: Path | None = None
    video_roots: list[Path] = field(default_factory=list)
    outside_data_dir: Path | None = None   # Build 2: public datasets for pre-training (S8)
    # Build 2's tool environments (D51): on the laptop's own disk, never the exFAT SSD
    tools_dir: Path = DEFAULT_TOOLS_DIR
    fit: dict = field(default_factory=dict)   # the [fit] table as written (app/fit/convert.py reads it)
    bench: bench_units.Bench = field(default_factory=bench_units.Bench)   # S7: [bench] units (D81)
    # S9 bite 7b (D99): data folders whose bench runs give ms per tile (read only); empty = the app's own data folder
    bench_data_dirs: list[Path] = field(default_factory=list)
    # Build 4: the [cloud] table (dashboard address, staff key file); absent = Import and Publish are off
    cloud: cloud_settings.Cloud = field(default_factory=cloud_settings.Cloud)
    problems: list[str] = field(default_factory=list)   # the app cannot work until these are fixed
    warnings: list[str] = field(default_factory=list)   # the app works; some folders are missing

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def bench_dirs(self) -> list[Path]:
        """Where the combined view reads bench runs (D99 (1)): the setting, else the app's own data folder."""
        return self.bench_data_dirs or ([self.data_dir] if self.data_dir else [])


def load(path: Path = DEFAULT_PATH) -> Config:
    path = Path(path).expanduser().absolute()
    cfg = Config(path=path)
    if not path.is_file():
        cfg.problems.append(
            f"Settings file not found: {path}. Fix: in the repo folder run "
            "`cp config.example.toml config.local.toml`, set data_dir and video_roots in it, "
            "then reload this page.")
        return cfg
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except (tomllib.TOMLDecodeError, OSError) as e:
        cfg.problems.append(f"Cannot read {path}: {e}. Fix: compare it with config.example.toml.")
        return cfg

    data_dir = raw.get("data_dir")
    if not isinstance(data_dir, str) or not data_dir.strip():
        cfg.problems.append(f"{path.name} has no data_dir. Fix: set data_dir to a folder "
                            "outside the repo, for example on the SSD.")
    else:
        cfg.data_dir = Path(data_dir).expanduser()
        # Never create data_dir: if the SSD is unplugged, /Volumes/<SSD> is missing and creating
        # the folder would write to the laptop's own disk instead.
        if not cfg.data_dir.is_dir():
            cfg.problems.append(
                f"Data folder not found: {cfg.data_dir}. Fix: plug in the SSD, or create the "
                f"folder, or correct data_dir in {path.name}; then reload this page.")

    tools = raw.get("tools_dir")
    if tools is not None:
        if isinstance(tools, str) and tools.strip():
            cfg.tools_dir = Path(tools).expanduser()
        else:
            cfg.warnings.append(f"tools_dir in {path.name} must be a folder path; using {cfg.tools_dir}.")

    if isinstance(raw.get("fit"), dict):
        cfg.fit = raw["fit"]
    cfg.bench = bench_units.parse(raw.get("bench"))
    cfg.warnings.extend(cfg.bench.problems)
    cfg.cloud = cloud_settings.parse(raw.get("cloud"))
    cfg.warnings.extend(cfg.cloud.problems)
    ev = raw.get("evaluate", {})
    dirs = ev.get("bench_data_dirs", []) if isinstance(ev, dict) else None
    if not isinstance(dirs, list) or not all(isinstance(d, str) and d.strip() for d in dirs):
        cfg.warnings.append(f"[evaluate] bench_data_dirs in {path.name} must be a list of folder paths; the combined "
                            "view reads the app's own data folder only.")
    else:
        cfg.bench_data_dirs = [Path(d).expanduser() for d in dirs]
        cfg.warnings.extend(f"[evaluate] bench_data_dirs: {d} is not a folder; its bench runs are not read."
                            for d in cfg.bench_data_dirs if not d.is_dir())

    roots = raw.get("video_roots", [])
    if isinstance(roots, str):
        roots = [roots]
    if not isinstance(roots, list) or not all(isinstance(r, str) for r in roots):
        cfg.problems.append(f"video_roots in {path.name} must be a list of folder paths, "
                            'for example ["/Volumes/SSD/videos"].')
        roots = []
    cfg.video_roots = [Path(r).expanduser() for r in roots]
    outside = raw.get("outside_data_dir")
    if isinstance(outside, str) and outside.strip():
        cfg.outside_data_dir = Path(outside).expanduser()
        if not cfg.outside_data_dir.is_dir():
            cfg.warnings.append(f"Outside data folder not found: {cfg.outside_data_dir}. "
                                f"Correct outside_data_dir in {path.name}, or remove the line.")
    elif outside is not None:
        cfg.warnings.append(f"outside_data_dir in {path.name} must be a folder path; ignored.")
    elif cfg.data_dir and (Path(cfg.data_dir) / "outside_data").is_dir():
        # Nick, 2026-12-08: the Dataset page makes <data_dir>/outside_data and opens it; once there it is the folder
        cfg.outside_data_dir = Path(cfg.data_dir) / "outside_data"
    for r in cfg.video_roots:
        if not r.is_dir():
            cfg.warnings.append(f"Video folder not found: {r}. Plug in the SSD or correct "
                                f"video_roots in {path.name}.")
    return cfg

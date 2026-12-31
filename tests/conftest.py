"""Lead call (lead 2, 2026-11-28): no test may start ONNX Runtime with its telemetry on. ONNX Runtime's official
builds send telemetry to Microsoft by default (its Privacy.md); `ORT_DISABLE_TELEMETRY=1` before it starts stops it.
Set here, before any test module is imported, as well as in `app/__init__.py`."""

import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

# TRACKER S7 (QE PR 123, QE PR 145 nit 3): no test may reach the rig's tools from PATH. A test that wants one passes a
# fake tool's path (tests/fake_n6.py, tests/fake_ae3.py). Shims for them go first on PATH for the whole run, child
# processes (job workers, the bench agent) included: each refuses with exit 97 and is logged, and the test that
# reached one fails, naming the command.
import stat  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

RIG_TOOLS = ("ssh", "scp", "mpremote", "dfu-util", "usbreset")
TOOL_GUARD = Path(tempfile.mkdtemp(prefix="urchin-test-tool-guard-"))
for _tool in RIG_TOOLS:
    _p = TOOL_GUARD / _tool
    _p.write_text(f'#!/bin/sh\necho "{_tool} $*" >> "{TOOL_GUARD}/reached.log"\n'
                  f'echo "test guard: {_tool} from PATH is refused in tests; pass a fake tool" >&2\nexit 97\n')
    _p.chmod(_p.stat().st_mode | stat.S_IEXEC)
os.environ["PATH"] = str(TOOL_GUARD) + os.pathsep + os.environ.get("PATH", "")


def _reached() -> str:
    p = TOOL_GUARD / "reached.log"
    return p.read_text() if p.exists() else ""


@pytest.fixture(autouse=True)
def no_rig_tool_from_path():
    before = len(_reached())
    yield
    new = _reached()[before:].strip()
    if new:
        pytest.fail(f"this test reached a rig tool from PATH: {new.splitlines()[:3]} (use a fake tool's path)")


@pytest.fixture(autouse=True)
def no_real_look_model(monkeypatch):
    """No test runs DINOv2 (D250), also where its weights are installed: only a stand-in set by the test counts."""
    from app.annotate import look
    monkeypatch.setattr(look, "installed", lambda: bool(look.MODEL_HOOK))

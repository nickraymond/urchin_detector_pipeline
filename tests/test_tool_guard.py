"""The suite-wide guard (tests/conftest.py): the rig's tools on PATH are the test shims, which refuse."""

import shutil
import subprocess

from tests.conftest import RIG_TOOLS, TOOL_GUARD


def test_every_rig_tool_on_path_is_the_guard_shim():
    for tool in RIG_TOOLS:
        assert shutil.which(tool) == str(TOOL_GUARD / tool)


def test_a_shim_refuses_and_logs(tmp_path):
    # run the shim with its log redirected, so this test does not trip the guard itself
    shim = (TOOL_GUARD / "ssh").read_text().replace(str(TOOL_GUARD / "reached.log"), str(tmp_path / "log"))
    (tmp_path / "ssh").write_text(shim)
    r = subprocess.run(["sh", str(tmp_path / "ssh"), "-G", "benchpi"], capture_output=True, text=True)
    assert r.returncode == 97 and "refused in tests" in r.stderr
    assert (tmp_path / "log").read_text() == "ssh -G benchpi\n"

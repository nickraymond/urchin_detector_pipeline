"""S7, card 37 (Lead call, lead 6): a per-unit N6 base in [bench]. A unit with one builds our ROMFS0 image on its
entries and its end step writes exactly it back; a unit without one keeps the rig's base and D82g's stock end.
Fake N6 only; made-up unit names, paths and digests."""


from pathlib import Path

import pytest

from app.bench import card, riglog, romfs
from app.bench import run as runs
from app.bench.board import open_board
from app.bench.n6_board import N6Board
from app.bench.transport import LocalTransport
from app.bench.units import parse
from app.jobctl import JobError
from tests.test_bench_n6 import P, only_alt3_written, rig  # noqa: F401  (rig is the fixture)

SHA = "ab" * 32


def bench(base=None, **unit):
    u = {"ssh_host": "unitx", "cameras": ["n6"], **unit}
    if base is not None:
        u["n6_base"] = base
    return parse({"field_units": ["field-pi"], "n6_dfu_serial": "ABCDEF0123456789", "units": {"unitx": u}})


BASE = {"path": "~/NereusData/unitx/n6_ROMFS0_partB.bin", "sha256": SHA, "firmware": "v5.0.0"}


def test_n6_base_is_parsed_per_unit_and_checked():
    b = bench(BASE)
    base = b.unit("unitx").n6_base
    assert base.sha256 == SHA and base.firmware == "v5.0.0" and base.path.endswith("NereusData/unitx/n6_ROMFS0_partB.bin")
    assert not base.path.startswith("~") and not b.problems
    assert bench().unit("unitx").n6_base is None                          # the rig's base, unchanged
    for bad, why in (({**BASE, "sha256": "xyz"}, "64 lowercase hex"), ({"path": "p", "sha256": SHA}, "each given"),
                     ({**BASE, "firmware": " "}, "each given"), ("p", "must be a table")):
        b = bench(bad)
        assert "unitx" not in b.units and any(why in p for p in b.problems), (bad, b.problems)
    b = bench({**BASE, "path": str(Path(__file__).resolve().parent / "partB.bin")})       # QE 14 nit: not in git
    assert "unitx" not in b.units and any("outside the repository" in p for p in b.problems)
    b = bench(BASE, cameras=["ae3"])
    assert "unitx" not in b.units and any("with an N6" in p for p in b.problems)


def test_open_board_builds_on_the_units_base_and_ends_on_it(tmp_path):
    b = bench(BASE)
    board = open_board(b.unit("unitx"), "n6", tmp_path, bench=b, restore_to="stock")       # the card's default
    assert board.restore_to == "backup" and board.backup_sha256 == SHA
    assert str(board.backup_path) == b.unit("unitx").n6_base.path
    assert board.base_label == "unitx's own N6 base (v5.0.0, n6_ROMFS0_partB.bin)"
    rig_unit = bench()                                                     # the bench rig's present behavior
    board = open_board(rig_unit.unit("unitx"), "n6", tmp_path, bench=rig_unit)
    assert board.restore_to == "stock" and board.base_label == "the backup"


def test_fake_n6_load_and_end_on_the_units_own_base(rig):  # noqa: F811
    b, state = rig["board"], rig["state"]
    own = N6Board(b.unit, rig["data"], LocalTransport(rig["tmp"] / "agent", extra=rig["extra"], timeout_s=30),
                  work_dir=rig["tmp"] / "run", backup=rig["backup"], backup_sha256=b.backup_sha256, partition=P,
                  dfu_serial="FAKE0N6SERIAL", restore_to="backup", base_label="unitx's own N6 base (v5.0.0, partB.bin)",
                  base_firmware="v5.0.0")
    base_entries = romfs.decode(rig["partition"])[0]
    own.load(rig["model"])
    written = romfs.decode((state / "romfs0.bin").read_bytes())[0]
    assert written[:len(base_entries)] == base_entries and written[-1].data == rig["model"].path.read_bytes()
    done = own.restore()
    own.close()
    assert done["target"] == "unitx's own N6 base (v5.0.0, partB.bin)"
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and only_alt3_written(state)
    rows = [r for r in riglog.read(rig["data"]) if r["what"] != "copy the bench agent"]       # newest first
    assert rows[0]["what"] == "restore ROMFS0 from unitx's own N6 base (v5.0.0, partB.bin) (DFU alt 3)"
    own = f"{b.unit.name}'s own N6 base ({rig['backup']}, sha256 {b.backup_sha256[:16]}…, firmware v5.0.0)"
    for r in rows:                         # QE 14 (PR 180): the write's and the restore's undo name the unit's base
        assert own in r["undo"] and "not RESTORE.md's rig backup" in r["undo"], r
    assert rows[-1]["undo"].startswith("write ") and rows[0]["undo"].startswith("none needed: this writes ")
    assert "RESTORE.md \"N6: restore a partition\"" in b._undo()                  # the rig's base: unchanged


FORM = {"question": "q", "unit": "unitx", "board": "n6", "windows": "3", "n": "50", "cost_minutes": "5",
        "pass_bar": "p", "written_by": "lead", "stop_rules": "a rule\n" + card.RESTORE_RULE}


def test_card_records_the_base_refuses_stock_and_run_checks_it_again(tmp_path):
    (tmp_path / "m.tflite").write_bytes(b"model")
    b = bench(BASE)
    c = card.build(tmp_path, b, {**FORM, "models": "m.tflite"})
    assert c["n6_base"] == b.unit("unitx").n6_base.record()                # a timing card on its own base is fine
    r = card.build(tmp_path, b, {**FORM, "restore_only": "on"})
    assert r["restore_to"] == "backup" and "unitx's own N6 base (v5.0.0)" in r["frames"]
    with pytest.raises(card.CardError, match="ends on its own base"):
        card.build(tmp_path, b, {**FORM, "restore_only": "on", "restore_to": "stock"})
    assert "n6_base" not in card.build(tmp_path, bench(), {**FORM, "models": "m.tflite"})   # the rig's base

    class Cfg:
        data_dir, path = tmp_path, tmp_path / "c.toml"
    n = card.save(tmp_path, c)
    card.review(tmp_path, n, "qe")
    Cfg.bench = bench({**BASE, "sha256": "cd" * 32})                       # the base changed after the card
    with pytest.raises(JobError, match="N6 base in \\[bench\\] changed since the card was written"):
        runs.params(Cfg, n)
    Cfg.bench = b
    assert runs.params(Cfg, n)["card"] == n

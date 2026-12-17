"""The calibration file and its writer (``firmware.stm.calibration_file``, P3a A5)."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from firmware.stm import calibration_file as calfile

STAMP = {"date": "2026-12-17T00:00:00Z", "commit": "abc1234", "run_log": None}
NOW = dt.datetime(2026, 12, 17, 15, 4, 5, 123456, tzinfo=dt.timezone.utc)


def doc(**joints: int) -> dict[str, Any]:
    """A document with joints ``j1_2=150`` meaning joint "1.2" at 150 mV."""
    return {
        "schema": 1,
        "joints": {k[1:].replace("_", "."): {**STAMP, "saved_vref_mv": v} for k, v in joints.items()},
        "types": {},
        "units": {},
    }


def write(path: Path, value: Any) -> bytes:
    raw = (value if isinstance(value, str) else json.dumps(value)).encode()
    path.write_bytes(raw)
    return raw


def store(path: Path | None, **kw: Any) -> calfile.CalibrationStore:
    kw.setdefault("provenance", lambda: {"commit": "f00dfeed", "run_log": "/var/log/krabby/run-1"})
    kw.setdefault("utcnow", lambda: NOW)
    return calfile.CalibrationStore(None if path is None else str(path), **kw)


def joint(record: dict[str, Any], vref: int) -> calfile.Change:
    return calfile.Change("joints", record, {"saved_vref_mv": vref})


# --- reading ---------------------------------------------------------------------------------


def test_dac_code_matches_the_boards_integer_formula():
    assert calfile.vref_dac_code(100) == 125  # the boards' default VREF
    assert calfile.vref_dac_code(1) == (4096 * 101 + 165000) // 330000
    assert calfile.vref_dac_code(3000) == (3000 * 4096 * 101 + 165000) // 330000


def test_unset_and_missing_commission_nothing(tmp_path):
    for path in (None, "", "  "):
        loaded = calfile.load(path)
        assert loaded.state == "unset" and loaded.calibration.joints == {}
    loaded = calfile.load(tmp_path / "nope.json")
    assert loaded.state == "missing" and loaded.calibration.joints == {} and loaded.warning is None


def test_ok_file_lists_its_joints(tmp_path):
    path = tmp_path / "calibration.json"
    raw = write(path, doc(j1_2=150, j6_3=100))
    loaded = calfile.load(path)
    assert loaded.state == "ok" and loaded.warning is None
    assert set(loaded.calibration.joints) == {(1, 2), (6, 3)}
    assert loaded.calibration.joints[(1, 2)].saved_vref_mv == 150
    assert loaded.as_dict() == {
        "state": "ok",
        "path": str(path),
        "warning": None,
        "sha256": __import__("hashlib").sha256(raw).hexdigest(),
        "commissioned": ["1.2", "6.3"],
    }


def _bad(**changes: Any) -> dict[str, Any]:
    d = doc(j1_1=100)
    for key, value in changes.items():
        if value is _DROP:
            d.pop(key)
        else:
            d[key] = value
    return d


_DROP = object()


def _nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    "content,why",
    [
        ("{not json", "not JSON"),
        ("[]", "not a JSON object"),
        (_bad(schema=2), "'schema' must be 1"),
        (_bad(schema=True), "'schema' must be 1"),
        (_bad(extra={}), "unknown top-level key"),
        (_bad(units=_DROP), "'units' must be a JSON object"),
        (_bad(joints={"7.1": {**STAMP, "saved_vref_mv": 100}}), "is not '<leg 1-6>.<joint 1-3>'"),
        (_bad(joints={"1.4": {**STAMP, "saved_vref_mv": 100}}), "is not '<leg 1-6>.<joint 1-3>'"),
        (_bad(joints={"1.1": {"date": "d", "commit": "c", "saved_vref_mv": 100}}), "no 'run_log'"),
        (_bad(joints={"1.1": {**STAMP, "commit": "", "saved_vref_mv": 100}}), "'commit' must be a non-empty string"),
        (_bad(joints={"1.1": {**STAMP, "run_log": 5, "saved_vref_mv": 100}}), "'run_log' must be"),
        (_bad(joints={"1.1": {**STAMP, "saved_vref_mv": 0}}), "'saved_vref_mv' must be an integer 1..3000"),
        (_bad(joints={"1.1": {**STAMP, "saved_vref_mv": 3001}}), "'saved_vref_mv' must be an integer 1..3000"),
        (_bad(joints={"1.1": {**STAMP, "saved_vref_mv": True}}), "'saved_vref_mv' must be an integer"),
        (_bad(joints={"1.1": {**STAMP, "saved_vref_mv": "100"}}), "'saved_vref_mv' must be an integer"),
        (_bad(joints={"1.1": {**STAMP}}), "'saved_vref_mv' must be an integer"),
        (_bad(types={"sla 08": {**STAMP}}), "the key must be"),
        (_bad(units={"H1": {"commit": "c"}}), "no 'date'"),
        (_bad(joints={"1.1\n": {**STAMP, "saved_vref_mv": 100}}), "is not '<leg 1-6>.<joint 1-3>'"),
        (_bad(types={"sla08\n": {**STAMP}}), "the key must be"),
        ("[" * 200_000 + "]" * 200_000, "nested too deeply"),  # past json's own depth limit
        (_bad(units={"H1": {**STAMP, "deep": _nested(600)}}), "nested deeper than 16 levels"),
    ],
)
def test_a_bad_file_commissions_nothing_with_a_warning(tmp_path, content, why):
    path = tmp_path / "calibration.json"
    write(path, content)
    loaded = calfile.load(path)
    assert loaded.state == "bad" and loaded.calibration.joints == {}
    assert why in loaded.warning and "nothing is commissioned" in loaded.warning
    assert loaded.sha256 is not None


def test_an_unreadable_path_is_bad_not_a_crash(tmp_path):
    loaded = calfile.load(tmp_path)  # a folder
    assert loaded.state == "bad" and "can't read" in loaded.warning


def test_path_from_env():
    assert calfile.path_from_env({}) is None
    assert calfile.path_from_env({"KRABBY_CALIBRATION_FILE": "  "}) is None
    assert calfile.path_from_env({"KRABBY_CALIBRATION_FILE": "/var/lib/x.json"}) == "/var/lib/x.json"
    s = calfile.CalibrationStore.from_env({"KRABBY_CALIBRATION_FILE": "/nonexistent/x.json"})
    assert s.current.state == "missing" and s.path == "/nonexistent/x.json"


def test_the_loaded_document_cannot_be_changed_in_place(tmp_path):
    path = tmp_path / "calibration.json"
    write(path, doc(j1_1=100))
    loaded = calfile.load(path)
    with pytest.raises(TypeError):
        loaded.calibration.joints[(2, 2)] = None  # type: ignore[index]
    with pytest.raises(TypeError):
        loaded.calibration.doc["joints"] = {}  # type: ignore[index]


# --- writing ---------------------------------------------------------------------------------


def test_a_proposal_writes_nothing_until_confirmed(tmp_path):
    path = tmp_path / "calibration.json"
    raw = write(path, doc(j1_1=100))
    s = store(path)
    pid = s.propose([joint("1.2", 150)], what="commission 1.2", source="test")
    assert path.read_bytes() == raw and sorted(os.listdir(tmp_path)) == ["calibration.json"]
    assert s.proposals() == [
        {"id": pid, "what": "commission 1.2", "source": "test", "state": "proposed",
         "changes": [{"section": "joints", "key": "1.2", "remove": False}]}
    ]
    assert s.reject(pid) and not s.reject(pid)
    result = s.confirm(pid).result(timeout=5)
    assert not result.ok and "rejected" in result.reason
    assert path.read_bytes() == raw and sorted(os.listdir(tmp_path)) == ["calibration.json"]
    assert s.version == 0 and s.current.calibration.joints.keys() == {(1, 1)}
    s.close()


def test_confirm_backs_up_writes_a_temp_and_renames(tmp_path, monkeypatch):
    path = tmp_path / "calibration.json"
    old = write(path, doc(j1_1=100))
    seen: list[tuple[str, str]] = []
    real_copy2, real_replace, real_fsync = shutil.copy2, os.replace, os.fsync

    def copy2(src, dst, **kw):
        seen.append(("backup", os.path.basename(dst)))
        return real_copy2(src, dst, **kw)

    def replace(src, dst):
        assert Path(src).read_bytes() != old, "the temp holds the new document"
        seen.append(("rename", f"{os.path.basename(src)} -> {os.path.basename(dst)}"))
        return real_replace(src, dst)

    def fsync(fd):
        seen.append(("fsync", os.path.basename(os.readlink(f"/proc/self/fd/{fd}"))))
        return real_fsync(fd)

    monkeypatch.setattr(calfile.shutil, "copy2", copy2)
    monkeypatch.setattr(calfile.os, "replace", replace)
    monkeypatch.setattr(calfile.os, "fsync", fsync)
    changes: list[calfile.Loaded] = []
    s = store(path, on_change=changes.append)
    pid = s.propose([joint("1.2", 150)], what="commission 1.2", source="test")
    result = s.confirm(pid).result(timeout=5)
    s.close()
    backup_name = "calibration.json.20261217T150405.123456Z.bak"
    assert result.ok and result.backup == str(tmp_path / backup_name) and result.path == str(path)
    assert (tmp_path / backup_name).read_bytes() == old
    kinds = [k for k, _ in seen]
    assert kinds == ["backup", "fsync", "fsync", "rename", "fsync"], seen
    assert seen[1] == ("fsync", backup_name)
    temp = seen[2][1]
    assert temp.startswith(".calibration.json.tmp-") and seen[3][1] == f"{temp} -> calibration.json"
    assert seen[4] == ("fsync", tmp_path.name), "the folder, after the rename"
    assert sorted(os.listdir(tmp_path)) == ["calibration.json", backup_name], "no temp left"
    # The new file: the old record kept, the new one stamped with this write's provenance.
    written = json.loads(path.read_text())
    assert written["joints"]["1.1"] == {**STAMP, "saved_vref_mv": 100}
    assert written["joints"]["1.2"] == {
        "saved_vref_mv": 150, "date": "2026-12-17T15:04:05Z", "commit": "f00dfeed", "run_log": "/var/log/krabby/run-1",
    }
    assert s.version == 1 and set(s.current.calibration.joints) == {(1, 1), (1, 2)}
    assert changes and changes[0] is s.current and result.sha256 == s.current.sha256
    assert s.proposals()[0]["state"] == "written"
    again = s.confirm(pid).result(timeout=5)
    assert not again.ok


def test_the_first_write_creates_the_file_with_no_backup(tmp_path):
    path = tmp_path / "calibration.json"
    s = store(path)
    result = s.confirm(s.propose([joint("3.1", 200)], what="w", source="t")).result(timeout=5)
    s.close()
    assert result.ok and result.backup is None
    assert sorted(os.listdir(tmp_path)) == ["calibration.json"]
    assert calfile.load(path).calibration.joints[(3, 1)].saved_vref_mv == 200


def test_a_record_can_be_removed(tmp_path):
    path = tmp_path / "calibration.json"
    write(path, doc(j1_1=100, j1_2=100))
    s = store(path)
    result = s.confirm(s.propose([calfile.Change("joints", "1.2", None)], what="void 1.2", source="t")).result(timeout=5)
    s.close()
    assert result.ok and set(calfile.load(path).calibration.joints) == {(1, 1)}


def test_a_bad_file_on_disk_is_never_overwritten(tmp_path):
    path = tmp_path / "calibration.json"
    raw = write(path, "{broken")
    s = store(path)
    result = s.confirm(s.propose([joint("1.1", 100)], what="w", source="t")).result(timeout=5)
    s.close()
    assert not result.ok and "move it aside" in result.reason
    assert path.read_bytes() == raw and os.listdir(tmp_path) == ["calibration.json"]


def test_a_change_that_doesnt_check_writes_nothing(tmp_path):
    path = tmp_path / "calibration.json"
    raw = write(path, doc(j1_1=100))
    s = store(path)
    result = s.confirm(s.propose([joint("1.2", 0)], what="w", source="t")).result(timeout=5)
    result2 = s.confirm(s.propose([joint("9.9", 100)], what="w", source="t")).result(timeout=5)
    s.close()
    assert not result.ok and "doesn't check" in result.reason and "saved_vref_mv" in result.reason
    assert not result2.ok and "doesn't check" in result2.reason
    assert path.read_bytes() == raw and os.listdir(tmp_path) == ["calibration.json"]
    assert s.version == 0


def test_no_path_no_write(tmp_path):
    s = store(None)
    result = s.confirm(s.propose([joint("1.1", 100)], what="w", source="t")).result(timeout=5)
    s.close()
    assert not result.ok and "KRABBY_CALIBRATION_FILE is not set" in result.reason


def test_a_failed_rename_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch):
    path = tmp_path / "calibration.json"
    raw = write(path, doc(j1_1=100))

    def replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(calfile.os, "replace", replace)
    s = store(path)
    pid = s.propose([joint("1.2", 150)], what="w", source="t")
    result = s.confirm(pid).result(timeout=5)
    s.close()
    assert not result.ok and "disk full" in result.reason
    assert path.read_bytes() == raw
    assert not [n for n in os.listdir(tmp_path) if ".tmp-" in n], "the temp is removed"
    assert s.proposals()[0]["state"] == "failed" and s.version == 0


def test_proposal_checks_and_limits(tmp_path):
    s = store(tmp_path / "c.json")
    with pytest.raises(ValueError):
        s.propose([], what="w", source="t")
    with pytest.raises(ValueError):
        s.propose([calfile.Change("nope", "1.1", {})], what="w", source="t")
    with pytest.raises(ValueError):
        s.propose([calfile.Change("joints", "1.1", 5)], what="w", source="t")  # type: ignore[arg-type]
    for _ in range(calfile.MAX_PROPOSALS):
        s.propose([joint("1.1", 100)], what="w", source="t")
    with pytest.raises(RuntimeError):
        s.propose([joint("1.1", 100)], what="w", source="t")
    assert not s.confirm("nope").result(timeout=1).ok
    s.close()
    with pytest.raises(RuntimeError):
        s.propose([joint("1.1", 100)], what="w", source="t")
    assert "closed" in s.confirm(s.proposals()[0]["id"]).result(timeout=1).reason


def test_reload_reads_a_hand_edit(tmp_path):
    path = tmp_path / "calibration.json"
    s = store(path)
    assert s.current.state == "missing" and s.version == 0
    write(path, doc(j2_2=120))
    loaded = s.reload()
    assert loaded is s.current and loaded.state == "ok" and s.version == 1


# PR 1 minor 2: one fixed depth cap, the same for a proposal and a hand-edited file. A joint
# record sits two levels under the top (the document, then "joints"); ``_nested(k)`` is k + 1
# levels, so a record holding it is k + 2 and the file k + 4.
AT_CAP = 12  # the file is 16 levels


def _deep_joint(k: int) -> calfile.Change:
    return calfile.Change("joints", "1.1", {"saved_vref_mv": 100, "deep": _nested(k)})


def test_a_record_at_the_depth_cap_is_written_and_reads_back(tmp_path):
    path = tmp_path / "calibration.json"
    s = store(path)
    result = s.confirm(s.propose([_deep_joint(AT_CAP)], what="w", source="t")).result(timeout=5)
    s.close()
    assert result.ok
    loaded = calfile.load(path)
    assert loaded.state != "bad" and loaded.calibration.joints[(1, 1)].saved_vref_mv == 100
    assert not calfile.nested_over(json.loads(path.read_text()), calfile.MAX_DEPTH)
    assert calfile.nested_over(json.loads(path.read_text()), calfile.MAX_DEPTH - 1)


def test_a_record_one_level_past_the_cap_is_refused_as_a_proposal(tmp_path):
    s = store(tmp_path / "calibration.json")
    with pytest.raises(ValueError, match="nests deeper than the file's 16 levels"):
        s.propose([_deep_joint(AT_CAP + 1)], what="w", source="t")
    s.close()
    assert not (tmp_path / "calibration.json").exists()


def test_a_hand_edited_file_one_level_past_the_cap_is_bad(tmp_path):
    path = tmp_path / "calibration.json"
    d = doc(j1_1=100)
    d["joints"]["1.1"]["deep"] = _nested(AT_CAP + 1)
    write(path, d)
    loaded = calfile.load(path)
    assert loaded.state == "bad" and "nested deeper than 16 levels" in loaded.warning
    d["joints"]["1.1"]["deep"] = _nested(AT_CAP)
    write(path, d)
    assert calfile.load(path).state != "bad"

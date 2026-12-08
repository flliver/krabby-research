"""fw3 round 3 host tools: single_joint_t's relay-loss and ERR handling (A5), the keep-alive
default (B2), the bench harness's no-answer refusal (B3) and the commit token in the version
line (B4). No serial port is opened; the SDK is a double."""

import types

import pytest

pytest.importorskip("serial")

from firmware.scripts import single_joint_t as tool
from tests.unit.firmware.test_fw3_round2_tools import _Mcu, _run

RELAY_LOSS = "ERR FWD LEFT: line overflow (>337 B), discarded"
OTHER_ERR = "ERR STALL FLHL"


class _SlowSeekMcu(_Mcu):
    """C SEEK answers its end line only after ``polls`` looks at the CAL lines, and posts
    ``notices`` (ERR lines) as the C goes out."""

    def __init__(self, notices=(), polls=3, **kw):
        super().__init__(seek_end=None, **kw)
        self._pending_notices = list(notices)
        self._polls = polls
        self._looks = 0

    def send_command_calibrate(self, pwm=None, passes=None, legs=None):
        r = super().send_command_calibrate(pwm, passes, legs)
        for line in self._pending_notices:
            self.notice(line)
        return r

    def recent_cal_lines(self, limit=None):
        self._looks += 1
        if self._looks > self._polls:
            return ["CAL ROBOT DONE passes=SEEK legs=FL,FR,RL,ML,RR,MR"]
        return []


class TestSeekWaitSkipsRelayLoss:
    def test_an_overflow_line_while_waiting_is_logged_and_the_seek_carries_on(self):
        mcu = _SlowSeekMcu(notices=[RELAY_LOSS])
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert ("T", {"FLHL": 0.1}) in mcu.calls  # the run went on to its target
        assert any("relay loss during C" in line and RELAY_LOSS in line for line in out)
        assert not any("stopped" in line for line in out)
        assert mcu.calls.count(("H",)) == 1 and mcu.calls[-1] == ("H",)  # only the final H
        # Round 6, item 12 (H8): a tolerated relay loss is counted apart and no longer
        # sets the exit status (it was 1 through round 5).
        assert status == 0 and any("1 tolerated relay loss" in line for line in out)

    def test_another_err_line_still_aborts_the_wait_even_beside_an_overflow(self):
        mcu = _SlowSeekMcu(notices=[RELAY_LOSS, "ERR WDOG FRONT no host command for 760 ms: motors off"])
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 1
        assert any("stopped by ERR WDOG FRONT" in line for line in out)
        assert not any(c[0] == "T" for c in mcu.calls)
        assert mcu.calls[-1] == ("H",)

    def test_wait_for_seek_returns_the_end_line_after_an_overflow(self):
        mcu = _SlowSeekMcu(notices=[RELAY_LOSS])
        mcu.send_command_calibrate(None, "SEEK")
        logged = []
        end = tool.wait_for_seek(mcu, 5.0, lambda s: None, 0, logged.append)
        assert end.startswith("CAL ROBOT DONE")
        assert len(logged) == 1 and RELAY_LOSS in logged[0]

    @pytest.mark.parametrize(
        "line",
        [
            "ERR FWD LEFT: something else",  # not an overflow
            "ERR C refused (line cut short): send each line in one write",
        ],
    )
    def test_only_an_overflow_is_skipped(self, line):
        mcu = _SlowSeekMcu(notices=[line])
        mcu.send_command_calibrate(None, "SEEK")
        with pytest.raises(RuntimeError, match="stopped by"):
            tool.wait_for_seek(mcu, 5.0, lambda s: None, 0, lambda s: None)


class TestTargetLoopStopsAtTheFirstErr:
    def _mcu_with_err_after(self, which, line=OTHER_ERR):
        mcu = _Mcu()
        orig = mcu.send_command_joints
        count = {"n": 0}

        def send(cmds):
            orig(cmds)
            count["n"] += 1
            if count["n"] == which:
                mcu.notice(line)

        mcu.send_command_joints = send
        return mcu

    def test_no_further_target_is_sent_after_an_err_line(self):
        mcu = self._mcu_with_err_after(1)
        status, out = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9), ("FLHL", 0.2)])
        ts = [c for c in mcu.calls if c[0] == "T"]
        assert ts == [("T", {"FLHL": 0.1})]
        assert status == 1 and mcu.calls[-1] == ("H",)
        assert any("stopped by ERR STALL FLHL" in line for line in out)

    def test_the_second_target_errs_and_the_third_is_not_sent(self):
        mcu = self._mcu_with_err_after(2)
        status, _ = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9), ("FLHL", 0.2)])
        assert [c[1] for c in mcu.calls if c[0] == "T"] == [{"FLHL": 0.1}, {"FLKL": 0.9}]
        assert status == 1

    def test_an_overflow_line_after_a_target_stops_too(self):
        # tolerated only before the first T (during C): after a T it may be a lost T
        mcu = self._mcu_with_err_after(1, RELAY_LOSS)
        status, _ = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9)])
        assert [c[1] for c in mcu.calls if c[0] == "T"] == [{"FLHL": 0.1}]
        assert status == 1

    def test_a_warn_line_does_not_stop_the_loop(self):
        mcu = self._mcu_with_err_after(1, "WARN T FLHL clamped")
        status, _ = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9)])
        assert len([c for c in mcu.calls if c[0] == "T"]) == 2 and status == 0

    def test_a_tolerated_relay_loss_from_the_seek_does_not_stop_the_targets(self):
        mcu = _SlowSeekMcu(notices=[RELAY_LOSS])
        _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9)], seek=True)
        assert len([c for c in mcu.calls if c[0] == "T"]) == 2


# --- B3: the bench harness refuses to jog when no board answers C WDOG --------------------

import sys

from tests.unit.firmware.test_fw3_round2_tools import ALL_THREE, _exec_motion


class TestBenchHarnessNoAnswer:
    def test_no_answer_is_refused_and_nothing_is_jogged(self, monkeypatch, capsys):
        mcu, code, result = _exec_motion(monkeypatch, capsys, {})
        assert code == 1 and result["ok"] is False
        assert "no board answered C WDOG" in result["detail"]
        assert "KRABBY_BENCH_ALLOW_OLD_FIRMWARE" in result["detail"]
        assert not any(e[0] == "jog" for e in mcu.events)
        assert ("close",) in mcu.events

    def test_the_explicit_flag_lets_old_firmware_jog_with_no_keepalive(self, monkeypatch, capsys):
        mcu, code, result = _exec_motion(monkeypatch, capsys, {}, allow_old_firmware=True)
        assert code == 0 and result["ok"] and result["keepalive"] is False
        assert any(e[0] == "jog" and e[2] != 0 for e in mcu.events)

    def test_the_flag_does_not_cover_a_half_covered_robot(self, monkeypatch, capsys):
        mcu, code, result = _exec_motion(
            monkeypatch, capsys, {"FRONT": {"enabled": True}}, allow_old_firmware=True
        )
        assert code == 1 and "only, keep-alive not started" in result["detail"]
        assert not any(e[0] == "jog" for e in mcu.events)

    def test_a_covered_robot_needs_no_flag(self, monkeypatch, capsys):
        _, code, result = _exec_motion(monkeypatch, capsys, ALL_THREE)
        assert code == 0 and result["keepalive"] is True

    def _harness(self, monkeypatch):
        try:
            import requests  # noqa: F401
        except ImportError:
            import types

            monkeypatch.setitem(sys.modules, "requests", types.ModuleType("requests"))
        from pathlib import Path

        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "bench"))
        from krabby_bench import _harness

        return _harness

    @pytest.mark.parametrize(
        ("field", "env", "expected"),
        [(False, None, "0"), (True, None, "1"), (False, "1", "1"), (False, "0", "0")],
    )
    def test_stage_motion_passes_the_option_to_the_script(
        self, monkeypatch, tmp_path, field, env, expected
    ):
        h = self._harness(monkeypatch)
        (tmp_path / "firmware").mkdir()
        (tmp_path / "firmware" / "krabby_mcu.py").write_text("")
        if env is None:
            monkeypatch.delenv(h.ALLOW_OLD_FIRMWARE_ENV, raising=False)
        else:
            monkeypatch.setenv(h.ALLOW_OLD_FIRMWARE_ENV, env)
        seen = {}

        def fake_run(cmd, **kw):
            if cmd[0] == sys.executable:
                seen["cmd"] = cmd
            return types.SimpleNamespace(returncode=1, stdout="{}", stderr="")

        monkeypatch.setattr(h, "_run", fake_run)
        monkeypatch.setattr(h.time, "sleep", lambda s: None)
        cfg = h.HarnessConfig(repo_root=tmp_path, allow_old_firmware=field)
        h.stage_motion(cfg)
        assert seen["cmd"][-1] == expected and len(seen["cmd"]) == 7

    def test_the_default_is_off(self, monkeypatch):
        h = self._harness(monkeypatch)
        assert h.HarnessConfig().allow_old_firmware is False


# --- B4 and C: SETUP.md, GLOSSARY.md and the SDK comments ---------------------------------

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _flat(text):
    return " ".join(text.split())


@pytest.fixture(scope="module")
def setup_text():
    path = ROOT / "firmware" / "SETUP.md"
    if not path.is_file():
        pytest.skip("firmware/SETUP.md is not in this checkout")
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def glossary_text():
    path = ROOT / "docs" / "GLOSSARY.md"
    if not path.is_file():
        pytest.skip("docs/GLOSSARY.md is not in this checkout")
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def mcu_src():
    return (ROOT / "firmware" / "krabby_mcu.py").read_text(encoding="utf-8")


def _line(text, prefix):
    found = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(prefix)]
    assert len(found) == 1, prefix
    return _flat(found[0])


class TestAcceptanceStep0:
    def test_it_requires_the_commit_the_sha_and_the_manifest_for_every_tool(self, setup_text):
        step = _line(setup_text, "0. Before step 1")
        assert "for every tool that will drive or read the robot" in step
        assert "**before flashing**, check each hex's sha256" in step and "`MANIFEST.md`" in step
        assert "**the commit named in `MANIFEST.md`**" in step
        assert "**that commit's token on all three boards**" in step
        assert "`-REV3`" in step and "`C WDOG`" in step
        assert "a full set of superseded hexes passes a tag-only check" in step
        assert "shows a commit other than the manifest's" in step

    def test_it_names_no_particular_commit(self, setup_text):
        # the commit changes every round: the step says "the commit named in MANIFEST.md"
        step = _line(setup_text, "0. Before step 1")
        import re

        assert not re.search(r"\b[0-9a-f]{8}\b", step)

    def test_the_old_pins_stay(self, setup_text):
        step = _line(setup_text, "0. Before step 1")
        assert "The GUI and the menu block Calibrate and Neutral on any other set" in step

    def test_the_gui_and_menu_version_line_shows_the_commit(self, setup_text, glossary_text):
        gating = _line(setup_text, "- **Host gating (GUI and menu).**")
        assert "`Version: FRONT hallcal-1130 <commit> REV3 | LEFT ... | RIGHT ...`" in gating
        assert "all three equal is not enough" in gating
        row = _line(glossary_text, "| **Pin revision (`-REV3`)**")
        assert "`FRONT hallcal-1130 <commit> REV3`" in row and "`MANIFEST.md`" in row

    def test_the_flashing_paragraph_points_at_the_commit_check(self, setup_text):
        para = _line(setup_text, "`make upload-firmware` always rebuilds")
        assert "read the commit the hexes were built from in the same `MANIFEST.md`" in para


class TestSpentBudgetDocs:
    def test_setup_records_the_tick_and_the_spent_budget(self, setup_text):
        law = _line(setup_text, "- Encoder `T` is capped at PWM 150")
        assert "**12 starts in 20 s** (3, then one per 2 s)" in law
        assert "**permanent 0.5 Hz tick**: PWM 59 or less, energised about 11-20 % of the time, no line" in law
        assert "**That tick is expected behaviour**" in law
        assert "a held target with an error of 8-59 edges sits at **PWM 0 for up to 2 s**" in law
        assert "a target move of 8 edges or more re-arms the full budget" in law
        assert "up to about **30 edges between refills**" in law
        assert "the 2 s refill against creep under partial load" in law
        assert "4 starts" not in law

    def test_glossary_and_source_say_it_too(self, glossary_text, mcu_src):
        row = _line(glossary_text, "| **T law (fw3)**")
        assert "12 starts in 20 s" in row and "permanent 0.5 Hz tick" in row
        assert "sits at PWM 0 for up to 2 s" in row and "about 30 edges between refills" in row
        flat = _flat(mcu_src)
        assert "12 starts in 20 s, a permanent 0.5 Hz tick" in flat
        assert "sits at PWM 0 for up to 2 s" in flat and "about 30 edges" in flat


class TestStandToolChecklist:
    def _watchdog(self, setup_text):
        start = setup_text.index("**Host-silence watchdog and keep-alive (fw3)**")
        return _flat(setup_text[start : setup_text.index("**Status lines**", start)])

    def test_every_item_is_in_the_watchdog_section(self, setup_text):
        wd = self._watchdog(setup_text)
        for item in (
            "Stand-tool checklist",
            "**first telemetry frame that follows a port-open reset**",
            "**one `WDOG <ROLE> on` per role**",
            "**counted from the lines that arrive after its own query**",
            "**up to 3 tries**",
            "**`C KA` for the whole session**",
            "idle keep-alive is free",
            "**must cover the whole `C SEEK`**",
            "**One write lock shared by every thread, one `write()` per whole line**",
            "**No `V` while a joint is live.**",
            "from the `V` write until the `VER` reply plus 0.2 s",
            "**`J<joint> 0` clears that joint's `T` target**",
            "**A cut `J` line stops the whole board**",
            "**Expect the 0.5 Hz tick**",
        ):
            assert item in wd, item

    def test_the_sdk_comment_carries_the_checklist(self, mcu_src):
        flat = _flat(mcu_src)
        assert "Stand-tool checklist (SETUP.md, watchdog section)" in flat
        assert '"J<joint> 0" clears that joint\'s T target' in flat


class TestRound3FirmwareChangesAreDocumented:
    def test_setup(self, setup_text):
        b = _line(setup_text, "- **One write per line.**")
        assert "is **never refused as cut short**" in b
        assert "**still relayed to LEFT and RIGHT**" in b
        assert "**rate-limited to one per second**" in b
        assert "**when the next command line arrives in the same pass**" in b
        row = _line(setup_text, "| `ERR C refused (line cut short): send each line in one write` |")
        assert "still relayed to LEFT and RIGHT" in row and "at most once per second" in row

    def test_glossary_and_source(self, glossary_text, mcu_src):
        row = _line(glossary_text, "| **Line cut short**")
        assert "still relayed to LEFT and RIGHT" in row and "at most once per second" in row
        assert "when the next command line arrives in the same pass" in row
        assert "is never refused as # cut short: a late one is accepted and still relayed to LEFT and RIGHT" in _flat(mcu_src)

    def test_the_sdk_doc_names_the_tool_defaults(self, setup_text):
        sdk = _line(setup_text, "3. `KrabbyMCUSDK` (fw3):")
        assert "(three is also its default)" in sdk
        assert "refuses to jog when no board answers `C WDOG`" in sdk
        step5 = _line(setup_text, "5. `T` to one joint, near its curl end")
        assert "logs and skips an `ERR FWD ... overflow` line" in step5
        assert "the first `ERR` line stops the run: no further target is sent" in step5


# --- Round-3 addition: the quiet-stop WARN line is a report --------------------------------

QUIET_STOP = "WARN T quiet stop FLHL err 25 tgt 425"


class TestQuietStopWarnLine:
    def test_the_gui_classifies_it_as_a_report(self):
        from firmware.gui.calibration_logic import apply_watchdog_notices, classify_notice

        assert classify_notice(QUIET_STOP) == "report"
        assert classify_notice(QUIET_STOP, calibrating=True) == "report"
        status = {"FRONT": {"state": "armed"}}
        assert apply_watchdog_notices(status, [QUIET_STOP]) == status

    def test_single_joint_t_logs_it_and_sends_every_target(self):
        mcu = TestTargetLoopStopsAtTheFirstErr()._mcu_with_err_after(1, QUIET_STOP)
        status, _ = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9), ("FLHL", 0.2)])
        assert [c[1] for c in mcu.calls if c[0] == "T"] == [{"FLHL": 0.1}, {"FLKL": 0.9}, {"FLHL": 0.2}]
        assert status == 0

    def test_the_sdk_logs_it_as_a_warning_and_keeps_it_for_uis(self, caplog):
        import logging

        from tests.unit.firmware.test_fw3_host_sdk import TestReaderCapturesFw3Lines

        with caplog.at_level(logging.INFO, logger="KrabbySDK"):
            sdk = TestReaderCapturesFw3Lines()._read([QUIET_STOP, "WARN T quiet stop FRKL err -20 tgt -380"])
        levels = [r.levelno for r in caplog.records if "quiet stop" in r.getMessage()]
        assert levels == [logging.WARNING, logging.WARNING]
        assert sdk.recent_notice_lines() == [QUIET_STOP, "WARN T quiet stop FRKL err -20 tgt -380"]
        assert sdk.recent_cal_lines() == []

    def test_setup_documents_the_line(self, setup_text):
        row = _line(setup_text, "| `WARN T quiet stop <name> err <n> tgt <t>` |")
        for phrase in (
            "One line per stop, from the board that stopped it",
            "`<n>` is the signed error left (target minus position)",
            "A re-sent identical `T` (held by the latch) prints nothing",
            "A follower's line waits for its status-line window",
            "a board prints at most one per loop pass",
            "A report, not an error",
        ):
            assert phrase in row, phrase
        assert "`WARN T quiet stop ...` and every other new line are reports" in _flat(setup_text)
        assert "no host aborts on a `WARN` line" in _flat(setup_text)
        item = _line(setup_text, "10. **`WARN` lines are reports: log them, never abort on them.**")
        assert "`WARN T quiet stop <JOINT> err <n> tgt <t>`" in item
        stall = _line(setup_text, "| `ERR STALL <name>` |")
        assert "prints nothing" not in stall and "only `WARN T quiet stop`" in stall

    def test_the_glossary_and_the_sdk_comment_document_it(self, glossary_text, mcu_src):
        row = _line(glossary_text, "| **Quiet stop (T)** |")
        assert "`WARN T quiet stop <JOINT> err <n> tgt <t>`" in row
        assert "never abort on them" in row
        assert "dropped silently" not in glossary_text
        flat = _flat(mcu_src)
        assert "# WARN T quiet stop <JOINT> err <n> tgt <t>" in flat
        assert "Every WARN line is a report" in flat


# --- Round-3 review F6: single_joint_t shows the commit token ------------------------------


class TestSingleJointShowsTheCommit:
    def test_the_version_line_with_the_commit_is_printed_before_any_target(self):
        mcu = _Mcu()
        _, out = _run(mcu, [("FLHL", 0.1)])
        lines = [line for line in out if line.startswith("Version:") or "check the commit" in line]
        assert len(lines) == 1, out
        assert "check the commit against MANIFEST.md" in lines[0]
        assert out.index(lines[0]) < next(i for i, line in enumerate(out) if "FLHL" in line)


class TestNeutralWhileJoggingIsDocumented:
    def test_setup_says_the_menu_refuses_it(self, setup_text):
        line = _line(setup_text, "- Neutral's own pose (hip about 534 edges")
        assert "**refused while a jog key is held**" in line
        assert "sends its `T` alone" in line


# --- Round 4 (DP3-1): a NaN position after ERR STALL is "no position", not a crash -----------

from types import SimpleNamespace


class TestSingleJointNanPosition:
    def _stalling_mcu(self):
        mcu = _Mcu()
        orig = mcu.send_command_joints

        def send(cmds):
            orig(cmds)
            if "FLHL" in cmds:
                # the hip's home is cleared by the trip: its position reads NaN
                mcu.joints["FLHL"] = SimpleNamespace(pos=float("nan"))
                mcu.notice("ERR STALL FLHL")

        mcu.send_command_joints = send
        return mcu

    def test_a_nan_end_on_a_hip_reads_no_position_and_the_run_stops_cleanly(self):
        mcu = self._stalling_mcu()
        status, out = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9)])
        assert status == 1
        hip = [line for line in out if line.startswith("FLHL: T 0.100")]
        assert len(hip) == 1 and "end no position" in hip[0] and "edges" not in hip[0], out
        assert any("stopped by ERR STALL FLHL" in line for line in out)
        assert [c[1] for c in mcu.calls if c[0] == "T"] == [{"FLHL": 0.1}]
        assert mcu.calls[-1] == ("H",)
        assert any("ERR line(s) arrived during the run" in line for line in out) or any(
            line.startswith("stopped:") for line in out
        )

    def test_a_nan_start_reads_no_position_too(self):
        mcu = _Mcu()
        mcu.joints["FLKL"] = SimpleNamespace(pos=float("nan"))
        status, out = _run(mcu, [("FLKL", 0.9)])
        knee = [line for line in out if line.startswith("FLKL: T 0.900")]
        assert len(knee) == 1 and "start no position" in knee[0], out
        assert status == 0

    @pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "x"])
    def test_format_result_never_raises(self, value):
        text = tool.format_result(
            {"joint": "FLHL", "target": 0.1, "start": value, "end": value, "notices": []}
        )
        assert "start no position" in text and "end no position" in text


# --- Round 4 (DP3-2): the bench harness never flashes hallcal boards -------------------------


@pytest.fixture
def smoke(monkeypatch):
    """bench/krabby_bench/_smoke.py with `requests` stubbed (not installed here; the
    refusal never reaches S3)."""
    import importlib
    import sys as _sys

    monkeypatch.setitem(_sys.modules, "requests", types.ModuleType("requests"))
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    _sys.modules.pop("krabby_bench._smoke", None)
    module = importlib.import_module("krabby_bench._smoke")
    yield module
    _sys.modules.pop("krabby_bench._smoke", None)


def _show(*versions):
    roles = ("front", "left", "right")
    return "\n".join(
        f"  {roles[i]} (/dev/ttyUSB0): {v} (feat/hall-calibration-end-detection-fw3 4746dd19-REV3)"
        for i, v in enumerate(versions)
    )


class TestBenchNeverFlashesHallcalBoards:
    def _run(self, smoke, monkeypatch, show_output):
        calls = []

        def fake_firmware(image_ref, args):
            calls.append(list(args))
            return 0, show_output, ""

        monkeypatch.setattr(smoke, "_run_firmware", fake_firmware)
        return smoke.run_smoke("stable", "img"), calls

    @pytest.mark.parametrize(
        "versions",
        [
            ("hallcal-1130", "hallcal-1130", "hallcal-1130"),
            ("hallcal-1130", "0.2.15", "0.2.15"),  # one hallcal board is enough
            ("HALLCAL-1125", "hallcal-1125", "hallcal-1125"),
        ],
    )
    def test_any_hallcal_board_refuses_the_flash(self, smoke, monkeypatch, versions):
        result, calls = self._run(smoke, monkeypatch, _show(*versions))
        assert not result.ok and result.step == "hallcal_refuse_flash" and result.skipped_flash
        assert "--skip-flash --skip-bringup" in result.detail
        assert calls == [["show"]]  # never "update"

    def test_the_single_port_form_is_refused_too(self, smoke, monkeypatch):
        # Round-4 review F1: followers that did not answer V make `show` print
        # "  <port>  front: <ver> (...)", which _parse_versions does not read.
        text = "Attached boards:\n  /dev/ttyACM0  front: hallcal-1130 (feat/hall-calibration-end-detection-fw3 4746dd19-REV3)\n"
        assert smoke._parse_versions(text) == []
        result, calls = self._run(smoke, monkeypatch, text)
        assert not result.ok and result.step == "hallcal_refuse_flash"
        assert calls == [["show"]]

    def test_an_all_upper_case_tag_is_refused(self, smoke, monkeypatch):
        result, calls = self._run(smoke, monkeypatch, _show("HALLCAL-1130", "HALLCAL-1130", "HALLCAL-1130"))
        assert result.step == "hallcal_refuse_flash" and calls == [["show"]]

    def test_a_board_with_no_v_reply_cannot_be_told_from_a_blank_one(self, smoke, monkeypatch):
        # The documented limit: nothing identifies it as hallcal, so it would flash. SETUP
        # step 0's rule (--skip-flash --skip-bringup on hallcal boards) covers it.
        text = "Attached boards:\n  /dev/ttyACM0  front: (no version response)\n"
        result, calls = self._run(smoke, monkeypatch, text)
        assert ["update", "stable", "/dev/ttyACM0"] in calls

    def test_release_boards_still_flash(self, smoke, monkeypatch):
        result, calls = self._run(smoke, monkeypatch, _show("0.2.15", "0.2.15", "0.2.15"))
        assert ["update", "stable", "/dev/ttyUSB0"] in calls

    def test_setup_step_0_says_so(self, setup_text):
        step0 = _line(setup_text, "0. Before step 1, on every power-up")
        assert "**The bench harness on hallcal boards runs with `--skip-flash --skip-bringup` only**" in step0



# --- Round 4: the WARN parser and the round-4 docs ------------------------------------------

from firmware import krabby_mcu as _mcu_mod


class TestParseQuietStopLine:
    @pytest.mark.parametrize(
        "line,expected",
        [
            ("WARN T quiet stop FLHL err 25 tgt 425", ("FLHL", 25, 425)),
            ("WARN T quiet stop FRKL err -20 tgt -380", ("FRKL", -20, -380)),
            ("WARN T quiet stop FLHY err 7 tgt 512\r\n", ("FLHY", 7, 512)),
        ],
    )
    def test_whole_lines_parse(self, line, expected):
        assert _mcu_mod.parse_quiet_stop_line(line) == expected

    @pytest.mark.parametrize(
        "line",
        [
            None,
            "",
            "WARN T quiet stop FLHL err 25 tgt 4",  # fine as a line, checked by tgt
            "WARN T quiet stop FLHL err 25 tgt 425 ",  # trailing space
            "WARN T quiet stop FLHL err 25 tgt 42WARN T quiet stop FRHL err 30 tgt 430",  # spliced
            "xWARN T quiet stop FLHL err 25 tgt 425",
            "WARN T quiet stop flhl err 25 tgt 425",
            "WARN T quiet stop FLHL err 25",
            "WARN T clamped FLHL (to its limits)",
            "ERR STALL FLHL",
        ],
    )
    def test_other_lines_do_not(self, line):
        result = _mcu_mod.parse_quiet_stop_line(line)
        if line == "WARN T quiet stop FLHL err 25 tgt 4":
            assert result == ("FLHL", 25, 4)  # well formed: the host's tgt check rejects it
        else:
            assert result is None

    def test_the_regex_is_the_documented_one(self, setup_text):
        assert _mcu_mod.QUIET_STOP_LINE_RE.pattern == r"^WARN T quiet stop ([A-Z]{4}) err (-?\d+) tgt (-?\d+)$"
        assert "`^WARN T quiet stop ([A-Z]{4}) err (-?\\d+) tgt (-?\\d+)$`" in _flat(setup_text)


class TestRound4Docs:
    def _watchdog(self, setup_text):
        start = setup_text.index("**Host-silence watchdog and keep-alive (fw3)**")
        return _flat(setup_text[start : setup_text.index("**Status lines**", start)])

    def test_the_warn_units(self, setup_text, glossary_text, mcu_src):
        row = _line(setup_text, "| `WARN T quiet stop <name> err <n> tgt <t>` |")
        assert "edges from home on the Hall hip and knee joints, raw pot ADC counts on a pot joint (the yaws)" in row
        assert "**advisory**" in row
        assert "raw pot ADC counts on a pot joint, the yaws" in _line(glossary_text, "| **Quiet stop (T)** |")
        assert "raw pot ADC counts on a pot joint (the yaws)" in _flat(mcu_src)

    def test_the_checklist_has_the_round_4_items(self, setup_text):
        wd = self._watchdog(setup_text)
        for phrase in (
            "9. **A `C` that does not start.**",
            "**Treat no `CAL ROBOT START` within about 2 s of a `C` write as \"not started\"**",
            "**Never wait for a run's end line without having seen its start.**",
            "10. **`WARN` lines are reports: log them, never abort on them.**",
            "on a Hall joint, send a target 60 or more edges away",
            "**4-59 on a Hall hip or knee**",
            "confirm it with telemetry (PWM 0 on that joint)",
            "**never assume every stop gets a line**",
            "11. **Check `V`'s commit against `MANIFEST.md`**",
            "12. **The dead-host bound.**",
            "**up to 0.6 s more on all three boards if that last write was a `C KA` queued behind a `V`**",
            "**Re-send only on silence**",
            "a `CAL ROBOT BUSY|FAIL|ERROR` line or an `ERR` line is the board's answer",
            "`|tgt - expected| <= 1`",
        ):
            assert phrase in wd, phrase

    def test_the_stop_latency_bullet_gives_the_dead_host_bound(self, setup_text):
        b = _line(setup_text, "- **Stop latency, last host line to motors off")
        assert "**Dead host:** from a host's death to motors off is 0.75 s + the 0.1 s read timeout" in b
        assert "**on all three boards**" in b and "on the followers when its last write" not in b

    def test_step_6_notes_the_first_press_of_key_0(self, setup_text):
        step6 = _line(setup_text, "6. Then Neutral for the whole robot.")
        assert "**Holding menu key `0`**" in step6 and "about **1.5 s after the press**" in step6

    def test_decisions_points_to_the_one_checklist(self):
        text = (ROOT / "firmware" / "fixround-outputs" / "hallcal-1130" / "DECISIONS.md").read_text(encoding="utf-8")
        # Round 6 added the checklist's item 13 (F10).
        assert "**Stand-tool checklist:** the canonical list is SETUP.md's watchdog section (13 items" in text
        assert "**Stand-tool checklist** (for the laptop's stand driver" not in text
        assert "**That margin holds only at the default `c1_push_s` = 0.5 s**" in text



class TestRound4ReviewDocs:
    def test_the_menu_text_says_v_k_and_9_stop_a_live_neutral(self, setup_text):
        line = _line(setup_text, "- Neutral's own pose (hip about 534 edges")
        assert "**`V`, `K` and `9` send that whole zero frame first**" in line
        assert "`9` is refused while a jog key is held" in line

    def test_the_sdk_says_all_three_boards(self, mcu_src):
        flat = _flat(mcu_src)
        assert "plus up to 0.6 s on ALL THREE boards" in flat
        assert "on the followers if that" not in flat

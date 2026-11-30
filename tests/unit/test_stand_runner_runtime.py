"""Stand-net runner: the Runner and the menu against a fake link (no serial port, no firmware): the arm gate on
every path that sends motion, the floor table question, typed-ahead input, H on errors and on exit, and the
Windows console's Hold keys."""
from __future__ import annotations

import queue
import time
import types

import pytest

from tests.unit import stand_runner_support as S
from tests.unit.stand_runner_support import wall_clock_guard  # noqa: F401  (M4: autouse, no test can hang)


class FakeSDK:
    ser = object()
    last_error = None
    running = True

    def close(self):
        pass


class FakeLink:
    def __init__(self):
        from snr.link import Disarmed

        self.Disarmed = Disarmed
        self.rx: "queue.Queue" = queue.Queue()
        self.armed = False
        self.sent: list = []
        self.sdk = FakeSDK()
        self.krabby_mcu = types.SimpleNamespace(cal_robot_finished=lambda ln: bool(ln) and ln.startswith("CAL ROBOT"))
        self.is_open = True

    def send_h(self):
        self.armed = False
        self.sent.append("H")

    emergency_tx: list = []

    def emergency_h(self):
        self.armed = False
        self.sent.append("H")
        return True

    def send_t(self, t):
        if not self.armed:
            raise self.Disarmed("T refused")
        self.sent.append(("T", dict(t)))

    def send_jog(self, j, pwm):
        if not self.armed:
            raise self.Disarmed("jog refused")
        self.sent.append(("J", j, pwm))

    def send_seek(self):
        if not self.armed:
            raise self.Disarmed("C refused")
        self.sent.append("C SEEK")

    def request_version(self):
        self.sent.append("V")

    def close(self):
        self.send_h()


def _line(role, joints, pos="0.500"):
    pre = {"FRONT": "FRONT;", "LEFT": "LEFT ;", "RIGHT": "RIGHT;"}[role]
    segs = [f"{j} {pos if j[2:] != 'HY' else 'nan'} 19 0 0 0 0 0 -500 1" for j in joints]
    return pre + " " + ";".join(segs)


BOARD_JOINTS = {"FRONT": ["FLHY", "FLHL", "FLKL", "FRHY", "FRHL", "FRKL"],
                "LEFT": ["RLHY", "RLHL", "RLKL", "MLHY", "MLHL", "MLKL"],
                "RIGHT": ["RRHY", "RRHL", "RRKL", "MRHY", "MRHL", "MRKL"]}


def feed_ready(link):
    t = time.monotonic()
    for role, joints in BOARD_JOINTS.items():
        link.rx.put((t, f"SENS {role} " + " ".join(f"{j}:{'?' if j[2:] == 'HY' else 'E'}" for j in joints)))
        link.rx.put((t, _line(role, joints)))


@pytest.fixture(scope="module")
def net():
    S.trainer_fixture()
    from snr import netpath
    from snr.config import MODEL_1500, MODEL_1500_SHA

    import os
    if not os.path.exists(MODEL_1500):
        pytest.skip("model_1500.pt not on this machine")
    return netpath.StandNet(MODEL_1500, MODEL_1500_SHA)


@pytest.fixture
def rig(net, tmp_path):
    from snr.config import Session, Settings
    from snr.console import ScriptedConsole
    from snr.recorder import Recorder
    from snr.runner import Runner

    link = FakeLink()
    con = ScriptedConsole()
    r = Runner(Settings(out_dir=str(tmp_path)), Session(strokes=dict(S.STROKES)), con, link=link,
               recorder=Recorder(tmp_path), net=net)
    feed_ready(link)
    r.service()
    r.homed = True                                     # as after a completed start sequence
    r.checks_ok.update(boards=True, version=True, hold_key=True)
    S.guard_service(r)
    return r, link, con


def answers(con, table, *, default=True, max_defaults=6):
    """Answer each prompt from ``table``: (substring, answer), first match used once. With ``default`` an unmatched
    prompt never hangs a test: the menu gets ``quit``, a y/n question ``n``, a number or text question Hold All (M4:
    ``n`` at a number prompt would be re-asked for ever); after ``max_defaults`` defaults the test fails."""
    from snr.console import FallbackExhausted

    pending = list(table)
    used = []

    def auto(text):
        if not text:
            return None
        for i, (sub, ans) in enumerate(pending):
            if sub in text:
                pending.pop(i)
                return ans
        if default:
            used.append(text)
            if len(used) > max_defaults:
                raise FallbackExhausted(f"unanswered prompts: {used}")
            if text.startswith("snr>"):
                return "quit"
            return "n" if text.endswith("[y/n]") else ("hold", None)
        return None
    con.auto = auto
    return pending


def run_menu(r):
    from snr import steps
    from snr.runner import Quit

    with pytest.raises(Quit):
        steps.menu(r)


def test_t_is_refused_while_disarmed(rig):
    from snr.link import Disarmed

    r, link, _ = rig
    with pytest.raises(Disarmed):
        r.send_t({"FLHL": 0.5})
    assert not any(isinstance(x, tuple) for x in link.sent)


def test_menu_neutral_on_the_floor_asks_to_arm_and_about_the_table(rig):
    r, link, con = rig
    r.stage = r.monitor.stage = "floor"
    answers(con, [("snr>", "neutral"), ("Re-arm", "y"), ("FLOOR: is the table raised", "n"), ("snr>", "quit")])
    run_menu(r)
    assert any("FLOOR: is the table raised" in p for p in con.prompts)
    assert not any(isinstance(x, tuple) and x[0] == "T" for x in link.sent)      # no target went out
    assert not link.armed


def test_menu_neutral_declined_rearm_sends_nothing(rig):
    r, link, con = rig
    answers(con, [("snr>", "neutral"), ("Re-arm", "n"), ("snr>", "quit")])
    run_menu(r)
    assert not any(isinstance(x, tuple) for x in link.sent)


def test_typed_ahead_input_never_answers_the_next_question(rig):
    r, _, con = rig
    con.answer("y")                      # typed before the question is shown
    answers(con, [("Proceed?", "n")])
    assert r.confirm("Proceed?") is False
    assert any(e["kind"] == "discarded_input" for e in r.recorder.events)


def test_internal_error_in_a_step_sends_h_and_keeps_the_session(rig, monkeypatch):
    from snr import steps

    r, link, con = rig

    def boom(r_, args):
        raise RuntimeError("rehearsal")
    monkeypatch.setitem(steps.STEPS, "b4", boom)
    answers(con, [("snr>", "b4"), ("snr>", "status"), ("snr>", "quit")])
    run_menu(r)
    assert "H" in link.sent
    assert any(e["kind"] == "internal_error" for e in r.recorder.events)


def test_bad_arguments_send_nothing(rig):
    r, link, con = rig
    n0 = len(link.sent)
    answers(con, [("snr>", "run abc"), ("snr>", "c1 XX"), ("snr>", "b4 60"), ("snr>", "quit")])
    run_menu(r)
    assert link.sent[n0:] == ["H"]                    # only quit's H (C7: H before the save)


def test_d2_and_d3_refuse_without_this_process_passes(rig):
    r, link, con = rig
    r.stage = r.monitor.stage = "floor"
    r.session.results["d1"] = {"pass": True}
    r.session.results["d2"] = {"pass": True}          # a stale file says they passed
    answers(con, [("snr>", "d2"), ("snr>", "d3"), ("snr>", "quit")])
    run_menu(r)
    assert link.sent == ["H"]                         # refused, nothing sent: the one H is quit's (C7)


def test_shutdown_sends_h(rig):
    r, link, _ = rig
    r.shutdown()
    assert link.sent[-1] == "H"


def test_windows_console_hold_keys():
    from snr.console import WindowsConsole

    class FakeMsvcrt:
        def __init__(self, keys):
            self.keys = list(keys)

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)

    def run(keys):
        con = WindowsConsole(FakeMsvcrt(keys), quickedit_off=False)
        out = []
        while True:
            k = con.poll()
            if k is None:
                break
            out.append(k)
        return out

    assert run("seek\r") == [("line", "seek")]
    assert run("b2 flhl 120\r") == [("line", "b2 flhl 120")]          # h is text only after b2
    assert run("h") == [("hold", None)]
    assert run("H") == [("hold", None)]
    assert run(" h") == [("hold", None)]                               # a stray key never disables h (S3)
    assert run("gh") == [("hold", None)]
    assert run("ne\x1butral\r") == [("hold", None), ("line", "utral")]      # Esc holds anywhere
    assert run("?\r") == [("line", "?")]
    con = WindowsConsole(FakeMsvcrt("b2 fl"), quickedit_off=False)
    con.poll()
    con.motion_active = True                                            # driving, no prompt: any h holds
    con.msvcrt.keys = list("h")
    assert con.poll() == ("hold", None)

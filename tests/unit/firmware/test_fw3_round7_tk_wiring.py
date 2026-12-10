"""fw3 round 7, item 9 (HOST_REVIEW_6 T-3 and M-2): the GUI's jog-hold wiring, pinned in
firmware/gui/app.py's source so these run where tkinter is missing (this desktop, CI).
The fake-ttk tests in test_gui_calibration.py check the same wiring by behaviour where
tkinter (or the import-only stub) is present.

Mutants: A1-A8, J4b2, J4c2 (re-expressed on item 1's ``hold_all`` call), and the tests
lens's three-line deletion (the Leave binding, the FocusOut binding and the first tick)."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
APP_SRC = (ROOT / "firmware" / "gui" / "app.py").read_text(encoding="utf-8")
_TREE = ast.parse(APP_SRC)


def _method(cls: str, name: str) -> str:
    """The source of ``cls.name`` in app.py."""
    for node in _TREE.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return ast.get_source_segment(APP_SRC, item)
    raise AssertionError(f"{cls}.{name} not found in app.py")


def _code_lines(src: str):
    """Source lines with comments and blank lines dropped, stripped."""
    out = []
    for line in src.splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            out.append(text)
    return out


class TestTheJogButtons:
    """JointRow._bind_jog: press, release and Leave go to the row's JogHold (A6, J4b2)."""

    def test_the_three_bindings(self):
        body = _method("JointRow", "_bind_jog")
        assert '"<ButtonPress-1>",' in body
        assert "lambda e: self._hold.on_press(self.name, direction * JOG_PWM)" in body
        assert (
            'button.bind("<ButtonRelease-1>", lambda e: self._hold.on_release(self.name))'
            in body
        )
        assert 'button.bind("<Leave>", lambda e: self._hold.on_leave(self.name))' in body

    def test_both_buttons_are_bound(self):
        init = _method("JointRow", "__init__")
        lines = _code_lines(init)
        assert any(ln.startswith("self._bind_jog(self.btn_retract,") for ln in lines)
        assert any(ln.startswith("self._bind_jog(self.btn_extend,") for ln in lines)


class TestTheWindow:
    def test_focus_out_is_bound_on_the_window(self):  # A1
        lines = _code_lines(_method("KrabbyTestGUI", "__init__"))
        assert 'self.bind("<FocusOut>", self._on_focus_out)' in lines

    def test_focus_out_is_filtered_to_the_window_itself(self):  # A7
        lines = _code_lines(_method("KrabbyTestGUI", "_on_focus_out"))
        assert lines[1:] == ["if event.widget is self:", "self._jog_hold.on_focus_out()"]

    def test_the_first_tick_is_scheduled_in_init(self):  # A2
        lines = _code_lines(_method("KrabbyTestGUI", "__init__"))
        assert "self.after(JOG_TICK_MS, self._jog_tick)" in lines

    def test_the_tick_reschedules_itself_in_finally(self):
        lines = _code_lines(_method("KrabbyTestGUI", "_jog_tick"))
        assert lines[1:] == [
            "try:",
            "self._jog_hold.tick()",
            "finally:",
            "self.after(JOG_TICK_MS, self._jog_tick)",
        ]

    def test_the_tick_period_is_50_ms(self):
        assert "\nJOG_TICK_MS = 50 " in APP_SRC

    @pytest.mark.parametrize(
        "arg",
        [
            "self._jog_joint,",
            "is_pressed=self._jog_pressed,",  # A3
            'hold_count=lambda: getattr(self._mcu, "hold_count", 0),',  # A4
            "frames_fresh=self._front_frames_fresh,",  # A8
        ],
    )
    def test_the_joghold_arguments(self, arg):
        init = _code_lines(_method("KrabbyTestGUI", "__init__"))
        i = init.index("self._jog_hold = JogHold(")
        j = init.index(")", i)
        assert arg in init[i + 1:j]

    def test_the_lost_grab_and_fresh_frames_helpers_read_the_right_things(self):
        pressed = _code_lines(_method("KrabbyTestGUI", "_jog_pressed"))
        assert "jr = self._joint_rows.get(name)" in pressed
        assert "return jr is not None and jr.is_pressed()" in pressed
        fresh = _code_lines(_method("KrabbyTestGUI", "_front_frames_fresh"))
        assert 'fresh = getattr(self._mcu, "front_frames_fresh", None)' in fresh


class TestTheHolds:
    def test_hold_all_goes_through_joghold(self):  # J4c2, re-expressed on item 1
        lines = _code_lines(_method("KrabbyTestGUI", "_hold_all"))
        # Round 8, item 1: hold_all's value is kept, and False (a short H) is a failure.
        assert "whole = self._jog_hold.hold_all(self._mcu.send_command_joints_hold)" in lines
        assert "if whole is False:" in lines
        assert not any("send_command_joints_hold()" in ln for ln in lines)  # no bare H here

    def test_hold_all_while_disconnected_still_ends_the_hold(self):
        lines = _code_lines(_method("KrabbyTestGUI", "_hold_all"))
        assert lines[1:4] == ["if not self._connected:", "self._jog_hold.end_for_hold()", "return"]

    def test_on_close_ends_the_hold_before_its_first_h(self):  # A5
        lines = _code_lines(_method("KrabbyTestGUI", "_on_close"))
        end = lines.index("self._jog_hold.end_for_hold()")
        hs = [i for i, ln in enumerate(lines) if "self._mcu.send_command_joints_hold()" in ln]
        assert end < hs[0] < lines.index("self._mcu.close()")

    def test_on_close_tries_the_h_twice(self):  # item 1; round 8, item 1: also on False
        lines = _code_lines(_method("KrabbyTestGUI", "_on_close"))
        hs = [i for i, ln in enumerate(lines) if "self._mcu.send_command_joints_hold()" in ln]
        assert len(hs) == 2
        assert lines[hs[0]] == "whole = self._mcu.send_command_joints_hold()"
        assert lines[hs[1]] == "self._mcu.send_command_joints_hold()"
        retry_if = lines.index("if whole is False:")
        assert hs[0] < lines.index("whole = False") < retry_if < hs[1]
        assert lines.index("self._mcu.close()") > hs[1]

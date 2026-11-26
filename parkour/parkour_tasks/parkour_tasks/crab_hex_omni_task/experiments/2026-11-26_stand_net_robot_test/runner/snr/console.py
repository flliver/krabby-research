"""Non-blocking operator console. The H key is live in every mode and at every prompt.

* :class:`WindowsConsole` (the laptop): ``msvcrt.kbhit`` / ``getwch``, one key at a time. **Esc** sends H at once,
  anywhere; so does ``h`` / ``H`` typed as the FIRST key of a line (an empty input buffer). No command or answer
  starts with an h (re-home is ``rehome``, hold mode is ``fixed``, help is ``?``); an h later in a line (``b2 flhl``)
  is ordinary text. QuickEdit is switched off for this console (a selection would freeze every print, and with
  it the loop, the monitor and the H key).
* :class:`LineConsole` (any OS, no POSIX-only API): a daemon thread reads whole lines from stdin; a line that is
  ``h`` sends H. For the desktop / a terminal without msvcrt.
* :class:`ScriptedConsole` (tests, the A3 rehearsal): answers and keys fed by the harness.

``poll()`` returns ``("hold", None)`` for an H key, ``("line", text)`` for a finished line, or ``None``.
"""
from __future__ import annotations

import queue
import sys
import threading

HOLD_KEYS = ("h", "H")


class Console:
    def poll(self):
        raise NotImplementedError

    def say(self, text: str) -> None:
        print(text, flush=True)

    def prompt_text(self, text: str) -> None:
        print(text, end=" ", flush=True)


class WindowsConsole(Console):
    def __init__(self, msvcrt_module=None, *, quickedit_off: bool = True):
        if msvcrt_module is None:
            import msvcrt as msvcrt_module  # noqa: PLC0415  (Windows only)
        self.msvcrt = msvcrt_module
        self.buf = ""
        if quickedit_off:
            self.disable_quickedit()

    @staticmethod
    def disable_quickedit() -> bool:
        try:
            import ctypes  # noqa: PLC0415

            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-10)                   # STD_INPUT_HANDLE
            mode = ctypes.c_uint32()
            if not k32.GetConsoleMode(h, ctypes.byref(mode)):
                return False
            # clear ENABLE_QUICK_EDIT_MODE (0x40); ENABLE_EXTENDED_FLAGS (0x80) makes the change stick
            return bool(k32.SetConsoleMode(h, (mode.value & ~0x40) | 0x80))
        except Exception:  # noqa: BLE001
            return False

    def poll(self):
        m = self.msvcrt
        while m.kbhit():
            ch = m.getwch()
            if ch in ("\x00", "\xe0"):          # function / arrow key prefix: drop the second code
                m.getwch()
                continue
            if ch == "\x1b" or (ch in HOLD_KEYS and not self.buf):
                self.buf = ""
                return ("hold", None)
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch in ("\r", "\n"):
                line, self.buf = self.buf, ""
                print("", flush=True)
                return ("line", line)
            if ch == "\b":
                if self.buf:
                    self.buf = self.buf[:-1]
                    print("\b \b", end="", flush=True)
                continue
            self.buf += ch
            print(ch, end="", flush=True)
        return None


class LineConsole(Console):
    def __init__(self, stream=None):
        self.q: "queue.Queue[str]" = queue.Queue()
        self.stream = stream or sys.stdin
        t = threading.Thread(target=self._reader, name="snr-console", daemon=True)
        t.start()

    def _reader(self) -> None:
        for line in self.stream:
            self.q.put(line.rstrip("\r\n"))

    def poll(self):
        try:
            line = self.q.get_nowait()
        except queue.Empty:
            return None
        if line.strip() in HOLD_KEYS:
            return ("hold", None)
        return ("line", line)


class ScriptedConsole(Console):
    """Feed with :meth:`answer` (a line for the next prompt) and :meth:`press_h`; ``log`` keeps what was said."""

    def __init__(self, answers=None, *, echo: bool = False):
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.log: list[str] = []
        self.prompts: list[str] = []
        self.echo = echo
        self.auto = None                  # callable(prompt_text) -> answer or None, for the rehearsal
        for a in answers or ():
            self.answer(a)

    def answer(self, text: str) -> None:
        self.q.put(("line", text))

    def press_h(self) -> None:
        self.q.put(("hold", None))

    def poll(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            if self.auto is not None and self.prompts:
                a = self.auto(self.prompts[-1])
                if a is not None:
                    self.prompts.append("")   # answered once
                    return a if isinstance(a, tuple) else ("line", a)
            return None

    def say(self, text: str) -> None:
        self.log.append(text)
        if self.echo:
            print(text, flush=True)

    def prompt_text(self, text: str) -> None:
        self.log.append("? " + text)
        self.prompts.append(text)
        if self.echo:
            print("? " + text, flush=True)


def default_console() -> Console:
    try:
        import msvcrt  # noqa: F401,PLC0415
    except ImportError:
        return LineConsole()
    if sys.stdin is not None and sys.stdin.isatty():
        return WindowsConsole()
    return LineConsole()

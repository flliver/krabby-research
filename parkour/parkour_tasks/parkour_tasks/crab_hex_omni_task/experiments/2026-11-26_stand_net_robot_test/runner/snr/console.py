"""Non-blocking operator console. Hold All is live in every mode and at every prompt.

* :class:`WindowsConsole` (the laptop): ``msvcrt.kbhit`` / ``getwch``, one key at a time.
  - **Esc** is Hold All, always.
  - **h / H** is Hold All too, except while the typed buffer starts with ``b2`` (the only command that takes joint
    names such as ``flhl``), and always while the runner drives (a mode ticker or a jog) with no prompt waiting.
    No command or answer contains an h: ``seek`` re-homes, ``observe`` is shadow mode, ``fixed`` is hold mode,
    ``?`` is help.
  - The partial buffer is cleared at the start of every prompt and in every hold (S3), so a stray key can never
    disable h and an un-Entered ``y`` never answers the next question.
  - QuickEdit is switched off (a selection would freeze every print, and with it the loop and the hold keys).
* :class:`LineConsole` (desktop / A3, or the laptop with ``--line-console``): a daemon thread reads whole lines from
  stdin; a line containing Esc, or made only of h / H characters, is Hold All.
* :class:`ScriptedConsole` (tests): answers and keys fed by the test.

``poll()`` returns ``("hold", None)`` for Hold All, ``("line", text)`` for a finished line, ``("interrupt", None)``
for a Ctrl-C read as a key (the runner sends H, then raises KeyboardInterrupt: C7), or ``None``.
:func:`default_console` refuses (SystemExit) on Windows when stdin is not a real console, unless the line console
is asked for explicitly (S6).
"""
from __future__ import annotations

import queue
import sys
import threading

HOLD_KEYS = ("h", "H")
ESC = "\x1b"
#: buffers after which an h is text: only b2 takes joint names (FLHL ...); c1 takes a leg (no h)
H_TEXT_PREFIXES = ("b2",)


class Console:
    kind = "console"
    hold_hint = "Esc"
    #: set by the runner: True while it drives (a ticker or a jog) and no prompt waits for text
    motion_active = False
    #: set by the runner: True while a prompt waits for an answer
    prompt_waiting = False
    prompt_kind = "text"                  # the runner sets it with each question: text | yn | float

    def poll(self):
        raise NotImplementedError

    def clear_partial(self) -> str:
        """Drop any half-typed input; returns what was dropped."""
        return ""

    def say(self, text: str) -> None:
        print(text, flush=True)

    def prompt_text(self, text: str) -> None:
        print(text, end=" ", flush=True)


class WindowsConsole(Console):
    kind = "windows"
    hold_hint = "Esc (or h, except while typing 'b2 <joints>')"

    def __init__(self, msvcrt_module=None, *, quickedit_off: bool = True):
        if msvcrt_module is None:
            import msvcrt as msvcrt_module  # noqa: PLC0415  (Windows only)
        self.msvcrt = msvcrt_module
        self.buf = ""
        self._prompt: str | None = None        # the question on screen (re-printed with the buffer after a say: C8)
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

    def clear_partial(self) -> str:
        """Also forgets the question on screen: every hold clears this, so an abort's message never re-prints a
        dead question (a new prompt sets it again)."""
        dropped, self.buf = self.buf, ""
        self._prompt = None
        if dropped:
            print(f"  (dropped un-Entered input {dropped!r})", flush=True)
        return dropped

    def prompt_text(self, text: str) -> None:
        self._prompt = text
        print(text, end=" ", flush=True)

    def say(self, text: str) -> None:
        """A message while a question is on screen goes on its own line, then the question and the pending buffer
        are printed again (C8: the operator always sees what Enter would send)."""
        if self._prompt is not None:
            print("", flush=True)
        print(text, flush=True)
        if self._prompt is not None:
            print(self._prompt + " " + self.buf, end="", flush=True)

    def _h_is_text(self) -> bool:
        if self.motion_active:
            return False
        b = self.buf.lstrip().lower()
        return any(b.startswith(p) for p in H_TEXT_PREFIXES)

    def poll(self):
        m = self.msvcrt
        while m.kbhit():
            ch = m.getwch()
            if ch in ("\x00", "\xe0"):          # function / arrow key prefix: drop the second code
                m.getwch()
                continue
            if ch == ESC or (ch in HOLD_KEYS and not self._h_is_text()):
                self.buf = ""
                self._prompt = None
                return ("hold", None)
            if ch == "\x03":
                self.buf = ""
                self._prompt = None
                return ("interrupt", None)
            if ch in ("\r", "\n"):
                line, self.buf = self.buf, ""
                self._prompt = None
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


def line_is_hold(line: str) -> bool:
    s = line.strip()
    return ESC in line or (bool(s) and set(s) <= set(HOLD_KEYS))


class LineConsole(Console):
    kind = "line"
    hold_hint = "a line with Esc, or h, then Enter"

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
        if line_is_hold(line):
            return ("hold", None)
        return ("line", line)


class FallbackExhausted(RuntimeError):
    """A test's scripted console was left unanswered too often: the test ends here instead of hanging (M4)."""


class ScriptedConsole(Console):
    """Feed with :meth:`answer` (a line for the next prompt) and :meth:`press_h`; ``log`` keeps what was said."""

    kind = "scripted"

    def __init__(self, answers=None, *, echo: bool = False, fallback_after_s: float | None = 2.0):
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.log: list[str] = []
        self.prompts: list[str] = []
        self.echo = echo
        self.auto = None                  # callable(prompt_text) -> answer or None
        #: a prompt nobody answers for ``fallback_after_s`` gets an answer by its kind -- ``quit`` at the menu,
        #: ``n`` at a y/n question, Hold All at a number or text question -- and Hold All if the runner keeps
        #: waiting; after ``max_fallbacks`` in all (re-asks included) :meth:`poll` raises FallbackExhausted. A test
        #: then fails instead of hanging (M3 / M4). None waits for ever.
        self.fallback_after_s = fallback_after_s
        self.max_fallbacks = 4
        self._prompt_t: float | None = None
        self._fb_n = 0
        self.fallbacks: list[str] = []
        for a in answers or ():
            self.answer(a)

    def answer(self, text: str) -> None:
        self.q.put(("line", text))

    def press_h(self) -> None:
        self.q.put(("hold", None))

    def poll(self):
        import time  # noqa: PLC0415

        try:
            return self.q.get_nowait()
        except queue.Empty:
            if self.auto is not None and self.prompts:
                a = self.auto(self.prompts[-1])
                if a is not None:
                    self.prompts.append("")   # answered once
                    self._prompt_t = None
                    return a if isinstance(a, tuple) else ("line", a)
            now = time.monotonic()
            if (self.fallback_after_s is not None and self.prompt_waiting and self._prompt_t is not None
                    and now - self._prompt_t > self.fallback_after_s):
                text = next((x for x in reversed(self.prompts) if x), "")
                self.fallbacks.append(text)
                if len(self.fallbacks) > self.max_fallbacks:
                    raise FallbackExhausted(f"unanswered prompts: {self.fallbacks}")
                self._prompt_t = now
                self._fb_n += 1
                if self._fb_n > 1:
                    return ("hold", None)
                if text.startswith("snr>"):
                    return ("line", "quit")
                if self.prompt_kind == "yn":
                    return ("line", "n")
                return ("hold", None)
            return None

    def say(self, text: str) -> None:
        self.log.append(text)
        if self.echo:
            print(text, flush=True)

    def prompt_text(self, text: str) -> None:
        import time  # noqa: PLC0415

        self.log.append("? " + text)
        self.prompts.append(text)
        self._prompt_t = time.monotonic()
        self._fb_n = 0
        if self.echo:
            print("? " + text, flush=True)


def default_console(*, line_console: bool = False) -> Console:
    """The laptop: a real Windows console (msvcrt), else refuse unless ``line_console``; elsewhere a line console."""
    try:
        import msvcrt  # noqa: F401,PLC0415
    except ImportError:
        return LineConsole()
    if line_console:
        return LineConsole()
    if sys.stdin is not None and sys.stdin.isatty():
        return WindowsConsole()
    raise SystemExit("stdin is not a Windows console, so Esc / h cannot be read as keys (Git Bash without winpty, an "
                     "IDE run panel, a pipe). Run from cmd, PowerShell or Windows Terminal, or pass --line-console "
                     "(Hold All is then a line with Esc or h, then Enter).")

"""Read-only: follow the GUI session log live and report commands, CAL lines and joint motion.

Usage: python watch_gui_log.py LOG [--until REGEX] [--timeout S] [--after S] [--from-start]

Starts at the current end of LOG (unless --from-start), stamps each line with the watcher's own clock,
and prints: every command the GUI sent (CMD ->), every CAL / ERR / WARN / KNEE / PARK line, and a
motion summary per joint (count range, peak current, PWM). It stops when a line matches --until
(default: CAL ROBOT ABORTED|DONE|FAIL|ERROR) and then keeps watching --after seconds to confirm that
nothing moves afterwards, or when --timeout runs out. It never opens a serial port.
"""
import re
import sys
import time

ROLE_RE = re.compile(r"^\[serial rx\] (FRONT|LEFT|RIGHT) ?; ?(.*)$")
SHOW_RE = re.compile(r"CMD ->|\[MCU\] (CAL|WARN|KNEE|PARK|ERR)|\bERR\b|WARN |KNEE |PARK |Krabby Ready|ROLE:")


def parse_segments(body):
    out = {}
    for seg in body.split(";"):
        f = seg.split()
        if len(f) < 10 or not re.fullmatch(r"[A-Z]{4}", f[0]):
            continue
        try:
            out[f[0]] = (int(f[8]), float(f[3]), int(f[7]) - int(f[6]))
        except ValueError:
            pass
    return out


def main():
    args = sys.argv[1:]
    path = args[0]
    until = re.compile(args[args.index("--until") + 1]) if "--until" in args else re.compile(
        r"CAL ROBOT (ABORTED|DONE|FAIL|ERROR)")
    timeout = float(args[args.index("--timeout") + 1]) if "--timeout" in args else 600.0
    after = float(args[args.index("--after") + 1]) if "--after" in args else 8.0
    f = open(path, "r", encoding="utf-8", errors="replace")
    if "--from-start" not in args:
        f.seek(0, 2)
    t0 = time.monotonic()
    first, last, stats = {}, {}, {}
    ended_at = None
    after_first = {}
    buf = ""
    while True:
        now = time.monotonic() - t0
        if now > timeout:
            print(f"[{now:7.1f}] TIMEOUT after {timeout:.0f} s with no end line", flush=True)
            break
        if ended_at is not None and now - ended_at > after:
            break
        chunk = f.read()
        if not chunk:
            time.sleep(0.05)
            continue
        buf += chunk
        lines = buf.split("\n")
        buf = lines.pop()
        for line in lines:
            line = line.rstrip("\r")
            m = ROLE_RE.match(line)
            if m:
                for name, (cnt, cur, pwm) in parse_segments(m.group(2)).items():
                    first.setdefault(name, cnt)
                    last[name] = cnt
                    s = stats.setdefault(name, {"min": cnt, "max": cnt, "peak": cur, "pwm": set()})
                    s["min"], s["max"] = min(s["min"], cnt), max(s["max"], cnt)
                    s["peak"] = max(s["peak"], cur)
                    if pwm:
                        s["pwm"].add(pwm)
                    if ended_at is not None:
                        after_first.setdefault(name, cnt)
                continue
            if SHOW_RE.search(line) and not line.startswith("[serial rx] CAL"):
                print(f"[{now:7.1f}] {line[:220]}", flush=True)
            elif line.startswith("[serial rx] CAL") and "[MCU]" not in line:
                pass  # the [MCU] copy of the same line is printed instead
            if ended_at is None and until.search(line):
                ended_at = time.monotonic() - t0
                print(f"[{ended_at:7.1f}] end line seen; watching {after:.0f} s more for motion", flush=True)
    print("--- joints that moved (count range, peak current, PWMs seen) ---", flush=True)
    moved = False
    for name in sorted(stats):
        s = stats[name]
        if s["max"] - s["min"] > 1 or s["pwm"]:
            moved = True
            print(f"  {name}: count {first[name]}..{last[name]} (range {s['min']}..{s['max']}), "
                  f"peak current {s['peak']:.0f}, pwm {sorted(s['pwm'])}", flush=True)
    if not moved:
        print("  none", flush=True)
    if ended_at is not None:
        drift = {n: last[n] - after_first[n] for n in after_first if abs(last[n] - after_first[n]) > 1}
        print(f"--- after the end line: {'NO motion' if not drift else 'MOTION: ' + str(drift)}", flush=True)


if __name__ == "__main__":
    main()

"""Read-only early alert for a calibration run: exits on the FIRST thing the operator should hear about.

Usage: python cal_alert.py LOG [--timeout S]
Follows LOG from its current end and exits (printing the reason) on:
  - any CAL WARN / FAIL / ERR / ABORTED line, or the robot DONE line;
  - a hip crawling under drive away from its curl end (|pwm| >= 100, |count| > 100, and only 1..24
    counts of progress over 2 s): the F1 case the firmware keeps driving for up to 120 s;
  - a hip count past 870 out (raw <= -870: extension counts down from the boot/curl position);
  - telemetry from any board silent for more than 3 s.
It never opens a serial port.
"""
import re
import sys
import time

ROLE_RE = re.compile(r"^\[serial rx\] (FRONT|LEFT|RIGHT) ?; ?(.*)$")
ALERT_RE = re.compile(r"\[MCU\] CAL .*(WARN|FAIL|ERR|ABORTED)|\[MCU\] CAL ROBOT DONE|\bERR\b")


def main():
    path = sys.argv[1]
    timeout = float(sys.argv[sys.argv.index("--timeout") + 1]) if "--timeout" in sys.argv else 1800.0
    f = open(path, "r", encoding="utf-8", errors="replace")
    f.seek(0, 2)
    t0 = time.monotonic()
    hist = {}  # hip -> list of (t, count, pwm)
    seen = {}
    buf = ""
    while True:
        now = time.monotonic() - t0
        if now > timeout:
            print(f"[{now:6.1f}] no alert within {timeout:.0f} s")
            return 0
        for role, ts in seen.items():
            if now - ts > 3.0:
                print(f"[{now:6.1f}] ALERT telemetry from {role} silent for {now - ts:.1f} s")
                return 1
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
                seen[m.group(1)] = now
                for seg in m.group(2).split(";"):
                    p = seg.split()
                    if len(p) < 10 or not p[0].endswith("HL"):
                        continue
                    try:
                        cnt, pwm = int(p[8]), int(p[7]) - int(p[6])
                    except ValueError:
                        continue
                    if cnt <= -870:
                        print(f"[{now:6.1f}] ALERT {p[0]} at count {cnt}: past 870 out")
                        return 1
                    h = hist.setdefault(p[0], [])
                    h.append((now, cnt, pwm))
                    while h and now - h[0][0] > 2.0:
                        h.pop(0)
                    if len(h) >= 10 and now - h[0][0] > 1.8 and all(abs(x[2]) >= 100 for x in h) \
                            and abs(cnt) > 100 and 1 <= abs(cnt - h[0][1]) <= 24:
                        print(f"[{now:6.1f}] ALERT {p[0]} crawling: {h[0][1]} -> {cnt} in {now - h[0][0]:.1f} s "
                              f"at pwm {pwm}")
                        return 1
                continue
            if ALERT_RE.search(line):
                print(f"[{now:6.1f}] {line[:220]}")
                return 1


if __name__ == "__main__":
    sys.exit(main())

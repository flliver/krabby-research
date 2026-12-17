"""P2 B6 and P1r: the HAL's unit files, install script, env files and commit check, for both Orins.

Nothing here starts systemd, a CAN interface or a robot: the unit files are parsed as text, and
the check script runs under bash in a temp directory (its local-settings section runs before the
git checks, so it needs neither git nor the venv).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[3] / "scripts" / "jetson" / "krabby-bench-hal"
HAL_UNIT = BENCH / "krabby-bench-hal.service"
PORTAL_UNIT = BENCH / "krabby-bench-portal.service"
CHECK = BENCH / "krabby-bench-hal-check"

SETTINGS = (
    "KRABBY_BENCH_CONTROL_CORE",
    "KRABBY_BENCH_TELEOP_URL",
    "KRABBY_RUN_LOG_DIR",
    "KRABBY_CONTROL_SOCKET",
    "KRABBY_ALLOWED_ROUTINES",
    "KRABBY_CAN_INTERFACES",
    "KRABBY_CALIBRATION_FILE",
)


def parse_unit(path: Path) -> dict[str, dict[str, list[str]]]:
    """Section -> key -> every value, in file order (a unit may repeat a key)."""
    sections: dict[str, dict[str, list[str]]] = {}
    section = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = sections.setdefault(line[1:-1], {})
            continue
        key, _, value = line.partition("=")
        assert section is not None, f"{path.name}: {line!r} before any section"
        section.setdefault(key.strip(), []).append(value.strip())
    return sections


@pytest.fixture(scope="module")
def hal() -> dict[str, dict[str, list[str]]]:
    return parse_unit(HAL_UNIT)


@pytest.fixture(scope="module")
def portal() -> dict[str, dict[str, list[str]]]:
    return parse_unit(PORTAL_UNIT)


def exec_lines(unit: dict[str, dict[str, list[str]]]) -> list[str]:
    return [v for k, vs in unit["Service"].items() if k.startswith("Exec") for v in vs]


# -- the HAL unit --


def test_hal_exec_start_fixes_both_caps_last(hal) -> None:
    (exec_start,) = hal["Service"]["ExecStart"]
    # The sticks stay 0.3; the routines' ceiling is 1.0 (P3a decision 5, Nick's answer 14).
    assert exec_start.endswith(" --stm --stm-max-duty 0.3 --stm-routine-max-duty 1.0")
    assert exec_start.count("--stm-max-duty") == 1
    assert exec_start.count("--stm-routine-max-duty") == 1
    assert "--control-source portal" in exec_start
    assert " -m hal.server.jetson.main " in exec_start


def test_hal_exec_lines_name_only_the_two_variables(hal) -> None:
    refs = []
    for line in exec_lines(hal):
        refs += re.findall(r"\$\{[^}]*\}|\$[A-Za-z_]\w*", line)
        assert "%" not in line, f"a specifier in {line!r}"
    assert sorted(refs) == ["$KRABBY_BENCH_CONTROL_CORE", "${KRABBY_BENCH_TELEOP_URL}"]
    (exec_start,) = hal["Service"]["ExecStart"]
    # The braced form is one argument; the unbraced one may expand to none.
    assert "--teleop-ip ${KRABBY_BENCH_TELEOP_URL} $KRABBY_BENCH_CONTROL_CORE --stm" in exec_start


def test_hal_env_files_committed_first_local_optional_second(hal) -> None:
    assert hal["Service"]["EnvironmentFile"] == [
        "/etc/krabby/krabby-bench-hal.env",
        "-/etc/krabby/krabby-bench-hal.local.env",
    ]


def test_hal_defaults_for_the_two_command_line_settings(hal) -> None:
    env = hal["Service"]["Environment"]
    assert "KRABBY_BENCH_TELEOP_URL=127.0.0.1" in env
    assert "KRABBY_BENCH_CONTROL_CORE=" in env
    assert "PYTHONUNBUFFERED=1" in env


def test_hal_runtime_directory(hal) -> None:
    assert hal["Service"]["RuntimeDirectory"] == ["krabby-bench-hal"]
    assert hal["Service"]["RuntimeDirectoryMode"] == ["0700"]


def test_hal_state_directory_holds_the_calibration_file(hal) -> None:
    # /var/lib/krabby-bench-hal/, the HAL user's, kept across restarts (P3a A5).
    assert hal["Service"]["StateDirectory"] == ["krabby-bench-hal"]
    example = (BENCH / "krabby-bench-hal.local.env.example").read_text()
    assert "\nKRABBY_CALIBRATION_FILE=/var/lib/krabby-bench-hal/calibration.json\n" in example


def test_hal_keeps_p1_settings(hal) -> None:
    service = hal["Service"]
    assert service["User"] == ["nicks-bench-orin"]
    assert service["Restart"] == ["always"]
    assert service["RestartSec"] == ["5"]
    assert service["Type"] == ["simple"]
    assert service["WorkingDirectory"] == ["/home/nicks-bench-orin/krabby-hal/krabby-research"]
    assert hal["Unit"]["Conflicts"] == ["krabby-locomotion.service"]
    assert hal["Unit"]["After"] == ["network-online.target krabby-agent.service"]
    assert hal["Unit"]["Wants"] == ["network-online.target krabby-agent.service"]
    assert hal["Install"]["WantedBy"] == ["multi-user.target"]
    # Default stop behaviour: nothing sets these.
    for key in ("KillMode", "TimeoutStopSec", "TimeoutSec", "KillSignal", "SendSIGKILL", "RuntimeDirectoryPreserve", "StateDirectoryMode"):
        assert key not in service, key
    assert service["ExecStartPre"] == [
        "/usr/local/sbin/krabby-bench-hal-check /home/nicks-bench-orin/krabby-hal/venv/bin/python",
        "+/usr/local/sbin/krabby-bench-can-up",
    ]


# -- the portal unit --


def test_portal_binds_loopback_9100_and_runs_the_check(hal, portal) -> None:
    (exec_start,) = portal["Service"]["ExecStart"]
    assert exec_start.endswith(" -m teleop.portal.main --host 127.0.0.1 --port 9100")
    assert "0.0.0.0" not in exec_start
    assert portal["Service"]["ExecStartPre"] == [hal["Service"]["ExecStartPre"][0]]
    assert portal["Service"]["Restart"] == ["always"]
    assert portal["Service"]["RestartSec"] == ["5"]
    assert portal["Install"]["WantedBy"] == ["multi-user.target"]


def test_portal_shares_user_checkout_and_venv_with_the_hal(hal, portal) -> None:
    assert portal["Service"]["User"] == hal["Service"]["User"]
    assert portal["Service"]["WorkingDirectory"] == hal["Service"]["WorkingDirectory"]
    py = lambda unit: unit["Service"]["ExecStart"][0].split()[0]  # noqa: E731
    assert py(portal) == py(hal) == "/home/nicks-bench-orin/krabby-hal/venv/bin/python"
    assert portal["Service"]["EnvironmentFile"] == hal["Service"]["EnvironmentFile"]


def test_portal_has_no_ordering_or_conflict_with_the_hal(portal) -> None:
    for section in portal.values():
        for values in section.values():
            assert not any("krabby-bench-hal.service" in v for v in values)
    assert "Conflicts" not in portal["Unit"]
    assert "Requires" not in portal["Unit"]
    assert "BindsTo" not in portal["Unit"]
    assert not any("$" in line for line in exec_lines(portal))


# -- install.sh and the committed env file --


def test_install_sh_installs_and_enables_the_portal_and_starts_nothing() -> None:
    text = (BENCH / "install.sh").read_text()
    assert re.search(r'^install -D -m 644 -o root -g root "\$SRC/krabby-bench-portal.service" /etc/systemd/system/krabby-bench-portal.service$', text, re.M)
    assert re.search(r"^systemctl enable krabby-bench-hal.service krabby-bench-portal.service$", text, re.M)
    commands = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith(("#", "echo"))]
    systemctl = [l for l in commands if l.startswith("systemctl")]
    assert systemctl, "install.sh runs no systemctl at all"
    for line in systemctl:
        assert not re.search(r"\b(start|restart|reload-or-restart|try-restart|stop)\b", line), line
    assert "krabby-bench-portal.service:/etc/systemd/system/krabby-bench-portal.service" in text  # the sha256 table
    assert "local.env" not in "\n".join(l for l in commands if l.startswith("install"))  # never installs a local file


def test_committed_env_file_is_can0_only() -> None:
    lines = [l for l in (BENCH / "bench-orin.env").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert "KRABBY_CAN_INTERFACES=can0" in lines
    assert not any("can1" in l for l in lines)
    assert not any(l.startswith(("KRABBY_BENCH_", "KRABBY_RUN_LOG_DIR", "KRABBY_CONTROL_SOCKET", "KRABBY_ALLOWED_ROUTINES")) for l in lines)


def test_example_local_file_holds_only_the_seven_names_and_the_gate_values() -> None:
    lines = [l for l in (BENCH / "krabby-bench-hal.local.env.example").read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    values = dict(l.split("=", 1) for l in lines)
    assert sorted(values) == sorted(SETTINGS)
    assert values["KRABBY_BENCH_CONTROL_CORE"] == "--control-core"
    assert values["KRABBY_BENCH_TELEOP_URL"] == "ws://127.0.0.1:9100/ws/robot"
    assert values["KRABBY_RUN_LOG_DIR"] == "/home/nicks-bench-orin/krabby-hal/run-logs"
    assert values["KRABBY_CONTROL_SOCKET"] == "/run/krabby-bench-hal/control.sock"
    assert values["KRABBY_ALLOWED_ROUTINES"] == "zero_hold"
    assert values["KRABBY_CAN_INTERFACES"] == "can0"
    assert values["KRABBY_CALIBRATION_FILE"] == "/var/lib/krabby-bench-hal/calibration.json"


# -- the commit check's local-settings section --


@pytest.fixture
def work(tmp_path: Path) -> Path:
    """A directory outside any git checkout, as the check's working directory."""
    d = tmp_path / "checkout"
    d.mkdir()
    return d


def run_check(work: Path, local_lines: list[str] | None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    local = work.parent / "local.env"
    args = ["bash", str(CHECK), "python3-not-reached"]
    if local_lines is not None:
        local.write_text("\n".join(local_lines) + "\n")
    args.append(str(local))  # an absent file when local_lines is None
    # What the unit always gives it: the committed env file's can0 and the teleop URL's default.
    base = {"PATH": os.environ["PATH"], "KRABBY_BENCH_TELEOP_URL": "ws://127.0.0.1:9100/ws/robot", "KRABBY_CAN_INTERFACES": "can0"}
    base.update(env or {})
    return subprocess.run(args, cwd=work, env=base, capture_output=True, text=True, timeout=30)


def refused(proc: subprocess.CompletedProcess) -> str:
    assert proc.returncode == 1, proc.stdout + proc.stderr
    lines = [l for l in proc.stdout.splitlines() if "REFUSED:" in l]
    assert len(lines) == 1, proc.stdout
    return lines[0]


def test_check_refuses_an_unknown_key(work: Path) -> None:
    out = refused(run_check(work, ["KRABBY_CAN_INTERFACES=can0", "KRABBY_STM_MAX_DUTY=1.0"]))
    assert "KRABBY_STM_MAX_DUTY" in out and "line 2" in out


def test_check_refuses_a_line_that_is_not_key_value_or_continues(work: Path) -> None:
    assert "not KEY=value" in refused(run_check(work, ["--stm-max-duty 1.0"]))
    assert "backslash" in refused(run_check(work, ["KRABBY_ALLOWED_ROUTINES=zero_hold\\"]))


def test_check_refuses_a_carriage_return_anywhere_in_the_local_file(work: Path) -> None:
    # systemd 255's env-file parser reads a bare CR as a line break, so each of these would load a
    # second key that bash's read never sees (review round 1, finding 3).
    local = work.parent / "local.env"
    for raw in (
        "KRABBY_CAN_INTERFACES=can0\rKRABBY_CAN_BRS=1\n",
        "# note\rLD_PRELOAD=/tmp/x.so\n",
        "KRABBY_CAN_INTERFACES=can0\r\n",
    ):
        local.write_bytes(raw.encode())
        proc = subprocess.run(
            ["bash", str(CHECK), "python3-not-reached", str(local)],
            cwd=work,
            env={"PATH": os.environ["PATH"], "KRABBY_BENCH_TELEOP_URL": "127.0.0.1", "KRABBY_CAN_INTERFACES": "can0"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert "carriage return" in refused(proc), raw


def test_check_refuses_an_empty_can_interface_list(work: Path) -> None:
    # A local "KRABBY_CAN_INTERFACES=" empties the committed can0: the HAL would fall back to its
    # default can0,can1 while krabby-bench-can-up brings up can0 only (review round 1, finding 2).
    out = refused(run_check(work, ["KRABBY_CAN_INTERFACES="], {"KRABBY_CAN_INTERFACES": ""}))
    assert "KRABBY_CAN_INTERFACES is empty" in out


def test_check_refuses_a_can_interface_list_naming_no_can_interface(work: Path) -> None:
    # "," or " " passed an emptiness check but leave the HAL on its can0,can1 default while
    # krabby-bench-can-up's loop brings up nothing (review round 2, finding 3).
    for value in (",", " ", "can0,vcan0", "can0 can1", "can0,,can1"):
        out = refused(run_check(work, None, {"KRABBY_CAN_INTERFACES": value}))
        assert "KRABBY_CAN_INTERFACES" in out, (value, out)
    for value in ("can0", "can0,can1", "can0,"):  # a trailing comma: the HAL and can-up both read can0
        assert "not a git checkout" in refused(run_check(work, None, {"KRABBY_CAN_INTERFACES": value})), value


def test_check_refuses_a_bad_control_core(work: Path) -> None:
    out = refused(run_check(work, ["KRABBY_BENCH_CONTROL_CORE=--control-core --stm-max-duty 1.0"], {"KRABBY_BENCH_CONTROL_CORE": "--control-core --stm-max-duty 1.0"}))
    assert "KRABBY_BENCH_CONTROL_CORE" in out
    assert "KRABBY_BENCH_CONTROL_CORE" in refused(run_check(work, None, {"KRABBY_BENCH_CONTROL_CORE": "--control-sorce"}))


def test_check_refuses_a_teleop_url_starting_with_a_dash_or_holding_space_or_empty(work: Path) -> None:
    assert "starts with '-'" in refused(run_check(work, ["KRABBY_BENCH_TELEOP_URL=--stm-max-duty"], {"KRABBY_BENCH_TELEOP_URL": "--stm-max-duty"}))
    assert "whitespace" in refused(run_check(work, None, {"KRABBY_BENCH_TELEOP_URL": "ws://x --stm-max-duty 1"}))
    assert "empty" in refused(run_check(work, None, {"KRABBY_BENCH_TELEOP_URL": ""}))


def test_check_refuses_a_run_log_dir_or_socket_inside_the_checkout(work: Path) -> None:
    assert "KRABBY_RUN_LOG_DIR" in refused(run_check(work, None, {"KRABBY_RUN_LOG_DIR": str(work / "run-logs")}))
    assert "KRABBY_RUN_LOG_DIR" in refused(run_check(work, None, {"KRABBY_RUN_LOG_DIR": "run-logs"}))  # relative: the working directory
    assert "KRABBY_CONTROL_SOCKET" in refused(run_check(work, None, {"KRABBY_CONTROL_SOCKET": str(work / "sub" / ".." / "control.sock")}))
    assert "KRABBY_RUN_LOG_DIR" in refused(run_check(work, None, {"KRABBY_RUN_LOG_DIR": str(work)}))
    # P3a: the calibration file gets the same test (a file in the checkout dirties it).
    assert "KRABBY_CALIBRATION_FILE" in refused(run_check(work, None, {"KRABBY_CALIBRATION_FILE": str(work / "cal.json")}))
    assert "KRABBY_CALIBRATION_FILE" in refused(run_check(work, None, {"KRABBY_CALIBRATION_FILE": "cal.json"}))
    sibling = run_check(work, None, {"KRABBY_CALIBRATION_FILE": "/var/lib/krabby-bench-hal/calibration.json"})
    assert "not a git checkout" in refused(sibling)  # past the local section


def test_check_accepts_the_calibration_file_key_in_the_local_file(work: Path) -> None:
    line = "KRABBY_CALIBRATION_FILE=/var/lib/krabby-bench-hal/calibration.json"
    proc = run_check(work, [line], {"KRABBY_CALIBRATION_FILE": line.split("=", 1)[1]})
    assert "not a git checkout" in refused(proc)
    assert "krabby-bench-hal-check: setting KRABBY_CALIBRATION_FILE=/var/lib/krabby-bench-hal/calibration.json" in proc.stdout


def test_check_allows_a_sibling_directory_named_like_the_checkout(work: Path) -> None:
    proc = run_check(work, None, {"KRABBY_RUN_LOG_DIR": str(work) + "-logs"})
    assert "not a git checkout" in refused(proc)  # past the local section


def test_check_logs_the_local_settings_then_refuses_on_git(work: Path) -> None:
    lines = [
        "# a comment",
        "",
        "KRABBY_BENCH_CONTROL_CORE=--control-core",
        "KRABBY_BENCH_TELEOP_URL=ws://127.0.0.1:9100/ws/robot",
        "KRABBY_CAN_INTERFACES=can0",
    ]
    env = {
        "KRABBY_BENCH_CONTROL_CORE": "--control-core",
        "KRABBY_RUN_LOG_DIR": str(work.parent / "run-logs"),
        "KRABBY_CONTROL_SOCKET": "/run/krabby-bench-hal/control.sock",
        "KRABBY_ALLOWED_ROUTINES": "zero_hold",
        "KRABBY_CAN_INTERFACES": "can0",
    }
    proc = run_check(work, lines, env)
    out = refused(proc)
    assert "not a git checkout" in out  # the git check, after the local section
    sha = hashlib.sha256((work.parent / "local.env").read_bytes()).hexdigest()
    assert f"krabby-bench-hal-check: local env {work.parent / 'local.env'} present, sha256 {sha}" in proc.stdout
    for name, value in {
        "KRABBY_BENCH_CONTROL_CORE": "--control-core",
        "KRABBY_BENCH_TELEOP_URL": "ws://127.0.0.1:9100/ws/robot",
        "KRABBY_RUN_LOG_DIR": env["KRABBY_RUN_LOG_DIR"],
        "KRABBY_CONTROL_SOCKET": "/run/krabby-bench-hal/control.sock",
        "KRABBY_ALLOWED_ROUTINES": "zero_hold",
        "KRABBY_CAN_INTERFACES": "can0",
        "KRABBY_CALIBRATION_FILE": "<unset>",
    }.items():
        assert f"krabby-bench-hal-check: setting {name}={value}" in proc.stdout
    assert proc.stdout.index("setting KRABBY_CAN_INTERFACES") < proc.stdout.index("REFUSED")


def test_check_with_no_local_file_logs_absent_and_goes_on(work: Path) -> None:
    proc = run_check(work, None)
    assert "absent" in proc.stdout
    assert "setting KRABBY_BENCH_CONTROL_CORE=<unset>" in proc.stdout
    assert "not a git checkout" in refused(proc)

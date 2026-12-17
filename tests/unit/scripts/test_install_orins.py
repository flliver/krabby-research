"""P1r: install.sh for both Orins, run for real against a fake root.

install.sh runs unchanged, with `id`, `install`, `systemctl` and `sha256sum` shimmed on PATH:
`install` copies into a temp folder standing in for /, and `systemctl` only logs. Nothing here
needs root, touches systemd or starts anything. `systemd-analyze verify` then checks the rendered
unit files under that fake root (`--root`), with stub executables where the units expect them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[3] / "scripts" / "jetson" / "krabby-bench-hal"
INSTALL = BENCH / "install.sh"
UNITS = ("krabby-bench-hal.service", "krabby-bench-portal.service")
SCRIPTS = ("krabby-bench-can-up", "krabby-bench-hal-check")
USERS = {"bench-orin": "nicks-bench-orin", "robot-orin": "krabigail"}

SHIM_ID = """#!/bin/bash
[ "${1-}" = -u ] && { echo 0; exit 0; }
case "${1-}" in nicks-bench-orin|krabigail) exit 0 ;; esac
exit 1
"""

# install -D -m MODE -o U -g G SRC DST: copy SRC to $FAKEROOT/DST with MODE.
SHIM_INSTALL = """#!/bin/bash
mode=
while [ $# -gt 2 ]; do
    case $1 in -D) shift ;; -m) mode=$2; shift 2 ;; -o|-g) shift 2 ;; *) echo "shim install: $1"; exit 2 ;; esac
done
mkdir -p "$FAKEROOT$(dirname "$2")"
cp "$1" "$FAKEROOT$2"
chmod "$mode" "$FAKEROOT$2"
"""

SHIM_SYSTEMCTL = """#!/bin/bash
echo "$*" >> "$FAKEROOT/systemctl.log"
case "${1-}" in is-active) echo inactive; exit 3 ;; is-enabled) echo enabled ;; esac
"""

# Hash the fake root's copy of an absolute path when it has one.
SHIM_SHA = """#!/bin/bash
args=()
for a in "$@"; do if [ -e "$FAKEROOT$a" ]; then args+=("$FAKEROOT$a"); else args+=("$a"); fi; done
exec "$REAL_SHA256SUM" "${args[@]}"
"""


def run_install(tmp_path: Path, *args: str, shim_id: str = SHIM_ID) -> tuple[subprocess.CompletedProcess, Path]:
    root = tmp_path / "root"
    shims = tmp_path / "shims"
    root.mkdir(parents=True)
    shims.mkdir()
    for name, text in {"id": shim_id, "install": SHIM_INSTALL, "systemctl": SHIM_SYSTEMCTL, "sha256sum": SHIM_SHA}.items():
        (shims / name).write_text(text)
        (shims / name).chmod(0o755)
    env = {
        "PATH": f"{shims}:{os.environ['PATH']}",
        "FAKEROOT": str(root),
        "REAL_SHA256SUM": shutil.which("sha256sum") or "/usr/bin/sha256sum",
    }
    proc = subprocess.run(["bash", str(INSTALL), *args], env=env, capture_output=True, text=True, timeout=60)
    return proc, root


def systemctl_calls(root: Path) -> list[str]:
    log = root / "systemctl.log"
    return log.read_text().splitlines() if log.exists() else []


def installed(root: Path, path: str) -> Path:
    return root / path.lstrip("/")


def assert_installed_files(root: Path, orin: str) -> None:
    assert installed(root, "/etc/krabby/krabby-bench-hal.env").read_bytes() == (BENCH / f"{orin}.env").read_bytes()
    for script in SCRIPTS:
        dst = installed(root, f"/usr/local/sbin/{script}")
        assert dst.read_bytes() == (BENCH / script).read_bytes()
        assert dst.stat().st_mode & 0o777 == 0o755
    for unit in UNITS:
        assert installed(root, f"/etc/systemd/system/{unit}").stat().st_mode & 0o777 == 0o644
    # Never a local env file.
    assert not installed(root, "/etc/krabby/krabby-bench-hal.local.env").exists()


def assert_enables_both_and_starts_nothing(root: Path) -> None:
    calls = systemctl_calls(root)
    assert calls[:2] == ["daemon-reload", "enable krabby-bench-hal.service krabby-bench-portal.service"]
    for call in calls[2:]:
        assert call.split()[0] in ("is-active", "is-enabled"), call


@pytest.mark.parametrize("args", [(), ("bench-orin",)])
def test_bench_install_is_byte_identical_to_the_repo(tmp_path: Path, args: tuple[str, ...]) -> None:
    proc, root = run_install(tmp_path, *args)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for unit in UNITS:
        assert installed(root, f"/etc/systemd/system/{unit}").read_bytes() == (BENCH / unit).read_bytes(), unit
    assert_installed_files(root, "bench-orin")
    assert_enables_both_and_starts_nothing(root)
    assert "DIFFERENT" not in proc.stdout and "rendered" not in proc.stdout
    assert proc.stdout.count("(same as repo ") == 5


def test_robot_install_differs_from_the_repo_only_in_user_and_home(tmp_path: Path) -> None:
    proc, root = run_install(tmp_path, "robot-orin")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert_installed_files(root, "robot-orin")
    # P1r check 2: `install.sh robot-orin` still enables krabby-bench-hal beside B6's portal unit.
    assert_enables_both_and_starts_nothing(root)
    assert "DIFFERENT" not in proc.stdout
    expected_keys = {"User", "WorkingDirectory", "ExecStartPre", "ExecStart"}
    for unit in UNITS:
        repo = (BENCH / unit).read_text().splitlines(keepends=True)
        robot = installed(root, f"/etc/systemd/system/{unit}").read_text().splitlines(keepends=True)
        assert len(robot) == len(repo), unit
        changed_keys = set()
        for before, after in zip(repo, robot):
            if before == after:
                continue
            assert not before.lstrip().startswith(("#", ";")), f"{unit}: a comment changed: {before!r}"
            if before == "User=nicks-bench-orin\n":
                assert after == "User=krabigail\n"
            else:
                assert "/home/nicks-bench-orin/" in before, f"{unit}: unexpected change {before!r} -> {after!r}"
                assert after == before.replace("/home/nicks-bench-orin/", "/home/krabigail/")
            changed_keys.add(before.split("=", 1)[0])
        assert changed_keys == expected_keys, unit
        # Nothing the robot's systemd reads still names the bench user.
        assert not any("nicks-bench-orin" in line for line in robot if not line.lstrip().startswith(("#", ";"))), unit
        assert "rendered for krabigail; the repo copy is " in proc.stdout


def test_robot_units_name_the_robot_checkout_and_venv(tmp_path: Path) -> None:
    proc, root = run_install(tmp_path, "robot-orin")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    hal = installed(root, "/etc/systemd/system/krabby-bench-hal.service").read_text()
    assert "\nUser=krabigail\n" in hal
    assert "\nWorkingDirectory=/home/krabigail/krabby-hal/krabby-research\n" in hal
    assert "\nExecStartPre=/usr/local/sbin/krabby-bench-hal-check /home/krabigail/krabby-hal/venv/bin/python\n" in hal
    assert "\nExecStart=/home/krabigail/krabby-hal/venv/bin/python -u -m hal.server.jetson.main " in hal
    # The command line, duty caps included, is the repo's with only the home changed.
    (repo_exec,) = [l for l in (BENCH / "krabby-bench-hal.service").read_text().splitlines() if l.startswith("ExecStart=")]
    (robot_exec,) = [l for l in hal.splitlines() if l.startswith("ExecStart=")]
    assert robot_exec == repo_exec.replace("/home/nicks-bench-orin/", "/home/krabigail/")
    assert " --stm --stm-max-duty 0.3" in robot_exec
    assert "\nConflicts=krabby-locomotion.service\n" in hal


@pytest.mark.parametrize("args", [("robot",), ("krabigail",), ("bench-orin", "robot-orin")])
def test_install_refuses_an_unknown_orin_or_extra_arguments_and_installs_nothing(tmp_path: Path, args: tuple[str, ...]) -> None:
    proc, root = run_install(tmp_path, *args)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert list(p for p in root.rglob("*") if p.is_file()) == []
    assert systemctl_calls(root) == []


def test_install_refuses_when_the_orins_user_is_missing(tmp_path: Path) -> None:
    # robot-orin on the bench Orin (no krabigail there): refuses before installing anything.
    bench_only = '#!/bin/bash\n[ "${1-}" = -u ] && { echo 0; exit 0; }\n[ "${1-}" = nicks-bench-orin ]\n'
    proc, root = run_install(tmp_path, "robot-orin", shim_id=bench_only)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "krabigail doesn't exist" in proc.stdout
    assert list(p for p in root.rglob("*") if p.is_file()) == []
    assert systemctl_calls(root) == []


def env_lines(name: str) -> dict[str, str]:
    lines = [l for l in (BENCH / name).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    return dict(l.split("=", 1) for l in lines)


def test_robot_env_file_is_can0_brs_off_its_checkout_and_the_local_portal() -> None:
    assert env_lines("robot-orin.env") == {
        "KRABBY_CAN_INTERFACES": "can0",
        "KRABBY_CAN_BRS": "0",
        "PYTHONPATH": "/home/krabigail/krabby-hal/krabby-research",
        # P1r decision 10: the local portal, never the fleet shim (the unit's default 127.0.0.1).
        "KRABBY_BENCH_TELEOP_URL": "ws://127.0.0.1:9100/ws/robot",
    }


def test_each_env_files_pythonpath_is_its_rendered_working_directory(tmp_path: Path) -> None:
    for orin, user in USERS.items():
        proc, root = run_install(tmp_path / orin, orin)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        hal = installed(root, "/etc/systemd/system/krabby-bench-hal.service").read_text()
        assert f"\nWorkingDirectory={env_lines(f'{orin}.env')['PYTHONPATH']}\n" in hal, orin
        assert f"/home/{user}/krabby-hal/krabby-research" == env_lines(f"{orin}.env")["PYTHONPATH"]


@pytest.mark.parametrize("orin", sorted(USERS))
def test_systemd_analyze_verify_passes_on_the_installed_units(tmp_path: Path, orin: str) -> None:
    analyze = shutil.which("systemd-analyze")
    if analyze is None:
        if os.environ.get("CI"):
            pytest.fail("systemd-analyze is missing on CI")
        pytest.skip("no systemd-analyze here")
    proc, root = run_install(tmp_path, orin)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # What the units reference: the stock targets and slices, and stub executables.
    lib = root / "usr" / "lib" / "systemd" / "system"
    lib.mkdir(parents=True)
    for pattern in ("*.target", "*.slice"):
        for f in Path("/usr/lib/systemd/system").glob(pattern):
            if f.exists():  # skips dangling links
                shutil.copyfile(f, lib / f.name)
    stub = root / "home" / USERS[orin] / "krabby-hal" / "venv" / "bin" / "python"
    stub.parent.mkdir(parents=True)
    stub.write_text("#!/bin/sh\n")
    stub.chmod(0o755)
    units = [str(installed(root, f"/etc/systemd/system/{u}")) for u in UNITS]
    out = subprocess.run(
        [analyze, "verify", "--man=no", f"--root={root}", *units], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "krabby-bench" not in out.stdout + out.stderr, out.stdout + out.stderr

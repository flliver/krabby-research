"""Unit tests for the krabby CLI package (AC8)."""
from __future__ import annotations

import sys
import types
from pathlib import Path


# ---------------------------------------------------------------------------
# _state: image-ref resolution and state roundtrip
# ---------------------------------------------------------------------------

from krabby._state import (
    DEFAULT_TAG,
    ECR_REPO,
    resolve_image_ref,
    load_state,
    save_state,
    installed_image,
)
from krabby.firmware import apply_channel_to_firmware_args, pop_channel_flag


class TestResolveImageRef:
    def test_none_returns_default(self):
        assert resolve_image_ref(None) == f"{ECR_REPO}:{DEFAULT_TAG}"

    def test_default_tag_is_release_latest(self):
        # Task E: kit owners track the stable release line by default.
        assert DEFAULT_TAG == "release-latest"

    def test_bare_tag_is_prefixed(self):
        assert resolve_image_ref("v1.2.3") == f"{ECR_REPO}:v1.2.3"

    def test_fully_qualified_uri_returned_as_is(self):
        uri = "ghcr.io/org/krabby-locomotion:latest"
        assert resolve_image_ref(uri) == uri

    def test_ecr_uri_with_tag_returned_as_is(self):
        uri = f"{ECR_REPO}:some-tag"
        assert resolve_image_ref(uri) == uri

    def test_channel_main_maps_to_main_latest(self):
        assert resolve_image_ref(channel="main") == f"{ECR_REPO}:main-latest"

    def test_channel_release_maps_to_release_latest(self):
        assert resolve_image_ref(channel="release") == f"{ECR_REPO}:release-latest"

    def test_channel_and_image_mutually_exclusive(self):
        import pytest
        with pytest.raises(ValueError, match="--channel or --image"):
            resolve_image_ref("main-latest", channel="main")


class TestChannelFirmwareArgs:
    def test_pop_channel_from_update(self):
        ch, rest = pop_channel_flag(["update", "--channel", "main", "/dev/ttyACM0"])
        assert ch == "main"
        assert rest == ["update", "/dev/ttyACM0"]

    def test_apply_main_injects_branch(self):
        assert apply_channel_to_firmware_args(["update"], "main") == ["update", "main"]
        assert apply_channel_to_firmware_args(
            ["update", "/dev/ttyACM0"], "main"
        ) == ["update", "main", "/dev/ttyACM0"]

    def test_apply_release_omits_branch(self):
        assert apply_channel_to_firmware_args(["update"], "release") == ["update"]
        assert apply_channel_to_firmware_args(
            ["update", "/dev/ttyACM0"], "release"
        ) == ["update", "/dev/ttyACM0"]

    def test_apply_release_keeps_specific_release_branch(self):
        assert apply_channel_to_firmware_args(
            ["update", "release/0.2.17"], "release"
        ) == ["update", "release/0.2.17"]


class TestChannelCli:
    """Argv → command path for ``--channel`` on update and firmware update."""

    def test_update_channel_main_pulls_main_latest(self, monkeypatch):
        from krabby import __main__ as krabby_main

        captured = {}

        def fake_pull(ref):
            captured["ref"] = ref
            return "sha256:deadbeef"

        monkeypatch.setattr("krabby.update.pull", fake_pull)
        monkeypatch.setattr("krabby.update.save_state", lambda ref, digest: None)
        monkeypatch.setattr(sys, "argv", ["krabby", "update", "--channel", "main"])
        krabby_main.main()
        assert captured["ref"] == f"{ECR_REPO}:main-latest"

    def test_update_channel_release_pulls_release_latest(self, monkeypatch):
        from krabby import __main__ as krabby_main

        captured = {}

        def fake_pull(ref):
            captured["ref"] = ref
            return "sha256:deadbeef"

        monkeypatch.setattr("krabby.update.pull", fake_pull)
        monkeypatch.setattr("krabby.update.save_state", lambda ref, digest: None)
        monkeypatch.setattr(sys, "argv", ["krabby", "update", "--channel", "release"])
        krabby_main.main()
        assert captured["ref"] == f"{ECR_REPO}:release-latest"

    def _firmware_capture(self, monkeypatch, argv):
        from krabby import __main__ as krabby_main

        captured = {}

        def fake_firmware_cmd(ref, args, interactive=False):
            captured["ref"] = ref
            captured["args"] = list(args)
            return ["docker"]

        monkeypatch.setattr("krabby.firmware.firmware_cmd", fake_firmware_cmd)
        monkeypatch.setattr(
            "krabby.firmware.subprocess.run",
            lambda cmd: type("R", (), {"returncode": 0})(),
        )
        monkeypatch.setattr("krabby.firmware.sys.exit", lambda _code: None)
        monkeypatch.setattr(sys, "argv", argv)
        krabby_main.main()
        return captured

    def test_firmware_update_channel_main_on_subparser(self, monkeypatch):
        # ``krabby firmware --channel main update``
        captured = self._firmware_capture(
            monkeypatch, ["krabby", "firmware", "--channel", "main", "update"]
        )
        assert captured["ref"] == f"{ECR_REPO}:main-latest"
        assert captured["args"] == ["update", "main"]

    def test_firmware_update_channel_main_in_remainder(self, monkeypatch):
        # ``krabby firmware update --channel main`` (flag inside REMAINDER)
        captured = self._firmware_capture(
            monkeypatch, ["krabby", "firmware", "update", "--channel", "main"]
        )
        assert captured["ref"] == f"{ECR_REPO}:main-latest"
        assert captured["args"] == ["update", "main"]

    def test_firmware_update_channel_release_omits_branch(self, monkeypatch):
        captured = self._firmware_capture(
            monkeypatch, ["krabby", "firmware", "--channel", "release", "update"]
        )
        assert captured["ref"] == f"{ECR_REPO}:release-latest"
        assert captured["args"] == ["update"]


class TestStateRoundtrip:
    def test_load_returns_empty_dict_when_no_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr("krabby._state.STATE_PATH", tmp_path / "state.json")
        assert load_state() == {}

    def test_save_and_load(self, tmp_path, monkeypatch):
        path = tmp_path / "krabby" / "state.json"
        monkeypatch.setattr("krabby._state.STATE_PATH", path)
        save_state("myrepo:mytag", "sha256:abc")
        assert load_state() == {"image_ref": "myrepo:mytag", "digest": "sha256:abc"}

    def test_installed_image_returns_none_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr("krabby._state.STATE_PATH", tmp_path / "state.json")
        assert installed_image() is None

    def test_installed_image_returns_saved_ref(self, tmp_path, monkeypatch):
        path = tmp_path / "krabby" / "state.json"
        monkeypatch.setattr("krabby._state.STATE_PATH", path)
        save_state("myrepo:tag", "sha256:xyz")
        assert installed_image() == "myrepo:tag"

    def test_corrupt_state_file_returns_empty(self, tmp_path, monkeypatch):
        path = tmp_path / "state.json"
        path.write_text("not-json")
        monkeypatch.setattr("krabby._state.STATE_PATH", path)
        assert load_state() == {}


class TestStateHome:
    """State must live in the invoking user's home even under `sudo krabby install`,
    so the user's later unprivileged run/firmware commands read the same file."""

    def test_uses_sudo_user_home(self, monkeypatch):
        import sys, types
        import krabby._state as st
        monkeypatch.setenv("SUDO_USER", "krabby")
        monkeypatch.setitem(sys.modules, "pwd",
                            types.SimpleNamespace(getpwnam=lambda u: types.SimpleNamespace(pw_dir=f"/home/{u}")))
        assert str(st._state_home()) == "/home/krabby"

    def test_no_sudo_uses_real_home(self, monkeypatch):
        import krabby._state as st
        monkeypatch.delenv("SUDO_USER", raising=False)
        monkeypatch.setattr("krabby._state.Path.home", lambda: st.Path("/home/me"))
        assert str(st._state_home()) == "/home/me"

    def test_unknown_sudo_user_falls_back(self, monkeypatch):
        import sys, types
        import krabby._state as st
        monkeypatch.setenv("SUDO_USER", "ghost")
        def _boom(_u):
            raise KeyError(_u)
        monkeypatch.setitem(sys.modules, "pwd", types.SimpleNamespace(getpwnam=_boom))
        monkeypatch.setattr("krabby._state.Path.home", lambda: st.Path("/home/me"))
        assert str(st._state_home()) == "/home/me"


class TestVersion:
    """`krabby --version` is read from package metadata (set from the release tag),
    so it can never drift from the published version — nothing to bump by hand."""

    def test_reads_installed_metadata(self, monkeypatch):
        import krabby.__main__ as m
        monkeypatch.setattr(m, "_pkg_version", lambda name: "9.9.9")
        assert m._version() == "9.9.9"

    def test_fallback_when_not_installed(self, monkeypatch):
        import krabby.__main__ as m
        from importlib.metadata import PackageNotFoundError
        def _missing(name):
            raise PackageNotFoundError(name)
        monkeypatch.setattr(m, "_pkg_version", _missing)
        assert m._version() == "0+unknown"

    def test_version_flag_prints_metadata_version(self, monkeypatch, capsys):
        import krabby.__main__ as m
        monkeypatch.setattr(m, "_pkg_version", lambda name: "1.2.3")
        monkeypatch.setattr(sys, "argv", ["krabby", "--version"])
        try:
            m.main()
            raise AssertionError("expected SystemExit from --version")
        except SystemExit as e:
            assert e.code == 0
        assert "krabby 1.2.3" in capsys.readouterr().out


class TestBootService:
    """`krabby install` installs a systemd unit to start `krabby run` on boot
    (default on); `--no-launch-on-startup` tears it down."""

    def test_unit_content(self):
        import krabby._host as h
        u = h._boot_service_unit("/usr/local/bin/krabby", "krabby")
        assert "ExecStart=/usr/local/bin/krabby run" in u
        assert "User=krabby" in u
        assert "ExecStop=/usr/bin/docker stop krabby" in u
        assert "WantedBy=multi-user.target" in u
        assert "Requires=docker.service" in u
        assert "krabby-agent.service" in u
        assert "Restart=always" in u
        assert "Requires=docker.service krabby-poweroff.path" in u

    def test_enable_writes_unit_and_enables(self, tmp_path, monkeypatch):
        import krabby._host as h
        calls = []
        monkeypatch.setattr(h, "_BOOT_SERVICE_PATH", tmp_path / "krabby-locomotion.service")
        monkeypatch.setattr(h.shutil, "which",
                            lambda n: "/usr/bin/systemctl" if n == "systemctl" else "/usr/local/bin/krabby")
        monkeypatch.setattr(h, "_run", lambda cmd: calls.append(cmd) or 0)
        monkeypatch.setenv("SUDO_USER", "krabby")
        assert h._ensure_boot_service(True) is True
        unit = (tmp_path / "krabby-locomotion.service").read_text()
        assert "ExecStart=/usr/local/bin/krabby run" in unit
        assert "User=krabby" in unit
        assert ["systemctl", "enable", "krabby-locomotion.service"] in calls

    def test_idempotent_when_unit_unchanged(self, tmp_path, monkeypatch):
        import krabby._host as h
        path = tmp_path / "krabby-locomotion.service"
        monkeypatch.setattr(h, "_BOOT_SERVICE_PATH", path)
        monkeypatch.setattr(h.shutil, "which",
                            lambda n: "/usr/bin/systemctl" if n == "systemctl" else "/usr/local/bin/krabby")
        monkeypatch.setattr(h, "_run", lambda cmd: 0)
        monkeypatch.setenv("SUDO_USER", "krabby")
        path.write_text(h._boot_service_unit("/usr/local/bin/krabby", "krabby"))
        mtime = path.stat().st_mtime_ns
        assert h._ensure_boot_service(True) is True
        assert path.stat().st_mtime_ns == mtime  # not rewritten

    def test_disable_removes_unit(self, tmp_path, monkeypatch):
        import krabby._host as h
        path = tmp_path / "krabby-locomotion.service"
        path.write_text("stale")
        calls = []
        monkeypatch.setattr(h, "_BOOT_SERVICE_PATH", path)
        monkeypatch.setattr(h.shutil, "which", lambda n: "/usr/bin/systemctl")
        monkeypatch.setattr(h, "_run", lambda cmd: calls.append(cmd) or 0)
        assert h._ensure_boot_service(False) is True
        assert not path.exists()
        assert ["systemctl", "disable", "--now", "krabby-locomotion.service"] in calls

    def test_skips_without_systemctl(self, monkeypatch):
        import krabby._host as h
        monkeypatch.setattr(h.shutil, "which", lambda n: None)
        assert h._ensure_boot_service(True) is True  # graceful no-op on non-systemd hosts


class TestPoweroffBridge:
    def _paths(self, tmp_path, monkeypatch):
        import krabby._host as h
        runtime = tmp_path / "run" / "krabby"
        runtime.mkdir(parents=True)
        monkeypatch.setattr(h, "_POWER_BRIDGE_DIR", runtime)
        monkeypatch.setattr(h, "_POWER_REQUEST_PATH", runtime / "poweroff.request")
        monkeypatch.setattr(h, "_POWER_READY_PATH", runtime / "poweroff.ready")
        monkeypatch.setattr(h, "_POWER_PATH_UNIT_PATH", tmp_path / "krabby-poweroff.path")
        monkeypatch.setattr(h, "_POWER_SERVICE_UNIT_PATH", tmp_path / "krabby-poweroff.service")
        monkeypatch.setattr(h, "_POWER_TMPFILES_PATH", tmp_path / "krabby-poweroff.conf")
        return h

    def test_installs_and_enables_the_path_unit(self, tmp_path, monkeypatch):
        h = self._paths(tmp_path, monkeypatch)
        calls = []
        monkeypatch.setattr(h.shutil, "which", lambda name: "/usr/bin/systemctl")
        monkeypatch.setattr(h, "_run", lambda cmd: calls.append(cmd) or 0)

        assert h._ensure_poweroff_bridge() is True

        assert f"PathExists={h._POWER_REQUEST_PATH}" in h._POWER_PATH_UNIT_PATH.read_text()
        service = h._POWER_SERVICE_UNIT_PATH.read_text()
        assert "ExecStart=/usr/bin/sleep 2" in service
        assert "ExecStart=/usr/bin/systemctl --no-block poweroff" in service
        assert str(h._POWER_READY_PATH) in h._POWER_TMPFILES_PATH.read_text()
        assert ["systemctl", "enable", "--now", "krabby-poweroff.path"] in calls

    def test_removes_a_stale_request_before_enabling(self, tmp_path, monkeypatch):
        h = self._paths(tmp_path, monkeypatch)
        h._POWER_REQUEST_PATH.write_text("stale\n")
        monkeypatch.setattr(h.shutil, "which", lambda name: "/usr/bin/systemctl")
        monkeypatch.setattr(h, "_run", lambda cmd: 0)

        assert h._ensure_poweroff_bridge() is True
        assert not h._POWER_REQUEST_PATH.exists()

    def test_skips_without_systemd(self, monkeypatch):
        import krabby._host as h
        monkeypatch.setattr(h.shutil, "which", lambda name: None)

        assert h._ensure_poweroff_bridge() is True

    def test_bridge_install_is_independent_of_autostart(self, monkeypatch):
        import krabby._host as h
        calls = []
        for name in (
            "_ensure_udev_rule",
            "_ensure_sen0581_udev",
            "_ensure_pro_controller_udev",
            "_ensure_pro_controller_led_udev",
            "_ensure_hid_nintendo",
            "_ensure_bt_input_conf",
        ):
            monkeypatch.setattr(h, name, lambda: True)
        monkeypatch.setattr(
            h, "_ensure_poweroff_bridge", lambda: calls.append("bridge") or True)
        monkeypatch.setattr(
            h,
            "_ensure_boot_service",
            lambda enabled: calls.append(("autostart", enabled)) or True,
        )
        monkeypatch.setattr(h, "_ensure_dialout", lambda: None)

        h.run_host_setup(launch_on_startup=False)

        assert calls == ["bridge", ("autostart", False)]


class TestDkmsEnsureInstalled:
    """`krabby install`'s DKMS step must be idempotent: a module left in the
    'added' or 'built' state by an interrupted run should resume, not fail on
    `dkms add` (regression — that aborted every re-run)."""

    def _run_recorder(self, monkeypatch):
        import krabby._host as h
        calls = []
        monkeypatch.setattr(h, "_run", lambda cmd: calls.append(cmd) or 0)
        return h, calls

    def _verbs(self, calls):
        return [c[1] for c in calls if c[:1] == ["dkms"]]

    def test_fresh_module_adds_builds_installs(self, monkeypatch):
        h, calls = self._run_recorder(monkeypatch)
        monkeypatch.setattr(h, "_dkms_state", lambda p, v: None)
        assert h._dkms_ensure_installed(Path("/src"), "nintendo", "3.2") is True
        assert self._verbs(calls) == ["add", "build", "install"]

    def test_already_added_skips_add(self, monkeypatch):
        h, calls = self._run_recorder(monkeypatch)
        monkeypatch.setattr(h, "_dkms_state", lambda p, v: "added")
        assert h._dkms_ensure_installed(Path("/src"), "nintendo", "3.2") is True
        assert self._verbs(calls) == ["build", "install"]  # no add

    def test_already_built_only_installs(self, monkeypatch):
        h, calls = self._run_recorder(monkeypatch)
        monkeypatch.setattr(h, "_dkms_state", lambda p, v: "built")
        assert h._dkms_ensure_installed(Path("/src"), "nintendo", "3.2") is True
        assert self._verbs(calls) == ["install"]

    def test_already_installed_does_nothing(self, monkeypatch):
        h, calls = self._run_recorder(monkeypatch)
        monkeypatch.setattr(h, "_dkms_state", lambda p, v: "installed")
        assert h._dkms_ensure_installed(Path("/src"), "nintendo", "3.2") is True
        assert self._verbs(calls) == []

    def test_add_failure_returns_false(self, monkeypatch):
        import krabby._host as h
        monkeypatch.setattr(h, "_dkms_state", lambda p, v: None)
        monkeypatch.setattr(h, "_run", lambda cmd: 1)  # add fails
        assert h._dkms_ensure_installed(Path("/src"), "nintendo", "3.2") is False

    def test_dkms_state_parses_status(self, monkeypatch):
        import krabby._host as h
        monkeypatch.setattr(
            h.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(
                stdout="nintendo/3.2, 5.15.148-tegra, aarch64: installed\n", returncode=0),
        )
        assert h._dkms_state("nintendo", "3.2") == "installed"

    def test_dkms_state_added(self, monkeypatch):
        import krabby._host as h
        monkeypatch.setattr(
            h.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(stdout="nintendo/3.2: added\n", returncode=0),
        )
        assert h._dkms_state("nintendo", "3.2") == "added"

    def test_dkms_state_absent(self, monkeypatch):
        import krabby._host as h
        monkeypatch.setattr(
            h.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(stdout="", returncode=0),
        )
        assert h._dkms_state("nintendo", "3.2") is None


class TestInstallLaunchFlag:
    """`--launch-on-startup` defaults to true; `--no-launch-on-startup` opts out."""

    def _run_install(self, monkeypatch, argv):
        cap = {}
        monkeypatch.setattr(
            "krabby.install.cmd_install",
            lambda image_ref=None, channel=None, launch_on_startup=True: cap.update(
                image=image_ref, channel=channel, launch=launch_on_startup
            ),
        )
        monkeypatch.setattr(sys, "argv", argv)
        krabby_main.main()
        return cap

    def test_default_is_true(self, monkeypatch):
        assert self._run_install(monkeypatch, ["krabby", "install"])["launch"] is True

    def test_no_launch_on_startup_disables(self, monkeypatch):
        assert self._run_install(monkeypatch, ["krabby", "install", "--no-launch-on-startup"])["launch"] is False

    def test_explicit_launch_on_startup(self, monkeypatch):
        assert self._run_install(monkeypatch, ["krabby", "install", "--launch-on-startup"])["launch"] is True


# ---------------------------------------------------------------------------
# _docker: command construction
# ---------------------------------------------------------------------------

from krabby._docker import (
    fleet_hal_cmd,
    firmware_cmd,
    gamepad_cmd,
    gpu_flags,
    host_network_flags,
    network_flags,
    run_cmd,
    serial_device_flags,
)


class TestGpuFlags:
    def test_aarch64_returns_runtime_nvidia(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        assert gpu_flags() == ["--runtime=nvidia"]

    def test_x86_64_returns_gpus_all(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        assert gpu_flags() == ["--gpus", "all"]


class TestHostNetworkFlags:
    def test_aarch64_uses_host_networking(self, monkeypatch):
        # Tegra kernels lack the iptables `raw` table Docker's bridge needs, so
        # *any* bridge container fails — the Jetson path must use host net.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        assert host_network_flags() == ["--network", "host"]

    def test_x86_64_adds_nothing(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        assert host_network_flags() == []


class TestNetworkFlags:
    def test_aarch64_uses_host_networking(self, monkeypatch):
        # Host networking exposes the ZMQ endpoints; `-p` would be redundant.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        assert network_flags() == ["--network", "host"]

    def test_x86_64_publishes_ports(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        assert network_flags() == ["-p", "6001:6001", "-p", "6002:6002"]


class TestSerialDeviceFlags:
    def test_returns_device_flags_for_each_port(self, monkeypatch):
        monkeypatch.setattr(
            "krabby._docker.glob.glob",
            lambda pattern: {
                "/dev/ttyACM*": ["/dev/ttyACM0"],
                "/dev/ttyUSB*": ["/dev/ttyUSB0", "/dev/ttyUSB1"],
            }.get(pattern, []),
        )
        flags = serial_device_flags()
        assert flags == [
            "--device", "/dev/ttyACM0",
            "--device", "/dev/ttyUSB0",
            "--device", "/dev/ttyUSB1",
        ]

    def test_returns_empty_when_no_devices(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        assert serial_device_flags() == []


class TestRunCmd:
    def test_contains_privileged_and_dev_mount(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = run_cmd("myimage:tag", [])
        assert "--privileged" in cmd
        assert "-v" in cmd
        assert "/dev:/dev" in cmd
        assert "/run/krabby:/run/krabby" in cmd

    def test_contains_gpu_flags(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = run_cmd("myimage:tag", [])
        assert "--runtime=nvidia" in cmd

    def test_contains_zmq_ports(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = run_cmd("myimage:tag", [])
        assert "-p" in cmd
        assert "6001:6001" in cmd
        assert "6002:6002" in cmd

    def test_aarch64_uses_host_network_not_published_ports(self, monkeypatch):
        # Regression: on Jetson the bridge driver fails to publish ports
        # (kernel lacks iptables `raw`), so the run command must use host net.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = run_cmd("myimage:tag", [])
        assert "--network" in cmd and "host" in cmd
        assert "-p" not in cmd

    def test_extra_args_appended(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = run_cmd("myimage:tag", ["--checkpoint", "/path/to/ckpt.pt"])
        assert cmd[-2:] == ["--checkpoint", "/path/to/ckpt.pt"]

    def test_image_in_cmd(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = run_cmd("myrepo:mytag", [])
        assert "myrepo:mytag" in cmd

    def test_dev_mount_covers_input_and_serial_devices(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = run_cmd("myimage:tag", [])
        # /dev:/dev exposes /dev/ttyACM*, /dev/ttyUSB*, /dev/input/js*, /dev/input/event*
        assert "/dev:/dev" in cmd

    def test_extra_mounts_inserted_before_image(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = run_cmd("myimage:tag", [], extra_mounts=["/tmp/repo:/workspace"])
        img_idx = cmd.index("myimage:tag")
        assert "-v" in cmd[:img_idx]
        assert "/tmp/repo:/workspace" in cmd[:img_idx]

    def test_multiple_extra_mounts(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = run_cmd("myimage:tag", [], extra_mounts=["/a:/a", "/b:/b"])
        img_idx = cmd.index("myimage:tag")
        docker_flags = cmd[:img_idx]
        v_indices = [i for i, x in enumerate(docker_flags) if x == "-v"]
        mounts = [docker_flags[i + 1] for i in v_indices]
        assert "/a:/a" in mounts
        assert "/b:/b" in mounts

    def test_no_extra_mounts_when_not_provided(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd_no_mounts = run_cmd("myimage:tag", [])
        cmd_empty_mounts = run_cmd("myimage:tag", [], extra_mounts=[])
        assert cmd_no_mounts == cmd_empty_mounts


class TestGamepadCmd:
    def test_entrypoint_is_bash(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = gamepad_cmd("myimage:tag", [])
        idx = cmd.index("--entrypoint")
        assert cmd[idx + 1] == "bash"

    def test_launches_server_and_client(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        script = " ".join(gamepad_cmd("myimage:tag", []))
        # The single container brings up both the HAL server and the krabby-uno client.
        assert "krabby-hal-server-jetson" in script
        assert "--control-source gamepad" in script
        assert "krabby-uno" in script

    def test_forwards_signals_for_clean_shutdown(self):
        script = " ".join(gamepad_cmd("myimage:tag", []))
        assert "trap" in script

    def test_exposes_zmq_ports(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = gamepad_cmd("myimage:tag", [])
        assert "6001:6001" in cmd
        assert "6002:6002" in cmd

    def test_dev_mount_and_privileged(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = gamepad_cmd("myimage:tag", [])
        assert "--privileged" in cmd
        assert "/dev:/dev" in cmd
        assert "/run/krabby:/run/krabby" in cmd

    def test_gpu_flags_included(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = gamepad_cmd("myimage:tag", [])
        assert "--runtime=nvidia" in cmd

    def test_extra_args_forwarded_to_uno_after_script(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = gamepad_cmd("myimage:tag", ["--device-id", "1", "--rate", "50"])
        # client args trail the script's $0 placeholder so they arrive as "$@" for krabby-uno
        assert cmd[-4:] == ["--device-id", "1", "--rate", "50"]
        c_idx = cmd.index("-c")
        bash_dollar0 = cmd.index("bash", c_idx + 2)  # the $0 placeholder after `-c <script>`
        assert bash_dollar0 < cmd.index("--device-id")

    def test_image_in_cmd(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        assert "myimage:tag" in gamepad_cmd("myimage:tag", [])

    def test_propagates_child_exit_status(self, monkeypatch):
        # A crashed server/client must fail `krabby run`, not look like a clean exit.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        script = " ".join(gamepad_cmd("myimage:tag", []))
        assert "wait -n" in script
        assert "status=$?" in script
        assert "exit $status" in script

    def test_starts_without_mcu_device(self, monkeypatch):
        # Missing /dev/ttyACM0 must not abort the launcher; fleet telemetry reports
        # mcu_present=false / mcu_missing while the stack stays up.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = gamepad_cmd("myimage:tag", [])
        script = cmd[cmd.index("-c") + 1]
        assert "MCU device not found" in script
        assert "warning:" in script
        assert "exit 1;" not in script
        assert "krabby-hal-server-jetson" in script
        assert script.index("krabby-hal-server-jetson") > script.index("warning:")

    def test_robot_value_injected_into_server(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = gamepad_cmd("myimage:tag", ["--robot", "go2"])
        script = " ".join(cmd)
        assert "--control-source gamepad --robot go2" in script  # server matched to client
        assert cmd[-2:] == ["--robot", "go2"]                    # still forwarded to client via $@

    def test_stm_in_server_and_client_argv(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = gamepad_cmd("myimage:tag", ["--stm"])
        script = " ".join(cmd)
        assert "--control-source gamepad --stm " in script or "--control-source gamepad --stm --observation-bind" in script
        assert cmd[-1] == "--stm"

    def test_no_robot_leaves_server_default(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        assert "--robot" not in " ".join(gamepad_cmd("myimage:tag", []))

    def test_unknown_robot_not_injected_into_server(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        # only known topologies are injected server-side (guards against arg injection)
        script = " ".join(gamepad_cmd("myimage:tag", ["--robot", "bogus"]))
        assert "--control-source gamepad --observation-bind" in script

    def test_local_controller_tree_sets_pythonpath(self, monkeypatch):
        # Mount clone at /opt/krabby-research so host InputController is used.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        script = gamepad_cmd("myimage:tag", [])[gamepad_cmd("myimage:tag", []).index("-c") + 1]
        assert "/opt/krabby-research/controller" in script
        assert "PYTHONPATH=" in script

    def test_mcu_port_env_forwarded(self, monkeypatch):
        # Same as firmware_cmd: host KRABBY_MCU_PORT must reach the launch script.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = gamepad_cmd("myimage:tag", [])
        idx = cmd.index("KRABBY_MCU_PORT")
        assert cmd[idx - 1] == "-e"

    def test_xdg_runtime_dir_set_for_sdl(self, monkeypatch):
        # SDL/pygame print "XDG_RUNTIME_DIR is invalid or not set" without this.
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        cmd = gamepad_cmd("myimage:tag", [])
        assert "XDG_RUNTIME_DIR=/tmp/runtime-krabby" in cmd
        script = cmd[cmd.index("-c") + 1]
        assert "mkdir -p \"$XDG_RUNTIME_DIR\"" in script
        assert "chmod 700 \"$XDG_RUNTIME_DIR\"" in script


from krabby.run import cmd_run
from krabby import __main__ as krabby_main


class TestCmdRun:
    def _run(self, monkeypatch, *, fleet_enrolled=False, **kwargs):
        """Call cmd_run with the docker builders, subprocess, and sys.exit mocked.

        Returns ("gamepad"|"inference", captured_kwargs) so tests can assert which
        path ran and with what args.
        """
        captured = {"subprocess_cmds": []}

        def fake_gamepad_cmd(ref, extra_args, extra_mounts=None):
            captured.update(mode="gamepad", ref=ref, extra_args=extra_args, extra_mounts=extra_mounts)
            return ["docker", "run", ref]

        def fake_run_cmd(ref, extra_args, entrypoint=None, extra_mounts=None):
            captured.update(mode="inference", ref=ref, extra_args=extra_args, entrypoint=entrypoint, extra_mounts=extra_mounts)
            return ["docker", "run", ref]

        def fake_fleet_hal_cmd(ref, hal_argv, flat_mounts=None, extra_mounts=None):
            captured.update(mode="fleet", ref=ref, hal_argv=hal_argv, extra_mounts=extra_mounts)
            return ["docker", "run", ref]

        def fake_subprocess_run(cmd, **_kwargs):
            captured["subprocess_cmds"].append(list(cmd))
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr("krabby.run.gamepad_cmd", fake_gamepad_cmd)
        monkeypatch.setattr("krabby.run.run_cmd", fake_run_cmd)
        monkeypatch.setattr("krabby.run.fleet_hal_cmd", fake_fleet_hal_cmd)
        monkeypatch.setattr("krabby.run.fleet_enrolled", lambda: fleet_enrolled)
        monkeypatch.setattr("krabby.run.build_hal_argv", lambda args: ["--control-source", "portal", "--teleop-ip", "127.0.0.1", "--robot", "hex"])
        monkeypatch.setattr("krabby.run.fleet_volume_mounts", lambda _cfg: [])
        monkeypatch.setattr("krabby.run.load_config", lambda: {})
        monkeypatch.setattr("krabby.run.subprocess.run", fake_subprocess_run)
        monkeypatch.setattr("krabby.run.sys.exit", lambda _code: None)
        cmd_run(**kwargs)
        return captured

    def test_clears_krabby_container_before_docker_run(self, monkeypatch):
        # Boot unit / prior run owns --name krabby; clear like ExecStartPre.
        captured = self._run(monkeypatch, image_ref="img:tag")
        assert captured["subprocess_cmds"][0] == ["docker", "rm", "-f", "krabby"]
        assert captured["subprocess_cmds"][1][:2] == ["docker", "run"]

    def test_base_call_launches_gamepad_stack(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag")
        assert captured["mode"] == "gamepad"
        assert captured["extra_args"] == []

    def test_gamepad_only_flag_launches_gamepad_stack(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", gamepad_only=True)
        assert captured["mode"] == "gamepad"

    def test_gamepad_client_args_forwarded(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", gamepad_only=True, extra_args=["--device-id", "1"])
        assert captured["mode"] == "gamepad"
        assert captured["extra_args"] == ["--device-id", "1"]

    def test_checkpoint_args_select_inference(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", extra_args=["--checkpoint", "/ckpt.pt"])
        assert captured["mode"] == "inference"
        assert captured["extra_args"] == ["--checkpoint", "/ckpt.pt"]

    def test_explicit_entrypoint_selects_inference(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", entrypoint="krabby-hal-server-jetson")
        assert captured["mode"] == "inference"
        assert captured["entrypoint"] == "krabby-hal-server-jetson"

    def test_extra_mounts_passed_through_gamepad(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", extra_mounts=["/a:/a"])
        assert captured["mode"] == "gamepad"
        assert captured["extra_mounts"] == ["/a:/a"]

    def test_leading_double_dash_stripped_then_inference(self, monkeypatch):
        # argparse REMAINDER yields ["--", "--checkpoint", ...]; the `--` must not reach the container.
        captured = self._run(monkeypatch, image_ref="img:tag", extra_args=["--", "--checkpoint", "/ckpt.pt"])
        assert captured["mode"] == "inference"
        assert captured["extra_args"] == ["--checkpoint", "/ckpt.pt"]

    def test_gamepad_client_args_without_flag_stay_gamepad(self, monkeypatch):
        # client args like --device-id must NOT be misrouted to the inference server
        captured = self._run(monkeypatch, image_ref="img:tag", extra_args=["--device-id", "1"])
        assert captured["mode"] == "gamepad"
        assert captured["extra_args"] == ["--device-id", "1"]

    def test_gamepad_only_overrides_checkpoint(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", gamepad_only=True, extra_args=["--checkpoint", "/c"])
        assert captured["mode"] == "gamepad"

    def test_inference_passes_extra_mounts(self, monkeypatch):
        captured = self._run(monkeypatch, image_ref="img:tag", extra_args=["--checkpoint", "/c"], extra_mounts=["/a:/a"])
        assert captured["mode"] == "inference"
        assert captured["extra_mounts"] == ["/a:/a"]

    def test_fleet_enrolled_default_uses_fleet_hal(self, monkeypatch):
        captured = self._run(monkeypatch, fleet_enrolled=True, image_ref="img:tag")
        assert captured["mode"] == "fleet"
        assert "--teleop-ip" in " ".join(captured.get("hal_argv", []))

    def test_fleet_enrolled_checkpoint_still_fleet_not_legacy_inference(self, monkeypatch):
        captured = self._run(
            monkeypatch, fleet_enrolled=True, image_ref="img:tag", extra_args=["--checkpoint", "/c"]
        )
        assert captured["mode"] == "fleet"

    def test_fleet_enrolled_hal_argv_stm_from_locomotion_config(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)

        captured: dict[str, object] = {}

        def fake_fleet_hal_cmd(ref, hal_argv, flat_mounts=None, extra_mounts=None):
            captured.update(mode="fleet", hal_argv=hal_argv)

        def fake_subprocess_run(cmd, **_kwargs):
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr("krabby.run.fleet_hal_cmd", fake_fleet_hal_cmd)
        monkeypatch.setattr("krabby.run.fleet_enrolled", lambda: True)
        monkeypatch.setattr("krabby.run.gamepad_cmd", lambda *a, **k: ["docker"])
        monkeypatch.setattr("krabby.run.run_cmd", lambda *a, **k: ["docker"])
        monkeypatch.setattr("krabby.run.subprocess.run", fake_subprocess_run)
        monkeypatch.setattr("krabby.run.sys.exit", lambda _code: None)

        cmd_run(image_ref="img:tag")
        assert captured["mode"] == "fleet"
        hal_argv = captured["hal_argv"]
        assert isinstance(hal_argv, list)
        assert "--stm" in hal_argv

    def test_fleet_hal_cmd_docker_argv_includes_stm_hal_flag(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)
        hal_argv = lc.build_hal_argv([])
        cmd = fleet_hal_cmd("img:stm", hal_argv)
        assert "--stm" in cmd
        assert cmd[-1] == "--stm" or "--stm" in cmd[cmd.index("img:stm") + 1 :]

    def test_gamepad_run_client_argv_stm_from_locomotion_config(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)

        captured: dict[str, object] = {}

        def fake_gamepad_cmd(ref, extra_args, extra_mounts=None):
            captured.update(mode="gamepad", extra_args=extra_args)

        def fake_subprocess_run(cmd, **_kwargs):
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr("krabby.run.gamepad_cmd", fake_gamepad_cmd)
        monkeypatch.setattr("krabby.run.fleet_enrolled", lambda: False)
        monkeypatch.setattr("krabby.run.run_cmd", lambda *a, **k: ["docker"])
        monkeypatch.setattr("krabby.run.subprocess.run", fake_subprocess_run)
        monkeypatch.setattr("krabby.run.sys.exit", lambda _code: None)

        cmd_run(image_ref="img:tag")
        assert captured["mode"] == "gamepad"
        assert "--stm" in captured["extra_args"]

    def test_gamepad_only_on_enrolled_host_still_passes_stm_to_client(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)

        captured: dict[str, object] = {}

        def fake_gamepad_cmd(ref, extra_args, extra_mounts=None):
            captured.update(extra_args=extra_args)

        monkeypatch.setattr("krabby.run.gamepad_cmd", fake_gamepad_cmd)
        monkeypatch.setattr("krabby.run.fleet_enrolled", lambda: True)
        monkeypatch.setattr("krabby.run.fleet_hal_cmd", lambda *a, **k: ["docker"])
        monkeypatch.setattr("krabby.run.subprocess.run", lambda *a, **k: type("R", (), {"returncode": 0})())
        monkeypatch.setattr("krabby.run.sys.exit", lambda _code: None)

        cmd_run(image_ref="img:tag", gamepad_only=True)
        assert "--stm" in captured["extra_args"]


class TestFleetHalCmd:
    def test_fleet_hal_cmd_includes_argv(self):
        cmd = fleet_hal_cmd("img:1", ["--teleop-ip", "127.0.0.1"], flat_mounts=["-v", "/a:/b"])
        assert "img:1" in cmd
        assert "--teleop-ip" in cmd
        assert "-v" in cmd


class TestLocomotionConfig:
    def test_build_hal_argv_portal(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        lc.write_config(lc.default_config())
        argv = lc.build_hal_argv([])
        assert argv[:6] == ["--control-source", "portal", "--teleop-ip", "127.0.0.1", "--robot", "hex"]
        assert "--teleop-control-echo" not in argv

    def test_build_hal_argv_teleop_control_echo_from_config(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["teleop_control_echo"] = True
        lc.write_config(cfg)
        argv = lc.build_hal_argv([])
        assert argv.count("--teleop-control-echo") == 1

    def test_build_hal_argv_teleop_control_echo_cli_without_duplicate(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["teleop_control_echo"] = True
        lc.write_config(cfg)
        argv = lc.build_hal_argv(["--teleop-control-echo"])
        assert argv.count("--teleop-control-echo") == 1

    def test_build_hal_argv_stm_from_config(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)
        argv = lc.build_hal_argv([])
        assert argv.count("--stm") == 1

    def test_build_hal_argv_stm_cli_without_duplicate(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)
        argv = lc.build_hal_argv(["--stm"])
        assert argv.count("--stm") == 1

    def test_build_hal_argv_stm_default_off(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        lc.write_config(lc.default_config())
        argv = lc.build_hal_argv([])
        assert "--stm" not in argv
        assert lc.default_config()["stm"] is False

    def test_build_hal_argv_data_collector_from_config(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["data_collector"] = True
        lc.write_config(cfg)
        argv = lc.build_hal_argv([])
        assert "--data-collector-output-dir" in argv
        i = argv.index("--data-collector-output-dir")
        assert argv[i + 1] == lc.DEFAULT_BAGS_CONTAINER_DIR

    def test_fleet_volume_mounts_bags_when_collector_enabled(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        bags = tmp_path / "bags"
        cfg = lc.default_config()
        cfg["data_collector"] = True
        cfg["bags_host_dir"] = str(bags)
        cfg["zed_resources_host"] = str(tmp_path / "zed-res")
        cfg["zed_settings_host"] = str(tmp_path / "zed-set")
        (tmp_path / "zed-res").mkdir()
        (tmp_path / "zed-set").mkdir()
        mounts = lc.fleet_volume_mounts(cfg)
        assert f"{bags}:{lc.DEFAULT_BAGS_CONTAINER_DIR}" in " ".join(mounts)
        assert bags.is_dir()

    def test_build_gamepad_client_argv_stm_from_config(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)
        argv = lc.build_gamepad_client_argv(["--device-id", "0"])
        assert argv == ["--device-id", "0", "--stm"]

    def test_build_gamepad_client_argv_stm_cli_without_duplicate(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        cfg = lc.default_config()
        cfg["stm"] = True
        lc.write_config(cfg)
        argv = lc.build_gamepad_client_argv(["--stm", "--device-id", "0"])
        assert argv.count("--stm") == 1

    def test_fleet_enrolled_via_locomotion_json(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", tmp_path / "locomotion.json")
        monkeypatch.setattr(lc, "IOT_DIR", tmp_path / "iot")
        (tmp_path / "locomotion.json").write_text("{}")
        assert lc.fleet_enrolled() is True

    def test_fleet_enrolled_iot_unreadable_as_kit_user(self, tmp_path, monkeypatch):
        import krabby._locomotion_config as lc

        missing = tmp_path / "locomotion.json"
        assert not missing.is_file()
        iot = tmp_path / "iot"
        iot.mkdir()
        (iot / "config.json").write_text("{}")

        class _IotDir:
            def is_dir(self):
                return True

            def __truediv__(self, name):
                if name == "config.json":

                    class _Config:
                        def is_file(self):
                            raise PermissionError(13, "Permission denied")

                    return _Config()
                raise AssertionError(name)

        monkeypatch.setattr(lc, "LOCOMOTION_CONFIG_PATH", missing)
        monkeypatch.setattr(lc, "IOT_DIR", _IotDir())
        assert lc.fleet_enrolled() is True


class TestRunArgvEndToEnd:
    """Drive the real argparse path via main() — guards the `--`/REMAINDER handling
    that the direct-cmd_run tests can't see (they get pre-stripped lists)."""

    def _capture(self, monkeypatch, argv):
        captured = {}

        def fake_gamepad_cmd(ref, extra_args, extra_mounts=None):
            captured.update(mode="gamepad", extra_args=extra_args)
            return ["docker"]

        def fake_run_cmd(ref, extra_args, entrypoint=None, extra_mounts=None):
            captured.update(mode="inference", extra_args=extra_args, entrypoint=entrypoint)
            return ["docker"]

        def fake_fleet_hal_cmd(ref, hal_argv, flat_mounts=None, extra_mounts=None):
            captured.update(mode="fleet", hal_argv=hal_argv)
            return ["docker"]

        monkeypatch.setattr("krabby.run.gamepad_cmd", fake_gamepad_cmd)
        monkeypatch.setattr("krabby.run.run_cmd", fake_run_cmd)
        monkeypatch.setattr("krabby.run.fleet_hal_cmd", fake_fleet_hal_cmd)
        monkeypatch.setattr("krabby.run.fleet_enrolled", lambda: False)
        monkeypatch.setattr("krabby.run.build_hal_argv", lambda args: [])
        monkeypatch.setattr("krabby.run.fleet_volume_mounts", lambda _cfg: [])
        monkeypatch.setattr("krabby.run.load_config", lambda: {})
        monkeypatch.setattr("krabby.run.installed_image", lambda: "img:tag")
        def fake_subprocess_run(cmd, **kwargs):
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr("krabby.run.subprocess.run", fake_subprocess_run)
        monkeypatch.setattr("krabby.run.sys.exit", lambda _code: None)
        monkeypatch.setattr(sys, "argv", argv)
        krabby_main.main()
        return captured

    def test_checkpoint_via_double_dash_strips_and_infers(self, monkeypatch):
        captured = self._capture(monkeypatch, ["krabby", "run", "--", "--checkpoint", "/ckpt.pt"])
        assert captured["mode"] == "inference"
        assert captured["extra_args"] == ["--checkpoint", "/ckpt.pt"]  # no leading --

    def test_device_id_via_double_dash_is_gamepad(self, monkeypatch):
        captured = self._capture(monkeypatch, ["krabby", "run", "--gamepad-only", "--", "--device-id", "1"])
        assert captured["mode"] == "gamepad"
        assert captured["extra_args"] == ["--device-id", "1"]

    def test_bare_double_dash_is_gamepad(self, monkeypatch):
        captured = self._capture(monkeypatch, ["krabby", "run", "--"])
        assert captured["mode"] == "gamepad"
        assert captured["extra_args"] == []

    def test_no_args_is_gamepad(self, monkeypatch):
        captured = self._capture(monkeypatch, ["krabby", "run"])
        assert captured["mode"] == "gamepad"


class TestCmdFirmwareInteractive:
    def _capture(self, monkeypatch, stdin_tty, stdout_tty):
        captured = {}

        def fake_firmware_cmd(ref, args, interactive=False):
            captured["interactive"] = interactive
            return ["docker"]

        monkeypatch.setattr("krabby.firmware.firmware_cmd", fake_firmware_cmd)
        monkeypatch.setattr("krabby.firmware.installed_image", lambda: "img:tag")
        monkeypatch.setattr("krabby.firmware.subprocess.run", lambda cmd: type("R", (), {"returncode": 0})())
        monkeypatch.setattr("krabby.firmware.sys.exit", lambda _code: None)
        monkeypatch.setattr("krabby.firmware.sys.stdin", type("S", (), {"isatty": lambda self: stdin_tty})())
        monkeypatch.setattr("krabby.firmware.sys.stdout", type("S", (), {"isatty": lambda self: stdout_tty})())
        from krabby.firmware import cmd_firmware
        cmd_firmware(["show"], image_ref="img:tag")
        return captured

    def test_interactive_when_both_streams_tty(self, monkeypatch):
        assert self._capture(monkeypatch, True, True)["interactive"] is True

    def test_not_interactive_when_stdout_piped(self, monkeypatch):
        assert self._capture(monkeypatch, True, False)["interactive"] is False

    def test_not_interactive_when_stdin_piped(self, monkeypatch):
        assert self._capture(monkeypatch, False, True)["interactive"] is False


class TestFirmwareCmd:
    def test_entrypoint_is_krabby_firmware(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        cmd = firmware_cmd("myimage:tag", ["show"])
        assert "--entrypoint" in cmd
        idx = cmd.index("--entrypoint")
        assert cmd[idx + 1] == "krabby-firmware"

    def test_firmware_args_appended(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        cmd = firmware_cmd("myimage:tag", ["update", "--device", "/dev/ttyACM0"])
        assert cmd[-3:] == ["update", "--device", "/dev/ttyACM0"]

    def test_cache_volume_mounted(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        cmd = firmware_cmd("myimage:tag", [])
        cache_entries = [a for a in cmd if "krabby-firmware" in a and "cache" in a]
        assert len(cache_entries) == 1
        assert ":/root/.cache/krabby-firmware" in cache_entries[0]

    def test_device_flags_included(self, monkeypatch):
        monkeypatch.setattr(
            "krabby._docker.glob.glob",
            lambda pattern: {
                "/dev/ttyACM*": ["/dev/ttyACM0"],
                "/dev/ttyUSB*": [],
            }.get(pattern, []),
        )
        cmd = firmware_cmd("myimage:tag", ["show"])
        assert "--device" in cmd
        assert "/dev/ttyACM0" in cmd

    def test_no_tty_by_default(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        assert "-it" not in firmware_cmd("myimage:tag", ["show"])

    def test_mcu_port_env_forwarded(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        cmd = firmware_cmd("myimage:tag", ["show"])
        idx = cmd.index("KRABBY_MCU_PORT")
        assert cmd[idx - 1] == "-e"

    def test_interactive_allocates_tty(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        assert "-it" in firmware_cmd("myimage:tag", [], interactive=True)

    def test_aarch64_uses_host_network(self, monkeypatch):
        # Regression: `krabby firmware ...` also runs a container, so it hits
        # the same Tegra bridge failure and must use host networking.
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "aarch64")
        cmd = firmware_cmd("myimage:tag", ["show"])
        assert "--network" in cmd and "host" in cmd

    def test_x86_64_no_host_network(self, monkeypatch):
        monkeypatch.setattr("krabby._docker.glob.glob", lambda _: [])
        monkeypatch.setattr("krabby._docker.platform.machine", lambda: "x86_64")
        assert "--network" not in firmware_cmd("myimage:tag", ["show"])

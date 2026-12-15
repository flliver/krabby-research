"""The desk rig's virtual-only guard (firmware.sim.rig_guard): only virtual CAN, never a Jetson."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from firmware.sim import rig_guard
from firmware.sim.rig_guard import NotVirtualError, is_virtual, require_virtual


def _fake_ip(monkeypatch, *, kind: str | None = None, returncode: int = 0) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(cmd, **_kw):
        calls.append(cmd)
        linkinfo = {} if kind is None else {"linkinfo": {"info_kind": kind}}
        return SimpleNamespace(
            returncode=returncode,
            stdout=json.dumps([{"ifname": cmd[-1], **linkinfo}]),
            stderr="Device does not exist." if returncode else "",
        )

    monkeypatch.setattr(rig_guard.shutil, "which", lambda _name: "/usr/sbin/ip")
    monkeypatch.setattr(rig_guard.subprocess, "run", run)
    return calls


@pytest.fixture(autouse=True)
def _not_a_jetson(monkeypatch, tmp_path):
    monkeypatch.setattr(rig_guard, "_JETSON_MARKERS", (tmp_path / "nv_tegra_release",))
    monkeypatch.setattr(rig_guard, "_DEVICE_TREE_COMPATIBLE", tmp_path / "compatible")


def test_a_vcan_interface_is_accepted(monkeypatch) -> None:
    calls = _fake_ip(monkeypatch, kind="vcan")
    require_virtual("vcan0")
    assert calls == [["/usr/sbin/ip", "-details", "-json", "link", "show", "dev", "vcan0"]]
    assert is_virtual("vcan0")


@pytest.mark.parametrize("kind", ["can", None, "dummy"])
def test_a_real_or_unknown_interface_is_refused(monkeypatch, kind) -> None:
    _fake_ip(monkeypatch, kind=kind)
    with pytest.raises(NotVirtualError):
        require_virtual("can0")
    assert not is_virtual("can0")


def test_can0_is_refused_on_this_host() -> None:
    # Real `ip`: CI runners and the desktop have no can0, and a real can0 is kind "can".
    with pytest.raises(NotVirtualError):
        require_virtual("can0")


def test_a_missing_interface_or_missing_ip_is_refused(monkeypatch) -> None:
    _fake_ip(monkeypatch, kind="vcan", returncode=1)
    with pytest.raises(NotVirtualError, match="no such interface"):
        require_virtual("vcan9")
    monkeypatch.setattr(rig_guard.shutil, "which", lambda _name: None)
    with pytest.raises(NotVirtualError, match="`ip` not found"):
        require_virtual("vcan0")
    assert not is_virtual("vcan0")


def test_a_jetson_is_refused_even_on_vcan(monkeypatch, tmp_path) -> None:
    _fake_ip(monkeypatch, kind="vcan")
    marker = tmp_path / "nv_tegra_release"
    marker.write_text("# R36 (release), REVISION: 4.3\n")
    with pytest.raises(NotVirtualError, match="Jetson"):
        require_virtual("vcan0")
    marker.unlink()
    (tmp_path / "compatible").write_bytes(b"nvidia,p3768-0000+p3767-0000\0nvidia,tegra234\0")
    with pytest.raises(NotVirtualError, match="Jetson"):
        require_virtual("vcan0")
    assert not is_virtual("vcan0")


def test_bus_objects(monkeypatch) -> None:
    import can

    bus = can.interface.Bus(interface="virtual", channel="rig-guard-test")
    try:
        require_virtual(bus)
    finally:
        bus.shutdown()
    with pytest.raises(NotVirtualError):  # a wrapper's claim alone isn't enough
        require_virtual(SimpleNamespace(rig_virtual=True))
    with pytest.raises(NotVirtualError):
        require_virtual(SimpleNamespace(channel="can0"))

    class SocketcanBus:  # stands in for python-can's, by class name
        channel = "can0"

    _fake_ip(monkeypatch, kind="can")
    with pytest.raises(NotVirtualError):
        require_virtual(SocketcanBus())
    _fake_ip(monkeypatch, kind="vcan")
    require_virtual(SocketcanBus())


def test_is_virtual_never_raises(monkeypatch) -> None:
    def boom(*_a, **_kw):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(rig_guard, "require_virtual", boom)
    assert rig_guard.is_virtual("vcan0") is False


def test_jetson_markers_exist_as_paths() -> None:
    assert all(isinstance(p, Path) for p in rig_guard._JETSON_MARKERS)  # noqa: SLF001


def test_a_rig_wrapper_passes_only_around_a_virtual_bus() -> None:
    import can

    from firmware.sim.desk_rig import RigHostBus

    class SocketcanBus:  # stands in for python-can's, by class name
        channel = "can0"

    assert not is_virtual(RigHostBus("can0", SocketcanBus(), lambda: False))
    with pytest.raises(NotVirtualError):
        require_virtual(SimpleNamespace(rig_virtual=True))  # claims it, wraps nothing
    inner = can.Bus(interface="virtual", channel="guard-wrapper-test")
    try:
        assert is_virtual(RigHostBus("can0", inner, lambda: False))
    finally:
        inner.shutdown()

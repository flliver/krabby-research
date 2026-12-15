"""The desk rig's virtual-only guard (P2 B2, decision 8).

The desk rig, and every rig-only hook in the HAL (the stand-in camera, the rig IMU frames),
runs only on virtual CAN: a python-can ``virtual`` bus in-process, or a SocketCAN interface
the kernel reports as ``vcan``. Anything else is refused: a real interface (``can0``,
``can1``, a USB adapter), an interface that doesn't exist, a host without ``ip``, and any
Jetson (the rig is never run on an Orin).

``require_virtual`` raises :class:`NotVirtualError`; ``is_virtual`` is the same check as a
yes/no that never raises, for callers on main's default path (``KrabbyMCUCANSDK.connect``)
where a refusal must change nothing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

# Files that mark a Jetson (an Orin). The device tree is there inside containers too, where
# the L4T release file may not be.
_JETSON_MARKERS = (Path("/etc/nv_tegra_release"),)
_DEVICE_TREE_COMPATIBLE = Path("/proc/device-tree/compatible")

_IP_TIMEOUT_S = 2.0


class NotVirtualError(RuntimeError):
    """A bus or interface the desk rig refuses (not virtual, missing, or on a Jetson)."""


def on_jetson() -> bool:
    """True on an NVIDIA Jetson (L4T release file, or 'nvidia' in the device tree)."""
    if any(marker.exists() for marker in _JETSON_MARKERS):
        return True
    try:
        compatible = _DEVICE_TREE_COMPATIBLE.read_bytes()
    except OSError:
        return False
    return b"nvidia" in compatible.lower()


def _link_kind(channel: str) -> str | None:
    """``info_kind`` from ``ip -details -json link show dev <channel>`` (``None`` if no kind)."""
    ip = shutil.which("ip")
    if ip is None:
        raise NotVirtualError(f"{channel}: `ip` not found, can't confirm the interface is vcan")
    result = subprocess.run(
        [ip, "-details", "-json", "link", "show", "dev", channel],
        capture_output=True,
        text=True,
        timeout=_IP_TIMEOUT_S,
        check=False,
    )
    if result.returncode != 0:
        raise NotVirtualError(f"{channel}: no such interface ({result.stderr.strip()})")
    try:
        links = json.loads(result.stdout)
        return (links[0].get("linkinfo") or {}).get("info_kind")
    except (ValueError, IndexError, AttributeError, TypeError) as exc:
        raise NotVirtualError(f"{channel}: can't read `ip -details` output: {exc}") from exc


def _is_virtual_bus_object(bus: Any) -> bool:
    """A python-can virtual bus, or a rig wrapper (``rig_virtual``) whose ``wrapped_bus`` is one.

    The wrapper's own claim isn't enough: the bus it wraps is checked too.
    """
    try:
        from can.interfaces.virtual import VirtualBus
    except ImportError:  # pragma: no cover - python-can is a dependency of every caller
        return False
    if getattr(bus, "rig_virtual", False) is True:
        return isinstance(getattr(bus, "wrapped_bus", None), VirtualBus)
    return isinstance(bus, VirtualBus)


def require_virtual(bus_or_channel: Any) -> None:
    """Raise :class:`NotVirtualError` unless *bus_or_channel* is virtual CAN on a non-Jetson.

    Accepts a python-can virtual bus object (or a rig wrapper of one), a python-can SocketCAN
    bus object on a ``vcan`` interface, or the name of a ``vcan`` interface.
    """
    if on_jetson():
        raise NotVirtualError("this is a Jetson: the desk rig never runs on an Orin")
    if isinstance(bus_or_channel, str):
        channel = bus_or_channel
    elif _is_virtual_bus_object(bus_or_channel):
        return
    elif type(bus_or_channel).__name__ == "SocketcanBus" and isinstance(
        getattr(bus_or_channel, "channel", None), str
    ):
        channel = bus_or_channel.channel
    else:
        raise NotVirtualError(f"not a virtual CAN bus: {bus_or_channel!r}")
    kind = _link_kind(channel)
    if kind != "vcan":
        raise NotVirtualError(f"{channel}: interface kind {kind!r}, not vcan")


def is_virtual(bus_or_channel: Any) -> bool:
    """``require_virtual`` as a yes/no: any refusal or error reads False. Never raises."""
    try:
        require_virtual(bus_or_channel)
    except Exception:  # noqa: BLE001 - a guard error must only ever mean "not virtual"
        return False
    return True

"""The calibration file (P3a A5): one JSON file of what P3 measured, outside the checkout.

Its path is ``$KRABBY_CALIBRATION_FILE`` (the HAL's local env file; on the bench Orin
``/var/lib/krabby-bench-hal/calibration.json``, in the unit's ``StateDirectory``). It holds
three sections, and every record in them carries ``date``, ``commit`` and ``run_log`` (the run
log's folder, or null when the log was down):

- ``joints``, keyed ``"<leg>.<joint>"`` (``"1.2"``): each commissioned joint's record. The control
  core reads only ``saved_vref_mv`` here, the VREF commissioning saved as the boot default
  (P3a decision 2), for the commissioned-joint mask (A4). P3a's commissioning (PR 2) writes
  the rest.
- ``types``, keyed by actuator type (``"sla08"``, ``"yh8"``): the scale and the seek pair.
- ``units``, keyed by the label written on each SLA08 (``"H1"``): its pot ends, in counts and mm.

A missing file means nothing is commissioned. So does a file that doesn't parse or check, with
a warning (``Loaded.warning``). With the variable unset, nothing is commissioned either.

``CalibrationStore`` keeps the loaded file and owns its writer. The bus owner's thread only
reads ``store.current`` (one attribute read); it never writes. A change is proposed first and
written only when confirmed (``confirm``), on the store's own writer thread: it reads the file
on disk again, applies the change, checks the result, copies the previous file to a dated
``.bak``, writes a temp file beside it, syncs it, renames it over the file and syncs the folder.
"""

from __future__ import annotations

import concurrent.futures
import copy
import datetime as _dt
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

logger = logging.getLogger(__name__)

CALIBRATION_FILE_ENV = "KRABBY_CALIBRATION_FILE"
SCHEMA = 1
SECTIONS = ("joints", "types", "units")
PROVENANCE = ("date", "commit", "run_log")
VREF_MV_MIN, VREF_MV_MAX = 1, 3000  # the firmware's current_vref_mv range (config.c)
MAX_PROPOSALS = 32
# A document nests at most this many levels of objects and arrays (the top level is 1, a section
# 2, a record 3), checked the same way by every caller, whatever its own stack depth.
MAX_DEPTH = 16

_JOINT_KEY = re.compile(r"([1-6])\.([1-3])")  # fullmatch: "$" would let a trailing newline in
_LABEL_KEY = re.compile(r"[A-Za-z0-9_-]{1,32}")


def vref_dac_code(vref_mv: int) -> int:
    """The STATUS DAC code the board reports for *vref_mv* (``board_pins_stm32.c``: DAC VDD
    3.3 V, VREF attenuated by 100k/(100k+1k), rounded), in integers as the board computes it."""
    return (int(vref_mv) * 4096 * 101 + 165000) // 330000


def joint_key(leg_id: int, joint_id: int) -> str:
    return f"{leg_id}.{joint_id}"


@dataclass(frozen=True)
class JointRecord:
    leg_id: int
    joint_id: int
    saved_vref_mv: int
    record: Mapping[str, Any]


@dataclass(frozen=True)
class Calibration:
    """A checked calibration document. ``joints`` is keyed by (leg_id, joint_id)."""

    doc: Mapping[str, Any]
    joints: Mapping[tuple[int, int], JointRecord]


def empty_document() -> dict[str, Any]:
    return {"schema": SCHEMA, "joints": {}, "types": {}, "units": {}}


EMPTY = Calibration(doc=MappingProxyType(empty_document()), joints=MappingProxyType({}))


@dataclass(frozen=True)
class Loaded:
    """What a load found. ``state``: ``unset`` (no path), ``missing``, ``bad`` or ``ok``.
    Only ``ok`` commissions anything; ``bad`` carries the reason in ``warning``."""

    state: str
    path: str | None
    calibration: Calibration = EMPTY
    warning: str | None = None
    sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "path": self.path,
            "warning": self.warning,
            "sha256": self.sha256,
            "commissioned": sorted(joint_key(*k) for k in self.calibration.joints),
        }


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_provenance(where: str, record: Mapping[str, Any]) -> None:
    for key in PROVENANCE:
        if key not in record:
            raise ValueError(f"{where}: no {key!r}")
    for key in ("date", "commit"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"{where}: {key!r} must be a non-empty string")
    if record["run_log"] is not None and (not isinstance(record["run_log"], str) or not record["run_log"]):
        raise ValueError(f"{where}: 'run_log' must be a folder path or null")


def nested_over(value: Any, depth: int) -> bool:
    """Whether *value*'s objects and arrays nest more than *depth* levels (a scalar is 0 levels;
    recursing at most *depth* + 1 deep)."""
    if isinstance(value, Mapping):
        value = list(value.values())
    elif not isinstance(value, (list, tuple)):
        return False
    return depth <= 0 or any(nested_over(v, depth - 1) for v in value)


def check(doc: Any) -> Calibration:
    """Check a parsed document; the ``Calibration`` it gives, or ``ValueError`` saying why not."""
    if not isinstance(doc, dict):
        raise ValueError("the top level is not a JSON object")
    if nested_over(doc, MAX_DEPTH):
        raise ValueError(f"nested deeper than {MAX_DEPTH} levels")
    unknown = sorted(set(doc) - {"schema", *SECTIONS})
    if unknown:
        raise ValueError(f"unknown top-level key(s) {unknown}")
    if doc.get("schema") != SCHEMA or not _int(doc.get("schema")):
        raise ValueError(f"'schema' must be {SCHEMA}, got {doc.get('schema')!r}")
    for section in SECTIONS:
        if not isinstance(doc.get(section), dict):
            raise ValueError(f"{section!r} must be a JSON object")
    joints: dict[tuple[int, int], JointRecord] = {}
    for key, record in doc["joints"].items():
        match = _JOINT_KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"joints: key {key!r} is not '<leg 1-6>.<joint 1-3>'")
        where = f"joints[{key!r}]"
        if not isinstance(record, dict):
            raise ValueError(f"{where} is not a JSON object")
        _check_provenance(where, record)
        vref = record.get("saved_vref_mv")
        if not _int(vref) or not VREF_MV_MIN <= vref <= VREF_MV_MAX:
            raise ValueError(f"{where}: 'saved_vref_mv' must be an integer {VREF_MV_MIN}..{VREF_MV_MAX}, got {vref!r}")
        leg_id, joint_id = int(match.group(1)), int(match.group(2))
        joints[(leg_id, joint_id)] = JointRecord(leg_id, joint_id, vref, MappingProxyType(copy.deepcopy(record)))
    for section, pattern in (("types", _LABEL_KEY), ("units", _LABEL_KEY)):
        for key, record in doc[section].items():
            where = f"{section}[{key!r}]"
            if not pattern.fullmatch(key):
                raise ValueError(f"{where}: the key must be 1-32 letters, digits, '_' or '-'")
            if not isinstance(record, dict):
                raise ValueError(f"{where} is not a JSON object")
            _check_provenance(where, record)
    return Calibration(doc=MappingProxyType(copy.deepcopy(doc)), joints=MappingProxyType(joints))


def _parse(raw: bytes) -> Calibration:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"not JSON: {exc}") from None
    except RecursionError:
        raise ValueError("not JSON this reader takes: nested too deeply") from None
    return check(doc)


def load(path: str | os.PathLike[str] | None) -> Loaded:
    """Read and check the file at *path*. Never raises."""
    if path is None or not str(path).strip():
        return Loaded("unset", None)
    path = str(path)
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return Loaded("missing", path)
    except OSError as exc:
        return Loaded("bad", path, warning=f"can't read {path}: {exc}")
    sha = hashlib.sha256(raw).hexdigest()
    try:
        calibration = _parse(raw)
    except ValueError as exc:
        return Loaded("bad", path, warning=f"{path} doesn't parse, so nothing is commissioned: {exc}", sha256=sha)
    return Loaded("ok", path, calibration, sha256=sha)


def path_from_env(environ: Mapping[str, str] | None = None) -> str | None:
    raw = (os.environ if environ is None else environ).get(CALIBRATION_FILE_ENV, "").strip()
    return raw or None


# --- the writer ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Change:
    """Set (or, with ``record`` None, remove) one record: ``section`` is joints, types or units."""

    section: str
    key: str
    record: Mapping[str, Any] | None


@dataclass(frozen=True)
class WriteResult:
    ok: bool
    reason: str | None = None
    path: str | None = None
    backup: str | None = None
    sha256: str | None = None


@dataclass
class _Proposal:
    id: str
    what: str
    source: str
    changes: tuple[Change, ...]
    state: str = "proposed"  # proposed, confirmed, written, failed, rejected


@dataclass
class _Write:
    proposal: _Proposal
    future: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)


class CalibrationStore:
    """The loaded calibration file and its writer (see the module docstring).

    *path*: the file (None: ``unset``, nothing commissioned, and nothing can be written).
    *provenance*: called at each write for ``{"commit": ..., "run_log": ...}``, stamped on every
    record the write sets, with the write's UTC ``date``.
    *on_change*: called from the writer thread after a write, with the new ``Loaded``.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        *,
        provenance: Callable[[], Mapping[str, Any]] | None = None,
        on_change: Callable[[Loaded], None] | None = None,
        utcnow: Callable[[], _dt.datetime] | None = None,
    ) -> None:
        self.path = None if path is None or not str(path).strip() else str(path)
        self._provenance = provenance or (lambda: {"commit": "unknown", "run_log": None})
        self._on_change = on_change
        self._utcnow = utcnow or (lambda: _dt.datetime.now(_dt.timezone.utc))
        self._lock = threading.Lock()
        self._current = load(self.path)
        self._version = 0
        self._proposals: dict[str, _Proposal] = {}
        self._queue: queue.Queue[_Write | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = False

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kw: Any) -> "CalibrationStore":
        return cls(path_from_env(environ), **kw)

    @property
    def current(self) -> Loaded:
        """The loaded file; a new object after each write (never changed in place)."""
        return self._current

    @property
    def version(self) -> int:
        """Counts the writes made (and reloads), so a reader can tell the file changed."""
        return self._version

    def reload(self) -> Loaded:
        """Read the file again (for a reader that changed it by hand, or a test)."""
        loaded = load(self.path)
        with self._lock:
            self._current = loaded
            self._version += 1
        return loaded

    # -- proposals: any thread, never blocking on the file --

    def propose(self, changes: Iterable[Change], *, what: str, source: str) -> str:
        """Hold *changes* until ``confirm``; its id. Nothing is written yet."""
        changes = tuple(changes)
        if not changes:
            raise ValueError("a proposal needs at least one change")
        for change in changes:
            if change.section not in SECTIONS:
                raise ValueError(f"unknown section {change.section!r}")
            if change.record is not None and not isinstance(change.record, Mapping):
                raise ValueError("a record must be a mapping (or None to remove)")
            if change.record is not None and nested_over(change.record, MAX_DEPTH - 2):
                raise ValueError(f"{change.section}[{change.key!r}] nests deeper than the file's {MAX_DEPTH} levels")
        proposal = _Proposal(uuid.uuid4().hex[:12], str(what), str(source), changes)
        with self._lock:
            if self._closed:
                raise RuntimeError("the calibration store is closed")
            live = [p for p in self._proposals.values() if p.state == "proposed"]
            if len(live) >= MAX_PROPOSALS:
                raise RuntimeError(f"{len(live)} proposals already wait for a confirm")
            self._proposals[proposal.id] = proposal
        return proposal.id

    def proposals(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"id": p.id, "what": p.what, "source": p.source, "state": p.state,
                 "changes": [{"section": c.section, "key": c.key, "remove": c.record is None} for c in p.changes]}
                for p in self._proposals.values()
            ]

    def reject(self, proposal_id: str) -> bool:
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None or proposal.state != "proposed":
                return False
            proposal.state = "rejected"
            return True

    def confirm(self, proposal_id: str) -> concurrent.futures.Future:
        """Write the proposal on the writer thread; a Future of its ``WriteResult``."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if self._closed:
                future.set_result(WriteResult(False, "the calibration store is closed"))
                return future
            if proposal is None:
                future.set_result(WriteResult(False, f"no proposal {proposal_id!r}"))
                return future
            if proposal.state != "proposed":
                future.set_result(WriteResult(False, f"proposal {proposal_id} is {proposal.state}"))
                return future
            proposal.state = "confirmed"
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="calibration-writer", daemon=True)
                self._thread.start()
            self._queue.put(_Write(proposal, future))
        return future

    def close(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            thread = self._thread
        if thread is not None:
            self._queue.put(None)
            thread.join(timeout_s)

    # -- the writer thread --

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                result = self._write(item.proposal)
            except Exception as exc:  # noqa: BLE001 - a write error is the caller's answer, never a crash
                logger.exception("calibration write failed")
                result = WriteResult(False, f"write failed: {exc!r}", path=self.path)
            with self._lock:
                item.proposal.state = "written" if result.ok else "failed"
            item.future.set_result(result)

    def _write(self, proposal: _Proposal) -> WriteResult:
        path = self.path
        if path is None:
            return WriteResult(False, f"{CALIBRATION_FILE_ENV} is not set: nowhere to write")
        try:
            with open(path, "rb") as f:
                old_raw: bytes | None = f.read()
        except FileNotFoundError:
            old_raw = None
        if old_raw is None:
            doc = empty_document()
        else:
            try:
                doc = copy.deepcopy(dict(_parse(old_raw).doc))
            except ValueError as exc:
                return WriteResult(False, f"{path} doesn't parse ({exc}); move it aside before a write", path=path)
        stamp = dict(self._provenance())
        stamp = {"commit": stamp.get("commit") or "unknown", "run_log": stamp.get("run_log")}
        now = self._utcnow()
        stamp["date"] = now.astimezone(_dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        for change in proposal.changes:
            section = doc[change.section]
            if change.record is None:
                section.pop(change.key, None)
            else:
                section[change.key] = {**copy.deepcopy(dict(change.record)), **stamp}
        try:
            checked = check(doc)
        except ValueError as exc:
            return WriteResult(False, f"the change doesn't check: {exc}", path=path)
        new_raw = (json.dumps(plain(checked.doc), indent=2, sort_keys=True) + "\n").encode()
        folder = os.path.dirname(os.path.abspath(path))
        backup = None
        if old_raw is not None:
            backup = f"{path}.{now.astimezone(_dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}.bak"
            shutil.copy2(path, backup)
            _fsync_file(backup)
        temp = os.path.join(folder, f".{os.path.basename(path)}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with open(temp, "xb") as f:
                f.write(new_raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        except BaseException:
            try:
                os.unlink(temp)
            except OSError:
                pass
            raise
        _fsync_dir(folder)
        loaded = load(path)
        with self._lock:
            self._current = loaded
            self._version += 1
        if self._on_change is not None:
            try:
                self._on_change(loaded)
            except Exception:  # noqa: BLE001
                logger.exception("calibration on_change raised")
        sha = hashlib.sha256(new_raw).hexdigest()
        if loaded.state != "ok" or loaded.sha256 != sha:
            return WriteResult(False, f"read back after the write: {loaded.state} ({loaded.warning})", path=path, backup=backup)
        return WriteResult(True, None, path=path, backup=backup, sha256=sha)


def plain(value: Any) -> Any:
    """A document's mapping proxies as plain dicts, for json."""
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def _fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(folder: str) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)

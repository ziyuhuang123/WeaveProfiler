"""Ascend NPU device discovery, four-quadrant physical identity, and DCMI board power."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.engine.model import PowerData

SMI = "npu-smi"
MSPROF_ENV = "WEAVEPROF_MSPROF"
HW_DEVICES_ENV = "WEAVEPROF_HW_DEVICES"
DCMI_LIB = "/usr/local/Ascend/driver/lib64/driver/libdcmi.so"
POWER_DTYPE = np.dtype([
    ("mono_ns", "<i8"), ("unix_ns", "<i8"), ("query_ns", "<i8"), ("sensor_ts_us", "<i8"),
    ("power_w", "<f8"), ("power_limit_w", "<f8"), ("limit_code", "<i1"), ("sensor_code", "<i1"),
])
POWER_MAX_ROWS = 200_000
POWER_INTERVAL_S = 0.005
SMI_MIN_INTERVAL_S = 0.5
_UNKNOWN_DEVICE = -1


def _ask(command: Sequence[str], timeout: float = 30.0) -> str | None:
    """Run a read-only vendor command, returning its stdout, or None when unreadable."""
    try:
        done = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _msprof() -> str | None:
    override = os.environ.get(MSPROF_ENV)
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which("msprof")


def _ccec_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    home = os.environ.get("ASCEND_TOOLKIT_HOME")
    if home:
        candidate = Path(home) / "compiler" / "ccec_compiler" / "bin" / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _float(text: Any) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def _ints(text: str) -> list[int]:
    return [int(x) for x in re.split(r"[,\s]+", text or "") if x.strip().isdigit()]


@dataclass(frozen=True)
class DeviceIdentity:
    """One card's physical identity, shared by everything that names a device."""

    runtime_ordinal: int
    physical_device_id: int
    collector_device_id: int
    pci_bus: str = ""
    serial: str = ""

    @property
    def uuid(self) -> str:
        if self.physical_device_id < 0:
            return f"ascend-unknown-{self.runtime_ordinal}"
        return f"ascend-{self.physical_device_id}"


def _device_identity(env: Mapping[str, str], ordinal: int) -> DeviceIdentity:
    """One runtime ordinal's physical card identity under the four-quadrant rule."""
    visible = _ints(env.get("ASCEND_VISIBLE_DEVICES", ""))
    selected = _ints(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    if selected:
        logical = selected[ordinal] if 0 <= ordinal < len(selected) else _UNKNOWN_DEVICE
    else:
        logical = ordinal
    if visible:
        phys = visible[logical] if 0 <= logical < len(visible) else _UNKNOWN_DEVICE
    else:
        phys = logical if logical >= 0 else _UNKNOWN_DEVICE
    return DeviceIdentity(ordinal, phys, logical)


def _device_identities(
    env: Mapping[str, str], *, host_cards: Sequence[int] = ()
) -> list[DeviceIdentity]:
    """The cards a run can see, in runtime-ordinal order, matching `wp_runonce_acl.c`."""
    visible = _ints(env.get("ASCEND_VISIBLE_DEVICES", ""))
    selected = _ints(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    if selected or visible:
        ordinals: Sequence[int] = range(len(selected) or len(visible))
    elif host_cards:
        ordinals = sorted({int(c) for c in host_cards if int(c) >= 0}) or [0]
    else:
        ordinals = (0,)
    return [_device_identity(env, ordinal) for ordinal in ordinals]


def _runtime_devices(env: Mapping[str, str]) -> list[tuple[int, int, str]]:
    """`(runtime ordinal, physical card id, physical uuid)` for visible devices."""
    return [(d.runtime_ordinal, d.physical_device_id, d.uuid) for d in _device_identities(env)]


def _smi_devices() -> list[dict]:
    """Parse `npu-smi info` into per-card rows (id, name, bus, power)."""
    text = _ask([SMI, "info"])
    if text is None:
        return []
    rows: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        head = cells[0].split()
        if "Process id" in line and "Process name" in line:
            break
        # CANN 9.2 on 950DT separates ID and model. The continuation has
        # no chip ID and may report "NA" in the bus column.
        if (len(cells) >= 4 and len(head) == 1 and head[0].isdigit()
                and re.fullmatch(r"(?:Ascend)?[0-9]{3}[A-Za-z]\w*", cells[1])):
            current = {
                "id": int(head[0]), "name": cells[1],
                "power": _float(cells[3].split()[0]) if cells[3] else None,
            }
            rows.append(current)
        elif len(head) == 2 and head[0].isdigit() and not head[1].isdigit():
            current = {"id": int(head[0]), "name": head[1], "power": _float(cells[2].split()[0])}
            rows.append(current)
        elif not head and current is not None and re.fullmatch(
            r"(?:[0-9a-fA-F]{4}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", cells[1]
        ):
            current["bus"] = cells[1]
        elif len(head) == 1 and head[0].isdigit() and current is not None:
            current["chip"] = int(head[0])
            current["bus"] = cells[1].split()[0] if cells[1] else ""
    return rows


def _smi_processes() -> dict[int, int] | None:
    """Per-card count of listed processes, or None when unreadable."""
    text = _ask([SMI, "info"])
    if text is None:
        return None
    counts: dict[int, int] = {}
    section = False
    for line in text.splitlines():
        if "Process id" in line and "Process name" in line:
            section = True
            continue
        if not section:
            continue
        if idle := re.search(r"No running processes found in NPU\s+(\d+)", line):
            counts[int(idle.group(1))] = 0
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        head = cells[0].split()
        if len(head) >= 1 and head[0].isdigit() and cells[1].isdigit():
            card = int(head[0])
            counts[card] = counts.get(card, 0) + 1
    return counts or None


def _board_info(npu_id: int) -> dict[str, str]:
    text = _ask([SMI, "info", "-t", "board", "-i", str(npu_id)]) or ""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and value.strip():
            out[key.strip()] = value.strip()
    return out


def _common(npu_id: int) -> dict[str, str]:
    text = _ask([SMI, "info", "-t", "common", "-i", str(npu_id)]) or ""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _with_board_identity(identity: DeviceIdentity) -> DeviceIdentity:
    if identity.physical_device_id < 0:
        return identity
    board = _board_info(identity.physical_device_id)
    return replace(
        identity,
        pci_bus=board.get("PCIe Bus Info", ""),
        serial=board.get("Serial Number", ""),
    )


def _card_label(identity: DeviceIdentity) -> str:
    what = f"Ascend NPU {identity.physical_device_id}"
    if identity.pci_bus:
        tail = f", serial {identity.serial}" if identity.serial else ""
        what += f" ({identity.pci_bus}{tail})"
    return what


def _dcmi() -> Any | None:
    """The driver's read-only management library, or None when not installed."""
    try:
        lib = ctypes.CDLL(DCMI_LIB)
    except OSError:
        return None
    try:
        return lib if lib.dcmi_init() == 0 else None
    except (AttributeError, OSError):
        return None


class _PowerSampler:
    """Board power around run 6 via DCMI (instant) or `npu-smi` fallback (whole-run)."""

    def __init__(
        self,
        devices: Sequence[tuple[int, int, str]],
        interval_s: float,
        min_refresh_ns: int | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self._devices = list(devices)
        self._labels = dict(labels or {})
        self._min_refresh_ns = min_refresh_ns if (min_refresh_ns or 0) > 0 else None
        self._dcmi = _dcmi() if self._devices else None
        self.interval_s = (
            interval_s if self._dcmi is not None else max(interval_s, SMI_MIN_INTERVAL_S)
        )
        self._source = (
            "DCMI instant board power"
            if self._dcmi is not None
            else "npu-smi real-time board power (polled)"
        )
        self.why: str | None = None if self._devices else "not available: no device in scope"
        self._rows: dict[str, list] = {uuid: [] for _o, _p, uuid in self._devices}
        self._truncated: set[str] = set()
        self._stop, self._ready = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None
        self._began: int | None = None
        self._ended: int | None = None
        self._error: Exception | None = None

    def start(self) -> None:
        if self.why is not None or self._thread is not None or self._stop.is_set():
            return
        self._began = time.monotonic_ns()
        if not self._devices:
            self._ready.set()
            return
        self._thread = threading.Thread(target=self._poll, name="weaveprof-power", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            self._stop.set()
            self.why = "not available: power sensor initialization timed out"
        elif self._error is not None:
            self._stop.set()
            self.why = f"not available: {type(self._error).__name__}: {self._error}"

    def _power_w(self, phys: int) -> float:
        if phys < 0:
            return float("nan")
        if self._dcmi is not None:
            value = ctypes.c_int()
            if self._dcmi.dcmi_get_device_power_info(phys, 0, ctypes.byref(value)) == 0:
                return value.value / 10.0
            return float("nan")
        return _float(_common(phys).get("NPU Real-time Power(W)", ""))

    def _poll(self) -> None:
        try:
            while not self._stop.is_set():
                began = time.monotonic_ns()
                for _o, phys, uuid in self._devices:
                    if self._stop.is_set():
                        break
                    rows = self._rows[uuid]
                    if len(rows) >= POWER_MAX_ROWS:
                        self._truncated.add(uuid)
                        continue
                    m0, u0 = time.monotonic_ns(), time.time_ns()
                    power = self._power_w(phys)
                    m1, u1 = time.monotonic_ns(), time.time_ns()
                    if self._stop.is_set():
                        break
                    rows.append((
                        (m0 + m1) // 2, (u0 + u1) // 2, max(0, m1 - m0),
                        0, power, float("nan"), 0, 1,
                    ))
                self._ready.set()
                self._stop.wait(max(0.0, self.interval_s - (time.monotonic_ns() - began) / 1e9))
        except Exception as error:  # noqa: BLE001 - optional sensor never fails a run
            self._error = error
        finally:
            self._ready.set()

    def stop(self) -> PowerData | None:
        if self._ended is None:
            self._ended = time.monotonic_ns()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(15.0, self.interval_s * 10))
            if self._thread.is_alive():
                self.why = "not available: power sampler thread did not stop in time"
                return None
            self._thread = None
        err = self._error
        err_msg = f"{type(err).__name__}: {err}" if err is not None else None
        if err_msg and self.why is None:
            self.why = f"not available: {err_msg}"
        samples, names, sources, kinds, refresh = {}, {}, {}, {}, {}
        for _o, phys, uuid in self._devices:
            rows = self._rows.get(uuid, [])
            if not rows:
                continue
            arr = np.array(rows, dtype=POWER_DTYPE)
            ok = np.isfinite(arr["power_w"]) & (arr["power_w"] > 0)
            if not ok.any():
                continue
            samples[uuid], names[uuid] = arr, self._labels.get(uuid, f"Ascend NPU {phys}")
            codes = {int(c) for c in arr["sensor_code"][ok].tolist() if int(c) in (1, 2)}
            if codes == {1}:
                kinds[uuid] = "instant"
                sfx = (
                    f", >={self._min_refresh_ns / 1e6:.0f} ms refresh)"
                    if self._min_refresh_ns is not None
                    else ", refresh period unverified)"
                )
                sources[uuid] = f"{self._source} (instant reading{sfx}"
                if self._min_refresh_ns is not None:
                    refresh[uuid] = int(self._min_refresh_ns)
            elif codes == {2}:
                kinds[uuid] = "average"
                sources[uuid] = f"{self._source} (averaged reading)"
            else:
                kinds[uuid] = "mixed"
                sources[uuid] = f"{self._source} (mixed instant/average readings)"
        if not samples:
            self.why = self.why or f"not available: {self._source} returned no readable samples"
            return None
        cap = (
            (self._began, self._ended)
            if self._began is not None and self._ended is not None
            else None
        )
        note = "board sensor readings without interpolation; curves need a verified refresh period"
        if self._truncated:
            note += (
                f"; row capacity {POWER_MAX_ROWS} reached for "
                f"{', '.join(sorted(self._truncated))}: sampling stopped early"
            )
        return PowerData(
            self._source, self.interval_s, samples, names, sources, kinds, refresh,
            capture_window_mono_ns=cap, complete=(err is None and not self._truncated),
            truncated_uuids=frozenset(self._truncated), error=err_msg, note=note,
        )

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(15.0, self.interval_s * 10))
            self._thread = None

"""Ascend NPU vendor backend: 910B and 950DT detection, msprof + BIU Perf, DCMI power."""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.backends.ascend import _devices, _disasm, _metrics
from weaveprof.backends.base import (
    Gpu,
    Platform,
    RuntimeEvidence,
    RuntimeExpectation,
    TimerCalibration,
    Tool,
    UnitGroup,
    UnitLimits,
)
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.engine.model import CaptureData, CapturePlan, HardwareData, Instance

KERNEL = np.dtype(
    [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
)


class Ascend:
    """Ascend NPU `Vendor` implementation (910B1 PMU/QoS and 910B3 BIU Perf)."""

    name = "ascend"
    environment = ("ASCEND_",)
    devices_variable = "ASCEND_RT_VISIBLE_DEVICES"
    collector_variables = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")
    runonce_backend = "acl"

    def gpus(self) -> list[Gpu]:
        rows = _devices._smi_devices()
        if not rows:
            return []
        counts = _devices._smi_processes()
        found: list[Gpu] = []
        for row in rows:
            board = _devices._board_info(row["id"])
            serial = board.get("Serial Number", "")
            pci = row.get("bus") or board.get("PCIe Bus Info", "")
            seen = counts.get(row["id"]) if counts is not None else None
            found.append(
                Gpu(
                    index=row["id"], name=row["name"], pci=pci,
                    uuid=serial or f"ascend-{row['id']}",
                    processes_seen=seen,
                    processes_why=(
                        None if seen is not None
                        else f"{_devices.SMI} info listed no process section for NPU {row['id']}"
                    ),
                )
            )
        return found

    def tools(self) -> list[Tool]:
        specs = (
            ("compiler", "ccec"),
            ("disassembler", "llvm-objdump"),
            ("c_compiler", os.environ.get("CC") or "cc"),
            ("collector", "msprof"),
        )
        out = []
        for role, name in specs:
            path = (
                _devices._msprof() if role == "collector"
                else (_devices._ccec_tool(name) if role in ("compiler", "disassembler")
                      else shutil.which(name))
            )
            out.append(Tool(role=role, name=name, path=path,
                            version=self.program_version(path) if path else None))
        return out

    def program_version(self, program: str) -> str | None:
        text = _devices._ask([program, "--version"], timeout=15.0)
        if text is None:
            return None
        return next((ln.strip()[:200] for ln in text.splitlines() if ln.strip()), "") or None

    def platform_name(
        self, gpus: Sequence[Gpu], descriptions: Sequence[Platform]
    ) -> tuple[str | None, str]:
        if not gpus:
            found = shutil.which(_devices.SMI)
            return None, (
                f"{found} lists no device" if found
                else f"{_devices.SMI} is not on PATH: this machine has no device of this vendor"
            )
        names = {g.name for g in gpus}
        if any("950" in name for name in names):
            # Other 950 variants and partitions have different core counts.
            if not names <= {"950DT", "Ascend950DT", "Ascend950DT_9582"}:
                return None, "unsupported or mixed Ascend 950 models"
            for gpu in gpus:
                sku = _devices._board_info(gpu.index).get("NPU Name")
                cores = _devices._common(gpu.index).get("Aicore Count")
                if sku != "9582" or cores != "32":
                    return None, "expected Ascend950DT 9582 with 32 Cube cores"
            if any(d.name == "Ascend950DT" for d in descriptions):
                return "Ascend950DT", "9582 with 32 Cube and 64 Vector cores"
            return None, "missing Ascend950DT description"
        for desc in descriptions:
            if any(re.search(rf"\b{re.escape(desc.name)}\b", n) for n in names):
                return desc.name, f"the only description whose name is in {sorted(names)}"
        return None, f"no description's name is in {sorted(names)}"

    def fallback_platform(self, gpus: Sequence[Gpu]) -> tuple[Platform | None, str]:
        if not gpus:
            return None, "no Ascend NPU found"
        if any("950" in gpu.name for gpu in gpus):
            return None, "refusing dav-c220 fallback for Ascend 950"
        return Platform(
            name="Ascend dav-c220", vendor="ascend", archs=("dav-c220",), warp_size=1,
            compute_units=72, unit_name="AI Core", lane_group_name="Subcore", block_name="Block",
            unit_groups=(UnitGroup(name="AIC", count=24, start=0),
                         UnitGroup(name="AIV", count=48, start=24)),
            lane_names=("AIC", "AIV 0", "AIV 1"),
            kernel_engine_suffixes=("_mix_aic", "_mix_aiv"),
            hardware_resolution="time_series",
            main_instructions=(), sync_instructions=(), stack_instructions=(),
            metric_set="PipeUtilization", metric_frequency_hz=100,
            metric_frequency_secondary_hz=50, curves=(),
            unit=UnitLimits(threads=3, ctas=1, registers=65536, register_unit=256,
                            shared=262144, shared_unit=128, shared_reserved=0),
        ), "generic dav-c220 architecture"

    def override_compute_units(
        self, platform: Platform, gpus: Sequence[Gpu]
    ) -> tuple[Platform, int | None]:
        if not gpus:
            return platform, None
        if platform.unit_groups:
            return platform, sum(g.count for g in platform.unit_groups)
        count = _devices._common(gpus[0].index).get("Aicore Count")
        if count and count.isdigit():
            n = int(count)
            return platform.model_copy(update={"compute_units": n}), n
        return platform, None

    def available(self, mode: HardwareMode, platform: Platform) -> tuple[bool, str]:
        if platform.metric_set == "software_only":
            return False, "950DT collection is software-only"
        found = _devices._msprof()
        if not found:
            return False, "msprof is not on PATH (source the toolkit's set_env.sh)"
        if mode == HardwareMode.SUDO:
            return False, "the collector does not use sudo; use --hardware direct"
        return True, f"msprof at {found}"

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        host_cards = (
            [d["id"] for d in _devices._smi_devices()]
            if not _devices._ints(env.get("ASCEND_VISIBLE_DEVICES", ""))
            and not _devices._ints(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
            else ()
        )
        return [
            (d.runtime_ordinal, d.uuid)
            for d in _devices._device_identities(env, host_cards=host_cards)
        ]

    def power_scope(
        self, env: Mapping[str, str] | None = None, *, wide: bool = False
    ) -> dict[str, str]:
        scope = dict(env or {})
        if wide:
            scope.pop(self.devices_variable, None)
            scope[_devices.HW_DEVICES_ENV] = "all"
        return scope

    def collector_environment(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str],
        raw_dir: Path, platform: Platform, devices: Sequence[tuple[int, str]] = (),
        output_dir: Path | None = None, freq_override_hz: int | None = None,
    ) -> Mapping[str, str]:
        return {}

    def collector_command(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str],
        raw_dir: Path, platform: Platform, devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None, output_dir: Path | None = None,
    ) -> list[str]:
        dest = output_dir if output_dir is not None else raw_dir
        if not trace_only and platform.metric_set == "BiuInstr" and freq_override_hz is not None:
            raise ValueError("BiuInstr rejects frequency overrides (fixed hardware counter)")
        hz = _metrics._sample_hz(platform, freq_override_hz)
        found = _devices._msprof() or "msprof"
        shim = (
            "import sys,os,shlex;"
            "d=sys.argv[1];hz=sys.argv[2];ms=sys.argv[3];mp=sys.argv[4];prog=sys.argv[5:];"
            "os.makedirs(d,exist_ok=True);"
            "s=os.path.join(d,'wp_app.sh');"
            "open(s,'w').write('#!/bin/bash\\nexec '+shlex.join(prog)+'\\n');"
            "os.chmod(s,0o755);"
            "a=['--output='+d,'--application=bash '+s];"
            "a+=['--aic-mode=task-based'] if ms=='-' else ("
            "['--instr-profiling=on','--instr-profiling-freq='+hz,"
            "'--sys-hardware-mem=on','--sys-hardware-mem-freq=100','--type=db'] if ms=='BiuPerf'"
            " else (['--instr-profiling=on','--sys-hardware-mem=on',"
            "'--sys-hardware-mem-freq='+hz,'--type=db'] if ms=='BiuInstr'"
            " else ['--aic-mode=sample-based','--aic-freq='+hz,'--aic-metrics='+ms,"
            "'--sys-hardware-mem=on','--sys-hardware-mem-freq=100']));"
            "os.execvpe(mp,[mp]+a,os.environ)"
        )
        if not trace_only and platform.metric_set == "BiuPerf":
            freq_arg = str(_metrics._biu_cycles(hz))
        elif not trace_only and platform.metric_set == "BiuInstr":
            freq_arg = str(platform.metric_frequency_secondary_hz or 10000)
        else:
            freq_arg = str(hz)
        return [
            sys.executable, "-c", shim, str(dest), freq_arg,
            "-" if trace_only else platform.metric_set, found,
        ]

    def capture_plan(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str],
        raw_dir: Path, platform: Platform, devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None, output_dir: Path | None = None,
    ) -> CapturePlan:
        cmd = self.collector_command(
            mode, trace_only, env, raw_dir, platform, devices,
            freq_override_hz=freq_override_hz, output_dir=output_dir,
        )
        return CapturePlan(
            command=tuple(cmd), environment={}, devices=tuple(devices), mode=mode,
            freq_hz=freq_override_hz, output_id=str(output_dir if output_dir else raw_dir),
        )

    def check_metric_set(self, platform: Platform) -> dict[str, Any]:
        if platform.metric_set == "software_only":
            return {"name": platform.metric_set, "supported": False,
                    "why": "950DT hardware metrics are unvalidated"}
        if not _devices._msprof():
            return {"name": platform.metric_set, "supported": False, "why": "msprof not on PATH"}
        if platform.metric_set == "BiuPerf":
            hz = _metrics._sample_hz(platform, None)
            cyc = _metrics._biu_cycles(hz)
            return {
                "name": platform.metric_set, "supported": True,
                "why": f"msprof --instr-profiling=on --instr-profiling-freq={cyc} "
                       f"({hz / 1e6:.2g} MHz BIU Perf)",
            }
        if platform.metric_set == "BiuInstr":
            mem_hz = platform.metric_frequency_secondary_hz or 10000
            return {
                "name": platform.metric_set, "supported": True,
                "why": f"msprof --instr-profiling=on --sys-hardware-mem=on "
                       f"--sys-hardware-mem-freq={mem_hz} (BiuInstr 100 kHz bins + QoS/HBM)",
            }
        return {
            "name": platform.metric_set, "supported": True,
            "why": f"msprof --aic-metrics={platform.metric_set} --aic-mode=sample-based",
        }

    def effective_frequency_hz(
        self, platform: Platform, devices: Sequence[tuple[int, str]],
        env: Mapping[str, str], freq_override_hz: int | None = None,
    ) -> int:
        if platform.metric_set == "software_only":
            return 0
        return _metrics._sample_hz(platform, freq_override_hz)

    def read(
        self, raw_dir: Path, platform: Platform, visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (), frequency_hz: int | None = None,
        output_dir: Path | None = None, targets: Sequence[tuple[str, int]] = (),
    ) -> CaptureData:
        source = output_dir if output_dir is not None else raw_dir
        prof = sorted(source.glob("PROF_*"))
        if not prof:
            raise ValueError(f"no msprof collection in {source}")
        root = prof[-1]
        pid, session_unix_ns = _metrics._host_pid(root), _metrics._session_start_ns(root)
        marks = sorted(raw_dir.parent.glob(f"mark.start.{pid}"))
        mark_ns = marks[0].stat().st_mtime_ns if marks else 0
        hz = _metrics._sample_hz(platform, frequency_hz)
        identity = {int(o): u for o, u in devices} or {
            o: u for o, _p, u in _devices._runtime_devices(os.environ)
        }
        found, samples, uuids, labels, rates, used_biu = [], {}, {}, [], [], False
        failed_metrics: dict[int, str] = {}
        window_quality: dict[int, list[tuple[int, int, int, str | None]]] = {}
        device_dirs = sorted(root.glob("device_*"))
        origin = (
            _metrics._recorded_origin(raw_dir.parent, pid)
            if platform.single_call_capture and len(device_dirs) == 1 and marks else None
        )
        for dev_dir in device_dirs:
            ordinal = _metrics._ordinal_of(int(dev_dir.name.rsplit("_", 1)[-1]), visible_devices)
            if ordinal == _devices._UNKNOWN_DEVICE:
                continue
            offset = _metrics._unix_offset_ns(dev_dir)
            tasks = _metrics._kernel_tasks(dev_dir)
            found.extend((ordinal, name, s + offset, e + offset) for name, s, e in tasks)
            marked = [(n, s, e) for n, s, e in tasks if s + offset >= mark_ns] or tasks
            checks: list[tuple[int, int, str | None]] = []
            rows, label, rate, is_biu = _metrics.read_metric_rows(
                dev_dir, platform, hz, offset, marked, session_unix_ns,
                recorded_origin=origin, window_quality=checks,
            )
            if checks:
                # Same clock and device as KERNEL. Keep duplicates so the
                # launch resolver can reject a non-unique match.
                window_quality[ordinal] = [
                    (pid, s + offset - session_unix_ns, e + offset - session_unix_ns, error)
                    for s, e, error in checks
                ]
            # Bandwidth samples have their own clock. They cannot establish successful
            # collection of the requested compute counters, even when nonzero.
            if platform.metric_set in ("BiuPerf", "BiuInstr") and not is_biu and tasks:
                failed_metrics[ordinal] = f"missing BIU samples on device {ordinal}: {label}"
            if len(rows) or ordinal in failed_metrics:
                samples[ordinal] = rows
                uuids[ordinal] = identity.get(
                    ordinal, _devices._device_identity(os.environ, ordinal).uuid
                )
                labels.append(label)
                rates.append(rate)
                used_biu = used_biu or is_biu
        names = sorted({name for _o, name, _s, _e in found})
        index = {n: i for i, n in enumerate(names)}
        kernels = [
            (pid, ordinal, start - session_unix_ns, end - session_unix_ns, index[name])
            for ordinal, name, start, end in found if start >= mark_ns
        ]
        kern = np.array(kernels, dtype=KERNEL) if kernels else np.zeros(0, dtype=KERNEL)
        hardware = None
        if samples and platform.curves:
            missing = tuple(
                c.name for c in platform.curves
                if not any(
                    np.isfinite(arr[c.name]).any()
                    for arr in samples.values() if c.name in (arr.dtype.names or ())
                )
            )
            pmu_hz = next((r for r in rates if r and r > 0), None)
            if pmu_hz is None:
                # Never advertise requested BIU/PMU frequency when only QoS/HBM samples exist.
                obs: list[int] = []
                for arr in samples.values():
                    if len(arr) >= 2:
                        diffs = np.diff(np.sort(arr["time"].astype(np.int64)))
                        pos = diffs[diffs > 0]
                        if len(pos):
                            obs.append(int(round(1e9 / float(np.median(pos)))))
                eff_hz = max(obs) if obs else 0
                src_kind = "QoS/HBM"
            else:
                eff_hz = int(pmu_hz)
                if used_biu:
                    src_kind = "BIU Instr" if platform.metric_set == "BiuInstr" else "BIU Perf"
                else:
                    src_kind = "AIC/AIV PMU"
            rate_str = (
                f"{eff_hz / 1e6:.2g} MHz" if eff_hz >= 1_000_000
                else (
                    f"{eff_hz / 1e3:.0f} kHz" if eff_hz >= 1_000
                    else (f"{eff_hz} Hz" if eff_hz > 0 else "unknown rate")
                )
            )
            metadata: dict[str, Any] = {}
            if failed_metrics or window_quality:
                metadata["attempted_hz"] = hz
            if failed_metrics:
                metadata["failed_metrics"] = failed_metrics
            if window_quality:
                metadata["window_quality"] = window_quality
            hardware = HardwareData(
                f"msprof {platform.metric_set} ({src_kind} {rate_str}) + "
                + "; ".join(dict.fromkeys(labels)),
                eff_hz, samples, uuids, missing, resolution="time_series",
                metadata=metadata,
            )
        mono = time.monotonic_ns() - (time.time_ns() - session_unix_ns)
        return CaptureData(
            f"msprof {platform.metric_set}", visible_devices, kern, tuple(names), tuple(names),
            hardware, mono, session_unix_ns,
        )

    def runtime_evidence(self, expect: RuntimeExpectation) -> RuntimeEvidence | None:
        return None

    def read_binaries(
        self, files: Sequence[Path], *, evidence: RuntimeEvidence | None = None
    ) -> tuple[Instance, ...]:
        return _disasm.read_binaries(files)

    def power_sampler(
        self, env: Mapping[str, str] | None = None, platform: Platform | None = None
    ) -> _devices._PowerSampler:
        scope = dict(env or os.environ)
        identities = _devices._device_identities(scope)
        if scope.get(_devices.HW_DEVICES_ENV, "first") == "all":
            visible = _devices._ints(scope.get("ASCEND_VISIBLE_DEVICES", ""))
            selected = _devices._ints(scope.get("ASCEND_RT_VISIBLE_DEVICES", ""))
            cards = visible or [d["id"] for d in _devices._smi_devices()]
            known = {d.physical_device_id: d for d in identities if d.physical_device_id >= 0}
            unscoped = not visible and not selected
            identities = [
                known.get(card) or (
                    _devices.DeviceIdentity(card, card, card) if unscoped
                    else _devices.DeviceIdentity(-1, card, -1)
                )
                for card in cards
            ]
        elif len(identities) > 1 and scope.get(_devices.HW_DEVICES_ENV, "first") == "first":
            identities = identities[:1]
        identities = [_devices._with_board_identity(d) for d in identities]
        devs = [(d.runtime_ordinal, d.physical_device_id, d.uuid) for d in identities]
        refresh = platform.power_min_refresh_ns if platform is not None else None
        return _devices._PowerSampler(
            devs, interval_s=_devices.POWER_INTERVAL_S, min_refresh_ns=refresh,
            labels={d.uuid: _devices._card_label(d) for d in identities},
        )

    def calibrate_timer_domains(
        self, platform: Platform, env: Mapping[str, str] | None = None,
        *, work_dir: Path | None = None,
    ) -> TimerCalibration | None:
        return None

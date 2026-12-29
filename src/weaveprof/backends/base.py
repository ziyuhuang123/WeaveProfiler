"""Device descriptions and the vendor protocol (Spec 9).

Responsible for: the shape of a device description (pure data, one JSON file
per known device or a generic architecture fallback), the interface a vendor
implements (how to collect, how to get kernel windows and counters, what this
machine has), and the shape of what it says this machine has.
Not responsible for: any particular device or vendor.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import field_validator, model_validator

from weaveprof.engine.formats._base import Strict
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.engine.model import CaptureData, CapturePlan, Instance, PowerData


class UnitLimits(Strict):
    """Per-compute-unit hardware limits used for occupancy calculations."""

    threads: int
    ctas: int
    registers: int
    register_unit: int  # register allocation granularity per warp
    shared: int  # maximum configurable shared memory bytes per compute unit
    shared_unit: int  # shared memory allocation granularity per CTA in bytes
    shared_reserved: int  # system-reserved shared memory bytes per CTA


class UnitGroup(Strict):
    """One homogeneous family of compute units inside a heterogeneous device.

    `start` is the first physical unit number of the family and `count` how many
    consecutive units it owns, so the families tile `[0, compute_units)` in order.
    """

    name: str
    count: int
    start: int


# Stable summary names, in preference order. HardwareCurve.scale is already
# applied when the collector publishes percentages, including legacy ratio names.
MATRIX_ACTIVITY_PCT = ("tensor_active_pct", "aic_cube_pct", "aic_mac_ratio")
VECTOR_ACTIVITY_PCT = ("aiv_vec_pct", "aiv_vec_ratio")


class HardwareCurve(Strict):
    """One curve of the hardware panel and summary: collector metric names summed
    and multiplied by `scale` to express percent of peak throughput."""

    name: str  # tensor_active_pct, sm_active_pct, memory_bw_pct, link_tx_pct, link_rx_pct
    metrics: tuple[str, ...]  # collector metric names to sum
    scale: float = 1.0
    label: str | None = None  # full human-readable legend label (Panel A)
    short: str | None = None  # compact summary-card label
    # "pct": percent of peak (Panel A); "mhz": a clock in MHz (drawn in its own strip)
    unit: Literal["pct", "mhz"] = "pct"
    # Highest boost clock the device can reach, from its own clock table; None when unknown.
    # The clock strip draws it as the reference line and scales effective throughput by it.
    boost_max_mhz: int | None = None
    # True for static device reference curves that cannot prove dynamic sample coverage alone.
    reference: bool = False
    # A capacity gauge can stay high on an idle device.
    activity: bool = True


class TimerDomain(Strict):
    """Compute units whose wall-anchor readings share one static zero.

    A device built from several dies may give each die its own wall timer: all tick at
    the same rate, but their zeros differ by a constant that is not time the kernel
    spent. Declaring the groups lets the decoder place every unit on one calibrated
    time axis: each domain's constant offset must be measured on the machine (the
    platform backend's `calibrate_timer_domains`) and passed to the decoder explicitly.
    The decoder never infers an offset from the records themselves -- activity spanning
    domains without calibrated offsets is refused, because zeroing each domain at its
    own earliest entry would fabricate concurrency out of real serial scheduling.
    Empty means one timer for the whole device.
    """

    units: tuple[int, ...]


@dataclass(frozen=True)
class TimerCalibration:
    """Measured cross-domain wall-timer offsets, in ticks of the device's wall timer.

    `offsets_ticks[d] = T_d(t_sync) - T_0(t_sync)` at a common synchronization instant:
    domain 0 is the reference, so its offset is 0. `uncertainty_ns` bounds each offset's
    error (for a handshake probe, half the width of the rounds' feasible interval).
    `source` says how the measurement was made, for the artifact metadata.
    `representative_units` names the compute unit that spoke for each domain, in domain
    order.

    One measurement belongs to ONE card: the zeros of a device's dies are a property of
    that device, and the next card has its own. `by_uuid` holds the per-card measurements
    of a multi-device call, keyed by the GPU UUID the vendor's listing reports. The fields
    above are then the single-card view: they carry that card's measurement when exactly
    one card was measured, and empty offsets when several were, so no reader can take one
    card's offsets for another's. A backend that measures a single card leaves `by_uuid`
    empty and fills the fields directly.
    """

    offsets_ticks: dict[int, int]
    uncertainty_ns: int
    source: str
    representative_units: tuple[int, ...] = ()
    by_uuid: dict[str, "TimerCalibration"] = field(default_factory=dict)


class Platform(Strict):
    """Description of one GPU device or architecture class."""

    # Whole-word model identifier matched against the vendor's GPU listing.
    name: str
    vendor: str  # selects the Vendor implementation
    archs: tuple[str, ...]  # compiled code architectures this device runs, best first
    warp_size: int
    compute_units: int  # number of compute units (SMs) on the device
    # Compute and async-copy mnemonics whose static counts must not change when instrumented.
    main_instructions: tuple[str, ...]
    # Synchronization mnemonics reported in summary (not checked for invariance).
    sync_instructions: tuple[str, ...]
    # Stack load/store mnemonics inspected to flag instrumentation-induced register spills.
    stack_instructions: tuple[str, ...]
    unit: UnitLimits
    # Tick rate of the device's wall-anchor timer (Hz). The default makes one tick one
    # nanosecond; a device whose timer ticks slower says so here, and the decoder scales
    # its anchors to nanoseconds with it.
    timer_hz: int = 1_000_000_000
    # Counting headers may need independent cache lines for device writeback.
    # Stride in 16-byte records, expressed as a power of two.
    counting_segment_log2: Literal[0, 2, 3] = 0
    # Groups of compute units with independent static wall-timer zeros (see TimerDomain).
    timer_domains: tuple[TimerDomain, ...] = ()
    # Collector metric set, sampling rate, and curve definitions.
    metric_set: str
    metric_frequency_hz: int
    metric_frequency_secondary_hz: int = 20000
    # Limit the hardware recording pass to one call for collectors with a finite buffer.
    single_call_capture: bool = False
    metric_config: str | None = None
    # Empirically verified minimum board-power sensor refresh period (ns); None when unverified.
    power_min_refresh_ns: int | None = None
    curves: tuple[HardwareCurve, ...]
    # Vendor-neutral labels for the compute unit, its lock-step lane group, and block.
    unit_name: str = "SM"
    lane_group_name: str = "warp"
    block_name: str = "CTA"
    # Heterogeneous unit families in physical unit order; empty on a homogeneous device.
    unit_groups: tuple[UnitGroup, ...] = ()
    # Display name of each lane inside one block, in lane order; empty keeps lane numbers.
    lane_names: tuple[str, ...] = ()
    # Suffixes a compiler appends per engine when emitting separate binaries for one kernel.
    kernel_engine_suffixes: tuple[str, ...] = ()
    # False only when the platform's public toolchain emits no machine disassembly.
    disassembly_available: bool = True
    # "time_series": collector samples hardware counters over time;
    # "per_dispatch": collector reports one aggregate per kernel dispatch.
    hardware_resolution: Literal["time_series", "per_dispatch"] = "time_series"

    @field_validator("timer_hz")
    @classmethod
    def _positive_timer_hz(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"timer_hz must be a positive tick rate, got {value}")
        return value

    @model_validator(mode="after")
    def _disjoint_timer_domains(self) -> "Platform":
        seen: dict[int, int] = {}
        for index, domain in enumerate(self.timer_domains):
            if not domain.units:
                raise ValueError(f"timer_domains[{index}] declares no units")
            for unit in domain.units:
                if unit in seen:
                    raise ValueError(
                        f"timer_domains[{seen[unit]}] and timer_domains[{index}] "
                        f"both declare unit {unit}"
                    )
                seen[unit] = index
        return self


# External tools the engine needs on a machine with this vendor's devices.
Role = Literal["compiler", "disassembler", "c_compiler", "collector"]


class Gpu(Strict):
    """One device reported by the vendor's listing.

    `processes_seen` only reflects processes visible in the current namespace
    and does not guarantee the device is idle. It is None when a real read-only
    probe cannot uniquely confirm the count, rather than a guessed zero.
    """

    index: int
    name: str
    uuid: str
    pci: str
    processes_seen: int | None
    processes_why: str | None = None


class Tool(Strict):
    """One external tool the engine needs, its resolved path, and its version."""

    role: Role
    name: str
    path: str | None
    version: str | None


class Detection(Strict):
    """Detected devices on this machine and the matching Platform description."""

    platform: Platform | None
    why: str
    known: tuple[str, ...]
    gpus: tuple[Gpu, ...]


@dataclass(frozen=True)
class RuntimeExpectation:
    """What one runtime-injected run was handed, and which processes must prove it.

    `plan_dir` is the isolated copy the injector read its plan from, `run_env` the
    environment the engine handed that run, and `targets` the run's own processes as
    `(pid, gpu_uuid)` pairs, one per device. Evidence belongs to this run only when it
    agrees with all three: a file left by another run, process or device is refused,
    never read, so a stale manifest cannot stand in for a run that produced none.
    """

    plan_dir: Path
    run_env: Mapping[str, str]
    targets: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class VerifiedManifest:
    """One device's post-instrumentation evidence, verified against the run's identity.

    `fields` is the manifest exactly as the injector wrote it. Nothing here is derived
    from a resource delta: a field the injector did not write is absent, not guessed.
    """

    name: str
    sha256: str
    pid: int
    gpu_uuid: str
    fields: Mapping[str, Any]


@dataclass(frozen=True)
class RuntimeEvidence:
    """Every device's verified evidence of one run, and the identity they all share."""

    plan_dir: Path
    manifests: tuple[VerifiedManifest, ...]

    @property
    def identity(self) -> tuple[str, str, str, int]:
        """`(plan_digest, func_digest, tool_so_sha256, sm)` every manifest agreed on."""
        first = self.manifests[0].fields
        return (
            str(first["plan_digest"]),
            str(first["func_digest"]),
            str(first["tool_so_sha256"]),
            int(first["sm"]),
        )

    @property
    def resources(self) -> tuple[dict[str, Any], ...]:
        """Per device, what the injector measured before and after, each its own metric.

        Local-memory bytes are reported as bytes: a byte delta is not an instruction
        count, and turning one into the other is the fabrication this shape exists to
        keep out of the structure and spill answers.
        """
        rows: list[dict[str, Any]] = []
        for one in self.manifests:
            f = one.fields
            rows.append(
                {
                    "pid": one.pid,
                    "gpu_uuid": one.gpu_uuid,
                    "instructions": {"orig": f["orig_instrs"], "inst": f["inst_instrs"]},
                    "registers": {"orig": f["orig_regs"], "inst": f["inst_regs"]},
                    "shared_bytes": {"orig": f["orig_shared"], "inst": f["inst_shared"]},
                    "local_bytes": {"orig": f["orig_local"], "inst": f["inst_local"],
                                    "delta": f["local_bytes_delta"]},
                    "stack_instructions": {n: {"orig": f[f"orig_{n}"], "inst": f[f"inst_{n}"]}
                                           for n in ("stl", "ldl")},
                    "binary_observed": bool(f["inst_binary_observed"]),
                }
            )
        return tuple(rows)


def evidence_diff(
    runs: Mapping[str, RuntimeEvidence], recorded: Sequence[str]
) -> dict[str, list[str]]:
    """Compare common identity to run 2, but full post-code only among recording runs."""
    def code(f: Mapping[str, Any]) -> tuple:
        return (
            f["inst_instrs"], f["inst_regs"], f["inst_shared"], f["inst_local"],
            f["inst_func_digest"], tuple(f["inst_mnemonics"]),
            tuple(tuple(s) for s in f["inst_loop_spans"]),
            tuple(sorted(f["inst_counts"].items())),
        )

    def view(ev: RuntimeEvidence) -> dict:
        return {m.gpu_uuid: (m.fields["installed_sites"], code(m.fields))
                for m in ev.manifests}

    want = view(next(iter(runs.values())))
    rec_runs = [n for n in recorded if n in runs]
    rec_want = view(runs[rec_runs[0]]) if rec_runs else want
    out: dict[str, list[str]] = {}
    for name, ev in runs.items():
        got = view(ev)
        both = got.keys() & want.keys()
        diff = ["duplicate_device"] if len(got) != len(ev.manifests) else []
        diff += ["devices"] if set(got) != set(want) else []
        diff += ["installed_sites"] if any(got[u][0] != want[u][0] for u in both) else []
        if name in rec_runs:
            rec_both = got.keys() & rec_want.keys()
            diff += ["instrumented_code"] if any(
                got[u][1] != rec_want[u][1] for u in rec_both) else []
        if diff:
            out[name] = diff
    return out


class Vendor(Protocol):
    name: str
    # Environment variables passed through the runner's allow-list (prefix ends in "_").
    environment: tuple[str, ...]
    # Environment variable naming visible devices inside the run (after `wrap`).
    devices_variable: str
    # Collector-injected variables preserved when restoring environment under sudo.
    collector_variables: tuple[str, ...]
    # Optional helper backend name passed to the target-process runtime.
    runonce_backend: str | None

    def collector_command(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None,
        output_dir: Path | None = None,
    ) -> list[str]:
        """Collector command prefix placed ahead of the tested program."""

    def collector_environment(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        output_dir: Path | None = None,
        freq_override_hz: int | None = None,
    ) -> Mapping[str, str]:
        """Variables the collector child needs beyond the run's own environment.

        The default is an empty mapping: a vendor whose collector needs no extra
        variables inherits this unchanged, so every vendor answers the same call
        rather than some lacking the method altogether.
        """
        return {}

    def capture_plan(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        freq_override_hz: int | None = None,
        output_dir: Path | None = None,
    ) -> CapturePlan:
        """The one immutable collection decision the launcher execs.

        Command and environment are decided together, once: a vendor whose two halves
        depend on the same choice (an armed sampling tool, a random output name) overrides
        this so the choice cannot be made twice and disagree. The default asks each half
        once and freezes the pair.
        """
        command = self.collector_command(
            mode, trace_only, env, raw_dir, platform, devices,
            freq_override_hz=freq_override_hz, output_dir=output_dir,
        )
        environment = self.collector_environment(
            mode, trace_only, env, raw_dir, platform, devices,
            output_dir=output_dir, freq_override_hz=freq_override_hz,
        )
        return CapturePlan(
            command=tuple(command),
            environment=dict(environment),
            devices=tuple(devices),
            mode=mode,
            freq_hz=freq_override_hz,
            output_id=str(output_dir if output_dir is not None else raw_dir),
        )

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        """Visible devices for this run as `(collector_index, uuid)` pairs."""

    def power_scope(
        self, env: Mapping[str, str] | None = None, *, wide: bool = False
    ) -> dict[str, str]:
        """Device scope for board-power sampling: caller's env, or every physical GPU
        when `wide` (under sudo the target process may run on a different GPU)."""

    def read(
        self,
        raw_dir: Path,
        platform: Platform,
        visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (),
        frequency_hz: int | None = None,
        output_dir: Path | None = None,
        targets: Sequence[tuple[str, int]] = (),
    ) -> CaptureData:
        """Read kernel windows and hardware counters from collector output in `raw_dir`.

        `targets` are the run's own processes as `(GPU UUID, pid)` pairs. A backend that
        aligns dispatch-level views (export vs report) must verify the target `(device,
        pid)` set is present in both; backends without such alignment may ignore them.
        """

    def available(self, mode: HardwareMode, platform: Platform) -> tuple[bool, str]:
        """Whether `mode` is ready on this machine right now, and a diagnostic message."""

    def gpus(self) -> list[Gpu]:
        """All devices of this vendor on this machine; never raises."""

    def platform_name(
        self, gpus: Sequence[Gpu], descriptions: Sequence[Platform]
    ) -> tuple[str | None, str]:
        """Exact description name matching `gpus`, or `(None, reason)`."""

    def fallback_platform(self, gpus: Sequence[Gpu]) -> tuple[Platform | None, str]:
        """Generic architecture Platform when no named description matches `gpus`."""

    def override_compute_units(
        self, platform: Platform, gpus: Sequence[Gpu]
    ) -> tuple[Platform, int | None]:
        """Read live compute-unit count from the driver, returning `(platform, count_or_None)`."""

    def check_metric_set(self, platform: Platform) -> dict[str, Any]:
        """Check whether the collector supports `platform.metric_set`; never elevates or raises."""

    def tools(self) -> list[Tool]:
        """Required vendor tools, paths, and versions; never raises."""

    def program_version(self, program: str) -> str | None:
        """Version string reported by the binary at `program`, or None."""

    def runtime_evidence(self, expect: RuntimeExpectation) -> RuntimeEvidence | None:
        """Load and verify one runtime-injected run's per-device post-instrumentation evidence.

        The default answers None and is not an abstract burden: a vendor whose devices have
        no runtime injector has no such evidence and inherits this answer. None is never a
        pass - the engine stops the call rather than letting structure or occupancy judge a
        binary nobody saw. A vendor that does inject refuses (`Rejected`) when a manifest is
        missing, corrupt, incomplete, or belongs to another run, process or device.
        """
        return None

    def read_binaries(
        self, files: Sequence[Path], *, evidence: RuntimeEvidence | None = None
    ) -> tuple[Instance, ...]:
        """Extract compiled kernel functions, resource usage, instructions, and probe tags.

        `evidence` is one run's verified post-instrumentation evidence, passed only for a
        frontend that injects at run time: the instrumented instance is then built from what
        the injector really installed, never from the build-time text it started from.
        """

    def power_sampler(
        self, env: Mapping[str, str] | None = None, platform: Platform | None = None
    ) -> "PowerSampler | None":
        """Optional run-6 board-power sampler scoped to `env`, or None if unsupported."""

    def calibrate_timer_domains(
        self,
        platform: Platform,
        env: Mapping[str, str] | None = None,
        *,
        work_dir: Path | None = None,
    ) -> "TimerCalibration | None":
        """Measure the constant wall-timer offsets between the platform's timer domains
        on this machine, domain 0 the reference, once per target device and keyed by its
        GPU UUID (`TimerCalibration.by_uuid`).

        This default answers None and is not an abstract burden: a vendor whose devices
        have one wall timer, or no probe for their domains, has nothing to calibrate and
        inherits this answer. None means honestly uncalibrated -- the decoder refuses a
        unified cross-domain timeline instead of guessing, and a card missing from
        `by_uuid` is never answered with another card's offsets.

        `work_dir` is the caller's isolated working directory: a probe that has to be
        built and run does both there, never in a shared system temporary directory.
        """
        return None


class PowerSampler(Protocol):
    """Lifecycle contract for an optional run-6 board-level power sampler."""

    why: str | None

    def start(self) -> None: ...
    def stop(self) -> PowerData | None: ...
    def close(self) -> None: ...

"""Device descriptions and the vendor protocol (Spec 9).

Responsible for: the shape of a device description (pure data, one JSON file
per known device or a generic architecture fallback), the interface a vendor
implements (how to collect, how to get kernel windows and counters, what this
machine has), and the shape of what it says this machine has.
Not responsible for: any particular device or vendor.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData, Instance, PowerData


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
    # True for static device reference curves that cannot prove dynamic sample coverage alone.
    reference: bool = False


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
    # Collector metric set, sampling rate, and curve definitions.
    metric_set: str
    metric_frequency_hz: int
    metric_frequency_secondary_hz: int = 20000
    metric_config: str | None = None
    # Empirically verified minimum board-power sensor refresh period (ns); None when unverified.
    power_min_refresh_ns: int | None = None
    curves: tuple[HardwareCurve, ...]
    # Vendor-neutral display labels for the compute unit, its lane group and the thread
    # block it runs, so the figure and summary speak this device's language (defaults
    # keep the wording every homogeneous device already uses).
    unit_name: str = "SM"
    lane_group_name: str = "warp"
    block_name: str = "CTA"
    # Heterogeneous unit families in physical unit order; empty on a homogeneous device,
    # which keeps every panel and label exactly as it was.
    unit_groups: tuple[UnitGroup, ...] = ()
    # Display name of each lane inside one block, in lane order; empty keeps lane numbers.
    lane_names: tuple[str, ...] = ()
    # Suffixes the compiler appends to one kernel's name when it emits a separate binary
    # per engine of a heterogeneous block; empty when one name is one compiled kernel.
    kernel_engine_suffixes: tuple[str, ...] = ()
    # How the collector reports hardware metrics: a sampled time series, or one
    # aggregate row per kernel dispatch.
    hardware_resolution: str = "time_series"
    # Which target-process helper backend this platform's runs use (see RunPlan.backend).
    runonce_backend: str = "default"


# External tools the engine needs on a machine with this vendor's devices.
Role = Literal["compiler", "disassembler", "c_compiler", "collector"]


class Gpu(Strict):
    """One device reported by the vendor's listing.

    `processes_seen` only reflects processes visible in the current namespace
    and does not guarantee the device is idle. None means the listing could not
    be read for this device, and `processes_why` says why: an unknown count is
    never reported as an idle device.
    """

    index: int
    name: str
    uuid: str
    pci: str
    processes_seen: int | None = None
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


class Vendor(Protocol):
    name: str
    # Environment variables passed through the runner's allow-list (prefix ends in "_").
    environment: tuple[str, ...]
    # Environment variable naming visible devices inside the run (after `wrap`).
    devices_variable: str
    # Collector-injected variables preserved when restoring environment under sudo.
    collector_variables: tuple[str, ...]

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

    def collector_environment(self, env: Mapping[str, str]) -> dict[str, str]:
        """Optional: extra variables the collector needs, derived from the run's env.

        The default adds nothing, so a vendor that needs no extra variables keeps
        the environment it already has. The caller merges the answer over the run's
        environment and never lets it replace the collector's own scratch TMPDIR.
        """
        return {}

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
    ) -> CaptureData:
        """Read kernel windows and hardware counters from collector output in `raw_dir`."""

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

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        """Extract compiled kernel functions, resource usage, instructions, and probe tags."""

    def power_sampler(
        self, env: Mapping[str, str] | None = None, platform: Platform | None = None
    ) -> "PowerSampler | None":
        """Optional run-6 board-power sampler scoped to `env`, or None if unsupported."""


class PowerSampler(Protocol):
    """Lifecycle contract for an optional run-6 board-level power sampler."""

    why: str | None

    def start(self) -> None: ...
    def stop(self) -> PowerData | None: ...
    def close(self) -> None: ...

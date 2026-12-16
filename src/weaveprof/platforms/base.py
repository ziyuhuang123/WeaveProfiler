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
from weaveprof.model import CaptureData, Instance


class UnitLimits(Strict):
    """Per-compute-unit hardware limits used for occupancy calculations."""

    threads: int
    ctas: int
    registers: int
    register_unit: int  # register allocation granularity per warp
    shared: int  # maximum configurable shared memory bytes per compute unit
    shared_unit: int  # shared memory allocation granularity per CTA in bytes
    shared_reserved: int  # system-reserved shared memory bytes per CTA


class HardwareCurve(Strict):
    """One curve of the hardware panel and summary: collector metric names summed
    and multiplied by `scale` to express percent of peak throughput."""

    name: str  # tensor_active_pct, sm_active_pct, memory_bw_pct, link_tx_pct, link_rx_pct
    metrics: tuple[str, ...]  # collector metric names to sum
    scale: float = 1.0
    label: str | None = None  # full human-readable legend label (Panel A)
    short: str | None = None  # compact summary-card label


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
    curves: tuple[HardwareCurve, ...]


# External tools the engine needs on a machine with this vendor's devices.
Role = Literal["compiler", "disassembler", "c_compiler", "collector"]


class Gpu(Strict):
    """One device reported by the vendor's listing.

    `processes_seen` only reflects processes visible in the current namespace
    and does not guarantee the device is idle.
    """

    index: int
    name: str
    uuid: str
    pci: str
    processes_seen: int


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

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        """Visible devices for this run as `(collector_index, uuid)` pairs."""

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

    def power_sampler(self) -> Any:
        """Optional run-6 board-power sampler; returns None or `{why, start(), stop()}`."""

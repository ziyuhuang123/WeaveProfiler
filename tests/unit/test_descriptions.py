"""The description layer: the devices, the agent hosts, and the choice of frontend.

What a machine has is found out here too (platforms.detect, platforms.tools): it is
the vendor that knows which model name belongs to which description, and doctor may
not name a device or one of a vendor's programs (Spec 9). No test here starts a
vendor program: what each would print is given to it.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from weaveprof import backends as platforms
from weaveprof import runonce
from weaveprof.backends.nvidia import backend as nvidia
from weaveprof.engine import frontends
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.vocab import HardwareMode
from weaveprof.integrations import hosts
from weaveprof.integrations.hosts.base import SKILL


def test_builtin_device_descriptions_load_and_name_their_vendor():
    h20 = platforms.load("h20")
    assert (h20.name, h20.vendor) == ("H20", "nvidia")
    assert h20.metric_set == "gh100"
    assert h20.metric_frequency_hz == 200000 and h20.metric_frequency_secondary_hz == 20000
    assert platforms.vendor_of(h20).name == "nvidia"
    for stem, expected_name, expected_set in (
        ("b200", "B200", "gb10x"),
        ("b300", "B300", "gb11x"),
    ):
        desc = platforms.load(stem)
        assert (desc.name, desc.vendor) == (expected_name, "nvidia")
        assert desc.metric_set == expected_set
        assert desc.metric_frequency_hz == 200000 and desc.metric_frequency_secondary_hz == 20000
        assert {"UTCQMMA", "UTMALDG", "UTMASTG", "UBLKCP", "UTCCP"} <= set(desc.main_instructions)
        tensor = next(c for c in desc.curves if c.name == "tensor_active_pct")
        assert tensor.scale == 1.0


def test_nvidia_platforms_and_generic_archs_have_high_rate_defaults_and_semantic_labels():
    """Built-in NVIDIA descriptions and generic fallbacks carry high single-GPU default
    rates, 20 kHz secondary floor, and human-readable semantic curve labels."""
    builtins = {
        stem: platforms.load(stem)
        for stem in platforms.known()
        if platforms.load(stem).vendor == "nvidia"
    }
    assert {"h20", "b200", "b300"} <= set(builtins)
    expected_primary = {"h20": 200000, "b200": 200000, "b300": 200000}
    expected_shorts = {
        "tensor_active_pct": "Tensor Active",
        "sm_active_pct": "Active SMs",
        "memory_bw_pct": "HBM BW",
        "link_tx_pct": "NVLink TX",
        "link_rx_pct": "NVLink RX",
        "sm_clock_mhz": "SM Clock",
    }
    for stem, desc in builtins.items():
        assert desc.metric_frequency_hz == expected_primary[stem]
        assert desc.metric_frequency_secondary_hz == 20000
        assert desc.metric_config is None
        by_name = {c.name: c for c in desc.curves}
        for curve_name, short in expected_shorts.items():
            expected_short = (
                "Tensor Active ×4" if stem == "h20" and curve_name == "tensor_active_pct" else short
            )
            assert by_name[curve_name].short == expected_short
            assert by_name[curve_name].label
        if stem == "h20":
            assert by_name["tensor_active_pct"].label == (
                "Tensor Active (normalized ×4 for H20)"
            )
        else:
            assert by_name["tensor_active_pct"].label == "Tensor Active %"

    assert set(nvidia._GENERIC_ARCHS) >= {"8.0", "8.6", "8.7", "8.9", "9.0", "10.0", "10.1", "10.3"}
    for cap, template in nvidia._GENERIC_ARCHS.items():
        expected_hz = 200000 if int(cap.split(".")[0]) >= 9 else 100000
        assert template.metric_frequency_hz == expected_hz, (
            f"cap {cap} uses {template.metric_frequency_hz}"
        )
        assert template.metric_frequency_secondary_hz == 20000
        assert template.metric_config is None
        by_name = {c.name: c for c in template.curves}
        assert by_name["tensor_active_pct"].label == "Tensor Active %"
        assert {c.name: c.short for c in template.curves} == expected_shorts


def test_legacy_platform_file_without_curve_labels_or_secondary_freq_still_loads(
    tmp_path, monkeypatch
):
    """Older WEAVEPROF_PLATFORM_FILE JSONs omitting label/short/secondary freq remain valid."""
    legacy = json.loads(platforms.load("h20").model_dump_json())
    legacy["name"] = "LegacyGPU"
    legacy.pop("metric_frequency_secondary_hz", None)
    legacy.pop("metric_config", None)
    for curve in legacy["curves"]:
        curve.pop("label", None)
        curve.pop("short", None)
    custom_file = tmp_path / "legacy_platform.json"
    custom_file.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = platforms.load_file(custom_file)
    assert loaded.name == "LegacyGPU"
    assert loaded.metric_frequency_secondary_hz == 20000
    assert loaded.metric_config is None
    assert all(c.label is None and c.short is None for c in loaded.curves)

    monkeypatch.setenv(platforms.PLATFORM_FILE_ENV, str(custom_file))
    detected = platforms.detect()
    assert detected.platform == loaded


@pytest.mark.parametrize("timer_hz", [0, -1, -1_000_000_000])
def test_a_non_positive_timer_rate_is_refused_by_the_description(timer_hz):
    """P1-3: the wall-anchor tick rate is explicit and positive; no silent recovery."""
    base = json.loads(platforms.load("h20").model_dump_json())
    base["timer_hz"] = timer_hz
    with pytest.raises(ValueError, match="timer_hz must be a positive tick rate"):
        platforms.Platform.model_validate(base)


@pytest.mark.parametrize(
    "domains, match",
    [
        ([{"units": []}], "declares no units"),
        ([{"units": [0, 1]}, {"units": [1, 2]}], "both declare unit 1"),
        ([{"units": [3, 3]}], "both declare unit 3"),
    ],
)
def test_empty_or_overlapping_timer_domains_are_refused_by_the_description(domains, match):
    """P1-3: domains are non-empty and pairwise disjoint, or the description is invalid."""
    base = json.loads(platforms.load("h20").model_dump_json())
    base["timer_domains"] = domains
    with pytest.raises(ValueError, match=match):
        platforms.Platform.model_validate(base)


def test_disjoint_timer_domains_and_a_positive_rate_load():
    base = json.loads(platforms.load("h20").model_dump_json())
    base["timer_hz"] = 500_000_000
    base["timer_domains"] = [{"units": [0, 1]}, {"units": [2, 3]}]
    loaded = platforms.Platform.model_validate(base)
    assert loaded.timer_hz == 500_000_000
    assert [d.units for d in loaded.timer_domains] == [(0, 1), (2, 3)]


def test_unknown_device_and_vendor_say_what_is_wrong():
    with pytest.raises(ValueError, match="no device description named 'nonexistent_gpu'"):
        platforms.load("nonexistent_gpu")
    orphan = platforms.load("h20").model_copy(update={"name": "X1", "vendor": "acme"})
    with pytest.raises(
        ValueError, match=r"names vendor 'acme'; known: \['amd', 'ascend', 'nvidia', 'ppu'\]"
    ):
        platforms.vendor_of(orphan)


def test_examples_use_the_cuda_cpp_frontend(example_dir):
    sources = json.loads((example_dir / "probe.json").read_text())["sources"]
    frontend = frontends.for_sources(sources)
    assert frontend.name == "cuda_cpp"
    assert frontends.get("cuda_cpp") is frontend


def test_headers_of_every_usual_spelling_are_c_or_cpp():
    names = ["k.cu", "a.cuh", "b.inl", "c.hxx", "d.cxx", "e.c", "f.ipp", "g.hh", "h.tpp"]
    assert frontends.for_sources(names).name == "cuda_cpp"


def test_unsupported_language_is_for_the_user_to_decide():
    with pytest.raises(Rejected) as rejected:
        frontends.for_sources(["kernel.cu", "kernel.py"])
    (problem,) = rejected.value.problems
    assert problem.who == "user" and rejected.value.next.startswith("Ask the user")
    assert problem.measured["suffixes"] == [".cu", ".py"]


LISTED = (
    "0, NVIDIA H20, GPU-11111111-2222-3333-4444-555555555555, 0000:0f:00.0\n"
    "1, NVIDIA H20, GPU-66666666-7777-8888-9999-aaaaaaaaaaaa, 0000:34:00.0\n"
)
BUSY = "GPU-66666666-7777-8888-9999-aaaaaaaaaaaa\nGPU-66666666-7777-8888-9999-aaaaaaaaaaaa\n"


@pytest.fixture
def printed(monkeypatch):
    """What each vendor program prints when asked a read-only question, by the program's
    name for `--version` and by the arguments for a query; a program the mapping does not
    name is not on this machine."""

    def set_up(answers: dict[str, str | None]):
        asked = []

        def ask(command):
            asked.append(list(command))
            if list(command[1:]) == ["--version"]:
                return answers.get(Path(command[0]).name)
            return answers.get(" ".join(command[1:]))

        def which(name):
            return f"/usr/local/bin/{name}" if name in answers else None

        monkeypatch.setattr(nvidia, "_ask", ask)
        monkeypatch.setattr(nvidia.shutil, "which", which)
        monkeypatch.setattr(platforms, "VENDORS", (nvidia.Nvidia(),))
        return asked

    return set_up


QUERIES = {
    "--query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader": LISTED,
    "--query-compute-apps=gpu_uuid --format=csv,noheader": BUSY,
}


def test_the_devices_and_the_processes_on_them_come_from_the_vendors_listing(printed):
    printed({"nvidia-smi": "", **QUERIES})
    found = nvidia.Nvidia().gpus()
    assert [(gpu.index, gpu.name, gpu.pci) for gpu in found] == [
        (0, "NVIDIA H20", "0000:0f:00.0"),
        (1, "NVIDIA H20", "0000:34:00.0"),
    ]
    assert [gpu.processes_seen for gpu in found] == [0, 2]


def test_a_machine_without_the_vendors_listing_has_no_device_of_it(printed):
    """Detect reports missing vendor tools without raising."""
    printed({})
    found = platforms.detect()
    assert (found.platform, found.gpus) == (None, ())
    assert "not on PATH" in found.why
    assert found.known == (
        "910B1", "910B3", "Ascend950DT", "B200", "B300", "H20", "MI308X", "ZW-M890P"
    )


def test_a_listing_that_does_not_answer_in_time_counts_as_no_device(monkeypatch):
    def hangs(command, **kwargs):
        raise subprocess.TimeoutExpired(command, nvidia.ASK_TIMEOUT_S)

    monkeypatch.setattr(nvidia.subprocess, "run", hangs)
    assert nvidia.Nvidia().gpus() == []
    assert nvidia._version("/usr/local/bin/front") is None


def test_the_description_whose_name_the_devices_hold_is_the_one(printed):
    printed({"nvidia-smi": "", **QUERIES})
    found = platforms.detect()
    assert found.platform is not None and found.platform.name == "H20"
    assert "the only description" in found.why
    assert [gpu.index for gpu in found.gpus] == [0, 1]


@pytest.mark.parametrize(
    "models, expected",
    [
        (["Model Unheard Of"], "no description's name is in"),
        (["NVIDIA H20", "Model Unheard Of"], "no description's name is in"),
    ],
    ids=["unknown", "mixed"],
)
def test_devices_no_description_matches_are_not_guessed_at(models, expected):
    """A wrong device description makes every number that comes out of it wrong."""
    gpus = [
        nvidia.Gpu(index=i, name=model, uuid=f"GPU-{i}", pci="0000:0f:00.0", processes_seen=0)
        for i, model in enumerate(models)
    ]
    name, why = nvidia.Nvidia().platform_name(gpus, [platforms.load("h20")])
    assert name is None and expected in why


def test_several_descriptions_matching_are_not_guessed_at_either():
    """A model name of several words can hold two descriptions' names ("NVIDIA GB200
    NVL72"): then there is no telling which, so neither is used. Matching whole words
    makes this rare, and it is still not a thing to guess at."""
    gpus = [nvidia.Gpu(index=0, name="NVIDIA GB200 NVL72", uuid="GPU-0", pci="x", processes_seen=0)]
    h20 = platforms.load("h20")
    two = [h20.model_copy(update={"name": n}) for n in ("GB200", "NVL72")]
    name, why = nvidia.Nvidia().platform_name(gpus, two)
    assert name is None and "are all in" in why


def test_the_programs_the_engine_needs_are_where_path_finds_them(printed):
    printed(
        {
            "nvcc": "Cuda compilation tools, release 13.3, V13.3.52",
            "cuobjdump": "cuobjdump V13.3.52",
            "nsys": "NVIDIA Nsight Systems version 2026.1.3.17-261335494983v0",
        }
    )
    found = {tool.role: tool for tool in platforms.tools()}
    assert found["compiler"].path == "/usr/local/bin/nvcc"
    assert [found[role].version for role in ("compiler", "disassembler", "collector")] == [
        "13.3",
        "13.3.52",
        "2026.1.3.17",
    ]
    assert found["collector"].name == "nsys"


def test_a_program_that_is_not_there_is_reported_as_not_there(printed):
    printed({})
    found = {tool.role: tool for tool in platforms.tools()}
    assert found["compiler"] == nvidia.Tool(
        role="compiler", name="nvcc", path=None, version=None
    )
    assert found["c_compiler"].name == "cc" and found["c_compiler"].path is None


def test_the_c_compiler_is_the_one_the_helper_library_compiles_with(monkeypatch):
    """C compiler lookup follows CC, then cc, then gcc."""
    monkeypatch.setenv("CC", "clang-42")
    monkeypatch.setattr(
        nvidia.shutil, "which", lambda name: "/opt/bin/clang-42" if name == "clang-42" else None
    )
    monkeypatch.setattr(nvidia, "_ask", lambda command: "clang version 42.0.1")
    (found,) = [tool for tool in nvidia.Nvidia().tools() if tool.role == "c_compiler"]
    assert (found.name, found.path, found.version) == ("clang-42", "/opt/bin/clang-42", "42.0.1")


def test_every_agent_host_description_loads_and_names_its_file(private_home):
    assert hosts.known() == ("antigravity", "claude-code", "codex", "qwen")
    for name in hosts.known():
        host = hosts.load(name)
        assert host.name == name
        assert hosts.root(host, private_home) == private_home / (host.root or "")
        assert not host.config.startswith("/") and host.format in ("json", "toml")


def test_an_unknown_agent_host_says_what_is_wrong():
    with pytest.raises(ValueError, match="no agent host description named 'gemini'"):
        hosts.load("gemini")


def test_an_agent_host_root_follows_the_variable_that_host_reads(monkeypatch, private_home):
    qwen = hosts.load("qwen")
    assert hosts.root(qwen, private_home) == private_home / ".qwen"
    monkeypatch.setenv(qwen.root_variable, "/somewhere/else")
    assert hosts.root(qwen) == Path("/somewhere/else")
    assert SKILL == "weaveprof/SKILL.md"


# --- whole-word matching, generic architecture fallback, and platform overrides --


@pytest.mark.parametrize(
    "model, description, matches",
    [
        ("NVIDIA H20", "H20", True),
        ("NVIDIA X999  ", "B300", False),
        ("NVIDIA H200", "H20", False),
        ("NVIDIA H100 80GB HBM3", "H20", False),
        ("NVIDIA H200 NVL", "H20", False),
        ("NVIDIA H20E", "H20", False),
        ("NVIDIA X999", "H20", False),
        ("NVIDIA H20 (Hopper)", "H20", True),
        ("NVIDIA H20-3e", "H20", True),
        ("NVIDIA A100-SXM4-40GB", "A100", True),
        ("NVIDIA H20", "h20", True),
        ("NVIDIA B300 SXM6", "B300", True),
        ("NVIDIA B200", "B200", True),
    ],
    ids=[
        "h20",
        "unknown-with-trailing-spaces",
        "h200",
        "h100-80gb",
        "h200-nvl",
        "h20e",
        "unknown-model",
        "parenthesised",
        "hyphen-suffix",
        "hyphenated",
        "case",
        "b300",
        "b200",
    ],
)
def test_a_description_matches_a_whole_word_of_the_model_name_not_a_substring(
    model, description, matches
):
    """Whole-word model matching prevents e.g. 'H20' from matching 'NVIDIA H200'."""
    gpus = [nvidia.Gpu(index=0, name=model, uuid="GPU-0", pci="0000:0f:00.0", processes_seen=0)]
    only = platforms.load("h20").model_copy(update={"name": description})
    name, why = nvidia.Nvidia().platform_name(gpus, [only])
    assert (name == description) is matches
    if not matches:
        assert name is None and "no description's name is in" in why


@pytest.mark.parametrize(
    "cap, expected_name, expected_metric_set, expected_default_sms",
    [
        ("8.0", "SM80", "ga100", 108),
        ("8.9", "SM89", "ad10x", 142),
        ("9.0", "SM90", "gh100", 132),
        ("10.0", "SM100", "gb10x", 148),
        ("10.1", "SM101", "gb10x", 148),
        ("10.3", "SM103", "gb11x", 148),
    ],
)
def test_generic_architecture_fallback_uses_compute_cap_and_driver_sm_count(
    printed, monkeypatch, cap, expected_name, expected_metric_set, expected_default_sms
):
    """When no named JSON matches, detect() falls back to a generic architecture template
    via `nvidia-smi --query-gpu=compute_cap` and reads SM count from `libcuda.so.1`."""
    listed = "0, NVIDIA Custom SKU, GPU-11111111-2222-3333-4444-555555555555, 0000:0f:00.0\n"
    printed(
        {
            "nvidia-smi": "",
            "--query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader": listed,
            "--query-compute-apps=gpu_uuid --format=csv,noheader": "",
            "--query-gpu=compute_cap --format=csv,noheader": f"{cap}\n",
        }
    )

    class FakeCudaDriver:
        def __init__(self, sm_count: int):
            self.sm_count = sm_count
            self.calls: list[tuple] = []

        def cuInit(self, flags: int) -> int:
            self.calls.append(("cuInit", flags))
            return 0

        def cuDeviceGetByPCIBusId(self, dev_ptr, pci_bytes: bytes) -> int:
            self.calls.append(("cuDeviceGetByPCIBusId", pci_bytes.decode()))
            dev_ptr._obj.value = 3
            return 0

        def cuDeviceGetAttribute(self, value_ptr, attr: int, dev) -> int:
            self.calls.append(("cuDeviceGetAttribute", attr, dev.value))
            assert attr == 16
            value_ptr._obj.value = self.sm_count
            return 0

    driver = FakeCudaDriver(sm_count=120)
    monkeypatch.setattr(nvidia.ctypes, "CDLL", lambda name: driver)
    found = platforms.detect()
    assert found.platform is not None
    assert found.platform.name == expected_name
    assert found.platform.metric_set == expected_metric_set
    assert found.platform.compute_units == 120
    assert "from driver" in found.why
    assert ("cuDeviceGetByPCIBusId", "0000:0f:00.0") in driver.calls
    assert ("cuDeviceGetAttribute", 16, 3) in driver.calls

    # If cuDeviceGetByPCIBusId fails, fall back to cuDeviceGet(0).
    class DeviceGetOnlyDriver:
        def cuInit(self, flags: int) -> int:
            return 0

        def cuDeviceGetByPCIBusId(self, dev_ptr, pci_bytes: bytes) -> int:
            return 101  # CUDA_ERROR_INVALID_DEVICE

        def cuDeviceGet(self, dev_ptr, ordinal: int) -> int:
            assert ordinal == 0
            dev_ptr._obj.value = 0
            return 0

        def cuDeviceGetAttribute(self, value_ptr, attr: int, dev) -> int:
            assert attr == 16 and dev.value == 0
            value_ptr._obj.value = 136
            return 0

    monkeypatch.setattr(nvidia.ctypes, "CDLL", lambda name: DeviceGetOnlyDriver())
    found_fallback = platforms.detect()
    assert found_fallback.platform is not None and found_fallback.platform.compute_units == 136

    # Without libcuda.so.1, fallback gracefully uses the architecture template's default SM count.
    def missing_driver(name: str):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(nvidia.ctypes, "CDLL", missing_driver)
    found_default = platforms.detect()
    assert found_default.platform is not None
    assert found_default.platform.compute_units == expected_default_sms
    assert f"default {expected_default_sms} SMs" in found_default.why


def test_generic_fallback_refuses_mixed_or_unsupported_compute_capabilities(printed):
    listed = (
        "0, NVIDIA Custom A, GPU-1111, 0000:0f:00.0\n"
        "1, NVIDIA Custom B, GPU-2222, 0000:34:00.0\n"
    )
    printed(
        {
            "nvidia-smi": "",
            "--query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader": listed,
            "--query-compute-apps=gpu_uuid --format=csv,noheader": "",
            "--query-gpu=compute_cap --format=csv,noheader": "8.0\n9.0\n",
        }
    )
    mixed = platforms.detect()
    assert mixed.platform is None and "mixed compute capabilities" in mixed.why

    printed(
        {
            "nvidia-smi": "",
            "--query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader": listed,
            "--query-compute-apps=gpu_uuid --format=csv,noheader": "",
            "--query-gpu=compute_cap --format=csv,noheader": "7.0\n7.0\n",
        }
    )
    unsupported = platforms.detect()
    assert unsupported.platform is None and "no generic architecture template" in unsupported.why


def test_platform_file_env_loads_custom_description_and_handles_errors(
    tmp_path, printed, monkeypatch
):
    printed({"nvidia-smi": "", **QUERIES})
    custom = platforms.load("b300").model_copy(update={"name": "CustomGPU", "compute_units": 96})
    custom_path = tmp_path / "custom.json"
    custom_path.write_text(custom.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("WEAVEPROF_PLATFORM_FILE", str(custom_path))
    found = platforms.detect()
    assert found.platform is not None and found.platform.name == "CustomGPU"
    assert found.platform.compute_units == 96
    assert "WEAVEPROF_PLATFORM_FILE" in found.why and len(found.gpus) == 2

    monkeypatch.setenv("WEAVEPROF_PLATFORM_FILE", str(tmp_path / "missing.json"))
    broken = platforms.detect()
    assert broken.platform is None and "failed to load WEAVEPROF_PLATFORM_FILE" in broken.why

    # Unknown vendor in custom platform file must be rejected on load, not deferred to vendor_of.
    bad_vendor = custom.model_copy(update={"vendor": "unknown"})
    bad_path = tmp_path / "bad_vendor.json"
    bad_path.write_text(bad_vendor.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="names vendor 'unknown'"):
        platforms.load_file(bad_path)
    monkeypatch.setenv("WEAVEPROF_PLATFORM_FILE", str(bad_path))
    rejected = platforms.detect()
    assert rejected.platform is None
    assert "failed to load WEAVEPROF_PLATFORM_FILE" in rejected.why
    assert "unknown" in rejected.why


def test_the_c_compiler_is_tried_in_three_steps_cc_then_cc_then_gcc(monkeypatch):
    """A `$CC` that is set but absent falls through to `cc`, then `gcc`."""
    monkeypatch.setenv("CC", "clang-42")
    assert runonce.c_compilers() == ("clang-42", "cc", "gcc")
    monkeypatch.delenv("CC")
    assert runonce.c_compilers() == ("cc", "gcc")

    monkeypatch.setenv("CC", "clang-42")
    there = {"cc": "/usr/bin/cc"}  # CC is set but not installed; gcc is not installed
    monkeypatch.setattr(runonce.shutil, "which", lambda name: there.get(name))
    assert runonce.c_compiler() == "/usr/bin/cc"
    there["clang-42"] = "/opt/bin/clang-42"  # CC wins once it is there
    assert runonce.c_compiler() == "/opt/bin/clang-42"
    assert runonce.c_compiler.__doc__ and runonce.c_compiler() is not None
    monkeypatch.setattr(runonce.shutil, "which", lambda name: None)
    assert runonce.c_compiler() is None


def test_a_collector_that_does_not_answer_counts_as_one_that_cannot_sample(monkeypatch):
    """The collector probe has an upper timeout bound so unresponsive tools fail fast."""
    monkeypatch.setattr(nvidia.shutil, "which", lambda name: f"/usr/local/bin/{name}")

    def hangs(command, **kwargs):
        assert kwargs.get("timeout") == nvidia.ASK_TIMEOUT_S, "the call must have a timeout"
        raise subprocess.TimeoutExpired(command, nvidia.ASK_TIMEOUT_S)

    monkeypatch.setattr(nvidia.subprocess, "run", hangs)
    available, why = nvidia.Nvidia().available(HardwareMode.DIRECT, platforms.load("h20"))
    assert available is False
    assert f"did not answer in {nvidia.ASK_TIMEOUT_S} seconds" in why
def test_a_hardware_mode_this_vendor_does_not_know_is_named_in_the_refusal(monkeypatch):
    """The only place in the engine that would format a vocabulary member into text a
    person reads (`platforms/nvidia.py`'s last line of `available`). It had no test, and
    a sentence a person sees without one is how it quietly changes back.

    **And today it cannot show a member at all.** `HardwareMode` has three, and all three
    are handled above this line, so what reaches it is something that is not a member -
    here a plain string, which renders as itself whichever base class the vocabulary has.
    [measured, on the tree that made `StrEnum` of them] no second site in the engine
    formats one of the five into text, by name or through an attribute ⟹ **that change
    moved nothing a person can reach today.**

    So what this test pins is the sentence's shape and that it is reachable at all, and
    **the day it does show a member is the day someone adds a fourth mode without
    handling it above** - which is the reason to keep this test rather than to delete it
    as covering an unreachable line. That a member in it would then read as its value
    (`off`, not `HardwareMode.OFF`) is pinned in `test_formats_vocab.py`, next to what
    must not change with it.
    """
    monkeypatch.setattr(
        nvidia.shutil, "which", lambda name: "/opt/bin/nsys" if name == "nsys" else None
    )
    available, why = nvidia.Nvidia().available("turbo", platforms.load("h20"))
    assert available is False and why == "unknown hardware mode turbo"


def test_where_a_call_may_leave_a_file_is_two_places_and_names_no_temporary_directory():
    """`paths.left_by_a_call`: the definition acceptance 5's first half had none of.

    What is asserted here is as much what is NOT a member as what is. The temporary
    working directory is left out on purpose: a call writes a great deal in it and
    removes it when it ends, and a definition that named it would make a working
    directory that was NOT removed an allowed thing - a leftover no check could report.
    So this pins that the answer is exactly two paths, and that neither of them is the
    system's temporary directory.
    """
    from weaveprof.engine.formats import paths

    out = Path("/somewhere/a/caller/asked/for")
    assert paths.left_by_a_call(out) == (paths.engine_dir(), out)
    assert paths.left_by_a_call(None) == (paths.engine_dir(),)
    # Said as what it has to catch rather than as "no member is under the system's
    # temporary directory", which is false where the tests run: their home is under it.
    leftover = Path(tempfile.gettempdir()) / "weaveprof-0123abc" / "raw"
    assert not any(
        leftover == where or where in leftover.parents for where in paths.left_by_a_call(out)
    ), (
        "a working directory that was not removed falls inside the definition, so "
        "nothing can report it"
    )


def test_the_engines_own_paths_follow_the_home_they_are_asked_under(monkeypatch, tmp_path):
    """Engine paths follow WEAVEPROF_HOME when set (non-empty), else HOME at call time."""
    from weaveprof.engine.formats import paths

    monkeypatch.delenv(paths.ENGINE_HOME_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    engine = tmp_path / "elsewhere" / ".weaveprof"
    assert paths.engine_dir() == engine
    for where in (paths.runs(), paths.seal_key(), paths.drawing_cache()):
        assert where.parent == engine

    # Blank or whitespace-only WEAVEPROF_HOME still falls back to $HOME/.weaveprof.
    for blank in ("", "   "):
        monkeypatch.setenv(paths.ENGINE_HOME_ENV, blank)
        assert paths.engine_dir() == engine

    # Non-empty WEAVEPROF_HOME redirects engine_dir() and all derived paths.
    custom = tmp_path / "shared-wp-home"
    monkeypatch.setenv(paths.ENGINE_HOME_ENV, f"  {custom}  ")
    assert paths.engine_dir() == custom
    assert paths.runs() == custom / "runs"
    assert paths.seal_key() == custom / "seal.key"
    assert paths.drawing_cache() == custom / "drawing-cache"
    assert paths.left_by_a_call(None) == (custom,)
    assert paths.left_by_a_call(tmp_path / "out") == (custom, tmp_path / "out")

    # Tilde expansion uses current HOME.
    monkeypatch.setenv(paths.ENGINE_HOME_ENV, "~/custom-weaveprof")
    assert paths.engine_dir() == tmp_path / "elsewhere" / "custom-weaveprof"


def test_builtin_match_overrides_compute_units_from_driver_and_respects_custom_file(
    tmp_path, printed, monkeypatch
):
    """Built-in platform matches dynamically override compute_units from the CUDA driver,
    keep static defaults when the driver is unavailable, tolerate lightweight vendor doubles,
    and never overwrite explicit WEAVEPROF_PLATFORM_FILE JSONs."""
    b200_listed = "0, NVIDIA B200, GPU-11111111-2222-3333-4444-555555555555, 0000:0f:00.0\n"
    printed(
        {
            "nvidia-smi": "",
            "--query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader": b200_listed,
            "--query-compute-apps=gpu_uuid --format=csv,noheader": "",
        }
    )

    # 1. Driver reports different SM count (e.g., 132 vs static 148) -> overridden & noted in why.
    monkeypatch.setattr(nvidia, "_sm_count", lambda pci=None: 132)
    found_diff = platforms.detect()
    assert found_diff.platform is not None
    assert found_diff.platform.name == "B200"
    assert found_diff.platform.metric_set == "gb10x"
    assert found_diff.platform.compute_units == 132
    assert "(132 SMs from driver)" in found_diff.why

    # 2. Driver reports same SM count (148) -> compute_units stays 148 without redundant note.
    monkeypatch.setattr(nvidia, "_sm_count", lambda pci=None: 148)
    found_same = platforms.detect()
    assert found_same.platform is not None and found_same.platform.compute_units == 148
    assert "from driver" not in found_same.why
    updated, sms = nvidia.Nvidia().override_compute_units(found_same.platform, found_same.gpus)
    assert updated == found_same.platform and sms == 148

    # 3. Driver unavailable -> keeps static 148 and returns (platform, None).
    monkeypatch.setattr(nvidia, "_sm_count", lambda pci=None: None)
    found_static = platforms.detect()
    assert found_static.platform is not None and found_static.platform.compute_units == 148
    assert "from driver" not in found_static.why
    assert nvidia.Nvidia().override_compute_units(found_static.platform, found_static.gpus) == (
        found_static.platform,
        None,
    )
    assert nvidia.Nvidia().override_compute_units(found_static.platform, ()) == (
        found_static.platform,
        None,
    )

    # 4. Explicit WEAVEPROF_PLATFORM_FILE is NOT overwritten even when driver reports 132.
    monkeypatch.setattr(nvidia, "_sm_count", lambda pci=None: 132)
    custom = platforms.load("b200").model_copy(update={"name": "PinnedB200", "compute_units": 96})
    custom_path = tmp_path / "pinned.json"
    custom_path.write_text(custom.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("WEAVEPROF_PLATFORM_FILE", str(custom_path))
    found_custom = platforms.detect()
    assert found_custom.platform is not None and found_custom.platform.compute_units == 96
    monkeypatch.delenv("WEAVEPROF_PLATFORM_FILE", raising=False)

    # 5. Lightweight FakeVendor without override_compute_units remains compatible.
    class FakeVendor:
        name = "nvidia"

        def gpus(self):
            return [
                nvidia.Gpu(index=0, name="NVIDIA B200", uuid="GPU-0", pci="0:0", processes_seen=0)
            ]

        def platform_name(self, gpus, descriptions):
            return "B200", "matched fake"

    monkeypatch.setattr(platforms, "VENDORS", (FakeVendor(),))
    found_fake = platforms.detect()
    assert found_fake.platform is not None and found_fake.platform.compute_units == 148
    assert found_fake.why == "matched fake"


# --- export.select() bimodal empty-path, CTA->SM lookup, and five-state warp roles --


def test_export_select_excludes_two_cta_cluster_empty_path_follower_and_picks_leader():
    """In a 2-CTA cluster where Follower CTAs still enter a conditional wrapper
    (`WP_REC(begin); if (is_leader) mainloop(); WP_REC(end);`), bimodal empty-path detection
    strips the ~150 ns Follower shells from effective coverage so `select()` always chooses
    a Leader CTA with active W06/W07 work."""
    from tests.unit.test_decode import A_, B_, PLAN, A, B, make
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection

    wpc = 8
    n_ctas = 8  # even CTAs = Leaders (SM 0,2,4,6), odd CTAs = Followers (SM 1,3,5,7)
    segs = {}
    for cta in range(n_ctas):
        is_leader = cta % 2 == 0
        sm = cta
        base = cta * wpc
        # Warps 0-5 run shared epilogue/setup (region A) ~50 us on BOTH Leader and Follower.
        for w in range(6):
            segs[base + w] = {
                "t0": 1000,
                "c0": 0,
                "rate": 1.0,
                "sm": sm,
                "end": 200_000,
                "records": [(10_000, A, 0), (60_000, A_, 0)],
            }
        # Warps 6-7 run region B: Leader runs 150 us mainloop; Follower runs 150 ns empty branch!
        b_len = 150_000 if is_leader else 150
        for w in (6, 7):
            segs[base + w] = {
                "t0": 1000,
                "c0": 0,
                "rate": 1.0,
                "sm": sm,
                "end": 200_000 if is_leader else 205_000,  # Followers slightly longer on purpose
                "records": [(10_000, B, 0), (10_000 + b_len, B_, 0)],
            }
    tl = decode.timeline_of(make(segs, n_segments=n_ctas * wpc), wpc, PLAN)
    feats = {f.cta: f for f in export.cta_features(tl)}

    # Followers have region B flagged as empty-path and W06/W07 excluded from active_warp_mask.
    for cta in range(n_ctas):
        f = feats[cta]
        if cta % 2 == 0:
            assert "/regions/1" in f.effective_regions
            assert "/regions/1" not in f.empty_path_regions
            assert f.active_warp_mask == 0xFF and f.active_warp_count == 8
        else:
            assert "/regions/1" not in f.effective_regions
            assert "/regions/1" in f.empty_path_regions
            assert f.active_warp_mask == 0x3F and f.active_warp_count == 6

    shown = export.select([tl], Selection(None, None))
    assert shown.ctas is not None and shown.sms is not None
    chosen_cta = shown.ctas[0]
    assert chosen_cta % 2 == 0  # MUST select a Leader CTA!
    assert shown.sms == (feats[chosen_cta].sm,)


def test_export_select_preserves_real_fast_vs_slow_paths_and_resolves_explicit_cta_sm():
    """Substantive fast-path (15 us) vs slow-path (60 us) is NOT treated as bimodal empty-path,
    and passing Selection(sms=None, ctas=(k,)) resolves the physical SM of CTA k."""
    from tests.unit.test_decode import A_, PLAN, A, make
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection

    segs = {}
    for cta, (sm, dur_ns) in enumerate(
        [(0, 15_000), (1, 16_000), (2, 60_000), (3, 62_000), (4, 65_000)]
    ):
        segs[cta] = {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "sm": sm,
            "end": dur_ns + 5_000,
            "records": [(1_000, A, 0), (1_000 + dur_ns, A_, 0)],
        }
    tl = decode.timeline_of(make(segs, n_segments=5), 1, PLAN)
    feats = {f.cta: f for f in export.cta_features(tl)}
    # Fast-path CTAs (15-16 us vs 60-65 us = 25% ratio) MUST stay effective, NOT empty-path.
    assert all(
        "/regions/0" in f.effective_regions and not f.empty_path_regions for f in feats.values()
    )

    # Explicit CTA without SM resolves its exact physical SM from timeline.
    assert export.select([tl], Selection(None, (0,))) == Selection((0,), (0,))
    assert export.select([tl], Selection(None, (4,))) == Selection((4,), (4,))
    assert export.select([tl], Selection(None, (0, 3))) == Selection((0, 3), (0, 3))


def test_export_warp_roles_report_unobserved_missing_and_avoid_uniform_slash_chains():
    """export.warp_roles_of and warp_roles_by_cta propagate five-state classification:
    unprobed anchored warps -> 'unobserved', missing anchors -> 'missing', explicit 'idle' ->
    'idle', and uniform multi-role kernels -> '' (no 'a/b/c' chain)."""
    from tests.unit.test_decode import A_, B_, PLAN, PROBE, A, B, make
    from weaveprof.engine import decode, export

    # 4-warp CTA: warp 0 runs A (producer), warp 1 explicit 'idle', warp 2 anchored unprobed,
    # warp 3 never opened an anchor at all.
    probe_spec = PROBE.model_copy(update={"warp_roles": {"1": "idle"}})
    segs = {
        0: {"records": [(110, A, 0), (150, A_, 0)], "end": 200, "sm": 0},
        1: {"records": [], "end": 200, "sm": 0},
        2: {"records": [], "end": 200, "sm": 0},
        # segment 3 omitted -> warp 3 missing anchor
    }
    tl = decode.timeline_of(make(segs, n_segments=4), 4, PLAN)
    expected = {0: "producer", 1: "idle", 2: "unobserved", 3: "missing"}
    assert export.warp_roles_of(tl, probe_spec) == expected
    assert export.warp_roles_by_cta(tl, probe_spec) == {0: expected}

    # Uniform kernel where both warps run A (role='producer') and B (role='consumer') -> ""
    uniform_segs = {
        0: {"records": [(110, A, 0), (130, A_, 0), (140, B, 0), (160, B_, 0)], "end": 200},
        1: {"records": [(110, A, 0), (130, A_, 0), (140, B, 0), (160, B_, 0)], "end": 200},
    }
    tl_u = decode.timeline_of(make(uniform_segs, n_segments=2), 2, PLAN)
    assert export.warp_roles_of(tl_u, PROBE) == {0: "", 1: ""}
    assert export.warp_roles_by_cta(tl_u, PROBE) == {0: {0: "", 1: ""}}


def test_export_select_ignores_unimodal_short_phases_continuous_ramps_and_trims_outliers():
    """Unimodal nanosecond phases and continuous causal ramps are NOT misclassified as bimodal
    empty-path; extreme duration outliers are trimmed before choosing the representative CTA."""
    from tests.unit.test_decode import A_, PLAN, A, make
    from weaveprof.engine import decode, export
    from weaveprof.engine.export import Selection

    # 1. Unimodal nanosecond barrier phase (150..350 ns) stays effective on every CTA.
    nano_segs = {
        cta: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "sm": cta,
            "end": 1_000,
            "records": [(100, A, 0), (100 + 150 + cta * 50, A_, 0)],
        }
        for cta in range(5)
    }
    tl_nano = decode.timeline_of(make(nano_segs, n_segments=5), 1, PLAN)
    assert all(not f.empty_path_regions for f in export.cta_features(tl_nano))

    # 2. Continuous causal ramp (10 us .. 100 us in 10 us steps) stays effective on every CTA.
    ramp_segs = {
        cta: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "sm": cta,
            "end": 120_000,
            "records": [(1_000, A, 0), (1_000 + (cta + 1) * 10_000, A_, 0)],
        }
        for cta in range(10)
    }
    tl_ramp = decode.timeline_of(make(ramp_segs, n_segments=10), 1, PLAN)
    assert all(not f.empty_path_regions for f in export.cta_features(tl_ramp))

    # 3. Globally trimmed outlier CTA on the median-busy SM is NEVER re-admitted on that SM.
    #    SM 0: 1 normal CTA (100 us, busy=100 us);
    #    SM 1 (median busy): 1 normal CTA (100 us) + 1 outlier CTA (800 us, busy=800 us);
    #    SM 2: 9 back-to-back normal CTAs (100 us each, busy=900 us).
    out_segs = {
        0: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "sm": 0,
            "end": 100_000,
            "records": [(1_000, A, 0), (51_000, A_, 0)],
        },
        1: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "sm": 1,
            "end": 100_000,
            "records": [(1_000, A, 0), (51_000, A_, 0)],
        },
        2: {
            "t0": 1000,
            "c0": 0,
            "rate": 1.0,
            "sm": 1,
            "end": 800_000,  # CTA 2: outlier (>5x median 100 us) on median-busy SM 1
            "records": [(1_000, A, 0), (51_000, A_, 0)],
        },
    }
    for k in range(9):
        out_segs[3 + k] = {
            "t0": 1000 + k * 100_000,
            "c0": 0,
            "rate": 1.0,
            "sm": 2,
            "end": 100_000,
            "records": [(1_000, A, 0), (51_000, A_, 0)],
        }
    tl_out = decode.timeline_of(make(out_segs, n_segments=12), 1, PLAN)
    shown = export.select([tl_out], Selection(None, None))
    assert shown == Selection((1,), (1,))
    # Unknown explicit CTA without SM keeps sms=None rather than pairing with an unrelated SM.
    assert export.select([tl_out], Selection(None, (99,))) == Selection(None, (99,))


def test_nvidia_ask_timeout_allows_multi_gpu_nsys_enumeration():
    """8-GPU hosts can take >25s for `nsys profile --gpu-metrics-devices=help`."""
    assert nvidia.ASK_TIMEOUT_S >= 60


def test_every_vendor_answers_collector_environment_with_an_empty_default():
    """A vendor whose collector needs no extra variables inherits the protocol's empty
    mapping, so the launch path never meets a vendor that lacks the call (P2)."""
    from weaveprof.backends.base import Vendor

    args = (HardwareMode.DIRECT, False, {}, Path("/tmp/raw"), None)
    assert Vendor.collector_environment(None, *args) == {}
    assert nvidia.Nvidia().collector_environment(*args, output_dir=Path("/tmp/out")) == {}

def test_model_names_are_stable_and_unique_across_vendor_directories():
    assert {"mi308x", "zw_m890p", "h20", "b200", "b300"} <= set(platforms.known())
    for name in platforms.known():
        model = platforms.load(name)
        assert platforms.vendor_of(model).name == model.vendor
    with pytest.raises(ValueError, match="no device description"):
        platforms.load("amd/mi308x")

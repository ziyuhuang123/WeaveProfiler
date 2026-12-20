"""Offline native regressions for the HIP recorder and the HIP VMM run-once shim."""

import shutil
import subprocess
from pathlib import Path

import pytest

from weaveprof.formats import records

ROOT = Path(__file__).resolve().parents[2]
DCS_SOURCE = ROOT / "src/weaveprof/runonce/wp_rocm_dcs.cpp"
RUNONCE_SOURCE = ROOT / "src/weaveprof/runonce/wp_runonce_hip.c"
RECORDER_SOURCE = ROOT / "src/weaveprof/recorders/hip_cpp/wp_recorder_hip.hpp"
CC = shutil.which("cc") or shutil.which("gcc")
CXX = shutil.which("c++") or shutil.which("g++")


def _compile(command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def _run(command, *, env=None, timeout=20):
    done = subprocess.run(
        [str(part) for part in command],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def _fields(output):
    return dict(line.split(" ", 1) for line in output.splitlines() if " " in line)


_RECORDER_PREFIX = r"""
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <unistd.h>
#define WP_NSEGMENTS 1u
#define WP_LAUNCH 0u
#define WP_SEGMENT_LOG2 3u
#define WP_SEGMENT_MASK 7u
#define WP_SEGMENT_BYTES 128u
#define WP_WARPS_PER_CTA 1u
#define device unused
#define ext_vector_type(n) vector_size((n) * sizeof(unsigned))
#define address_space(n)
static unsigned fake_cu, fake_se, fake_xcc;
static unsigned fake_dispatch_a[8] = {}, fake_dispatch_b[8] = {};
// One dispatch packet per launch: every wave of a launch reads the same address, and two
// concurrent launches never do. A thread of this harness stands for one wave.
static thread_local unsigned* host_dispatch_ptr = fake_dispatch_a;
static thread_local unsigned host_cx = 0;
static unsigned host_s_getreg(unsigned reg) {
    if (reg == ((3u << 11) | (8u << 6) | 4u)) return fake_cu;
    if (reg == ((1u << 11) | (13u << 6) | 4u)) return fake_se;
    return fake_xcc;
}
static unsigned long long host_cycles() { return 7; }
static unsigned long long host_wall() { return 9; }
static thread_local unsigned host_wx = 64, host_wy = 1, host_wz = 1;
static thread_local unsigned host_gx = 64, host_gy = 1, host_gz = 1;
static unsigned host_zero() { return 0; }
static unsigned host_wgx() { return host_wx; }
static unsigned host_wgy() { return host_wy; }
static unsigned host_wgz() { return host_wz; }
static unsigned host_gridx() { return host_gx; }
static unsigned host_gridy() { return host_gy; }
static unsigned host_gridz() { return host_gz; }
static void* host_dispatch() { return host_dispatch_ptr; }
static unsigned atomicAdd(unsigned* address, unsigned value) {
    return __atomic_fetch_add(address, value, __ATOMIC_RELAXED);
}
#define __builtin_amdgcn_s_getreg(reg) host_s_getreg(reg)
#define __builtin_readcyclecounter() host_cycles()
#define __builtin_amdgcn_s_memrealtime() host_wall()
#define __builtin_amdgcn_workgroup_size_x() host_wgx()
#define __builtin_amdgcn_workgroup_size_y() host_wgy()
#define __builtin_amdgcn_workgroup_size_z() host_wgz()
#define __builtin_amdgcn_grid_size_x() host_gridx()
#define __builtin_amdgcn_grid_size_y() host_gridy()
#define __builtin_amdgcn_grid_size_z() host_gridz()
#define __builtin_amdgcn_workitem_id_x() host_zero()
#define __builtin_amdgcn_workitem_id_y() host_zero()
#define __builtin_amdgcn_workitem_id_z() host_zero()
#define __builtin_amdgcn_workgroup_id_x() host_cx
#define __builtin_amdgcn_workgroup_id_y() host_zero()
#define __builtin_amdgcn_workgroup_id_z() host_zero()
#define __builtin_amdgcn_dispatch_ptr() host_dispatch()
#define __builtin_amdgcn_groupstaticsize() 0u
#define WP_HOST_RECORD_ASM(...) do { \
    unsigned host_masked_ = (cur + 1u) & WP_SEGMENT_MASK; \
    next = cur + 1u; \
    if (host_masked_ != 0u) cur = next; \
} while (0)
"""

_RECORDER_MAIN = r"""
int main() {
    size_t bytes = 2 * WP_SEGMENT_BYTES;
    void* mapped = mmap((void*)WP_BASE, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "mmap: %s\n", strerror(errno));
        return 2;
    }
    fake_xcc = 2; fake_se = 3; fake_cu = 4;
    unsigned cu4 = wp::physical_cu();
    fake_cu = 5;
    unsigned cu5 = wp::physical_cu();
    unsigned raw4 = (2u << 6) | (3u << 4) | 4u;
    if (cu4 != (WP_AUX_SPARSE | raw4) || cu5 != (WP_AUX_SPARSE | (raw4 + 1u))) return 3;
    if ((cu4 & WP_AUX_SPARSE) == 0u || (cu5 & WP_AUX_SPARSE) == 0u) return 9;

    memset(mapped, 0, bytes);
    unsigned* h = wp::header(0);
    unsigned cur = WP_CURSOR_(0u, 6u);
    wp::record<42>(cur, 0u);  // last writable record: not lost
    if (cur != WP_CURSOR_(0u, 7u) || h[3] != 0u) return 4;
    wp::record<42>(cur, 0u);
    wp::record<42>(cur, 0u);
    if (cur != WP_CURSOR_(0u, 7u) || h[3] != 2u) return 5;
    unsigned inert = WP_INERT;
    wp::record<42>(inert, 0u);
    if (inert != WP_INERT || h[3] != 2u) return 6;

    memset(mapped, 0, bytes);
    const int thread_count = 12;
    std::atomic<int> ready{0}, winners{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < thread_count; ++i) {
        threads.emplace_back([&]() {
            ready.fetch_add(1, std::memory_order_relaxed);
            while (ready.load(std::memory_order_acquire) != thread_count)
                std::this_thread::yield();
            wp::KernelScope scope;
            if (scope.cur != WP_INERT) winners.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& thread : threads) thread.join();
    if (winners.load() != 1 || h[2] != (unsigned)thread_count) return 7;
    if ((h[0] & WP_STATE_CLOSED) == 0u) return 8;
    munmap(mapped, bytes);
    printf("MARKER %u\n", WP_AUX_SPARSE);
    puts("RECORDER sparse-cu=marked-distinct lost=2 inert=0 ticket-winners=1");
    return 0;
}
"""


def _build_recorder(root, name: str, main: str, n_segments: int = 1):
    """Compile the production recorder for the host: only the AMD probe instruction block
    is replaced by its cursor equivalent, so the accounting, the launch ticket and the
    buffer-wide launch guard are the real code, compiled and executed."""
    prefix = _RECORDER_PREFIX.replace(
        "#define WP_NSEGMENTS 1u", f"#define WP_NSEGMENTS {n_segments}u"
    )
    marker = 'asm volatile(\n        "v_add_u32_e32'
    source = RECORDER_SOURCE.read_text()
    assert source.count(marker) == 1
    source = source.replace(marker, 'WP_HOST_RECORD_ASM(\n        "v_add_u32_e32')
    (root / "recorder_host.hpp").write_text(source)
    harness = root / f"{name}.cpp"
    harness.write_text(prefix + '\n#include "recorder_host.hpp"\n' + main)
    program = root / name
    _compile([
        CXX, "-O1", "-std=gnu++17", "-pthread", "-D_GNU_SOURCE", f"-I{root}",
        str(harness), "-o", str(program),
    ])
    return program


@pytest.fixture(scope="module")
def recorder_program(tmp_path_factory):
    if CXX is None:
        pytest.skip("no offline C++ compiler")
    return _build_recorder(tmp_path_factory.mktemp("recorder-native"), "recorder_harness",
                           _RECORDER_MAIN)


def test_hip_recorder_sparse_cu_lost_accounting_and_atomic_launch_ticket(recorder_program):
    output = _run([recorder_program])
    assert int(_fields(output)["MARKER"]) == records.AUX_SPARSE_PHYSICAL
    assert "sparse-cu=marked-distinct" in output
    assert "lost=2 inert=0" in output
    assert "ticket-winners=1" in output


_OVERLAP_MAIN = r"""
#include <cstdint>

static void spin_until(std::atomic<int>& ready, int n) {
    ready.fetch_add(1, std::memory_order_relaxed);
    while (ready.load(std::memory_order_acquire) != n) std::this_thread::yield();
}

// Two waves race for the two segments of ONE buffer: `token_b` is the dispatch packet of
// the second wave's launch (fake_dispatch_a for the same launch, fake_dispatch_b for another).
static int race(unsigned cta_a, unsigned cta_b, unsigned* token_b, int rounds,
                const char* dump, int* both_open, int* one_open, int* flagged) {
    const size_t bytes = 2 * WP_SEGMENT_BYTES + 4 * 10;
    void* mapped = mmap((void*)WP_BASE, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (mapped == MAP_FAILED) { fprintf(stderr, "mmap: %s\n", strerror(errno)); return 2; }
    for (int round = 0; round < rounds; ++round) {
        memset(mapped, 0, bytes);
        std::atomic<int> ready{0}, winners{0};
        std::thread a([&]() {
            host_cx = cta_a;
            host_dispatch_ptr = fake_dispatch_a;
            spin_until(ready, 2);
            wp::KernelScope scope;
            if (scope.cur != WP_INERT) winners.fetch_add(1, std::memory_order_relaxed);
        });
        std::thread b([&]() {
            host_cx = cta_b;
            host_dispatch_ptr = token_b;
            spin_until(ready, 2);
            wp::KernelScope scope;
            if (scope.cur != WP_INERT) winners.fetch_add(1, std::memory_order_relaxed);
        });
        a.join();
        b.join();
        unsigned* info = wp::header(WP_NSEGMENTS);
        int open = 0;
        for (unsigned s = 0; s < 2; ++s)
            open += (wp::header(s)[0] & (WP_STATE_OPEN | WP_STATE_CLOSED)) != 0;
        *both_open += open == 2;
        *one_open += open == 1;
        *flagged += (info[WP_INFO_FLAGS_] & WP_FLAG_MIXED_LAUNCH) != 0;
        if (winners.load() != open) return 20;
        const unsigned long long owner =
            (unsigned long long)info[WP_INFO_OWNER_]
            | ((unsigned long long)info[WP_INFO_OWNER_ + 1] << 32);
        if (open && owner == 0ull) return 21;
        if (open && owner != (unsigned long long)(uintptr_t)fake_dispatch_a
            && owner != (unsigned long long)(uintptr_t)token_b) return 22;
    }
    if (dump) {
        FILE* out = fopen(dump, "wb");
        if (!out) return 23;
        if (fwrite(mapped, 1, bytes, out) != bytes) { fclose(out); return 24; }
        fclose(out);
    }
    munmap(mapped, bytes);
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 3) return 64;
    int both = 0, one = 0, flag = 0;
    const int rounds = 200;
    if (race(0, 1, fake_dispatch_b, rounds, argv[1], &both, &one, &flag)) return 10;
    if (both != 0 || one != rounds || flag != rounds) return 11;
    printf("OVERLAP rounds=%d both-open=%d one-open=%d flagged=%d\n", rounds, both, one, flag);
    both = one = flag = 0;
    if (race(0, 1, fake_dispatch_a, 1, argv[2], &both, &one, &flag)) return 12;
    if (both != 1 || one != 0 || flag != 0) return 13;
    puts("SAME-LAUNCH both-open=1 flagged=0");
    return 0;
}
"""


@pytest.fixture(scope="module")
def recorder_overlap_program(tmp_path_factory):
    if CXX is None:
        pytest.skip("no offline C++ compiler")
    return _build_recorder(
        tmp_path_factory.mktemp("recorder-overlap"), "recorder_overlap", _OVERLAP_MAIN,
        n_segments=2,
    )


def test_two_overlapping_launches_never_splice_one_valid_buffer(recorder_overlap_program, tmp_path):
    """P0-5: a per-segment ticket alone lets launch A win segment 0 while launch B wins
    segment 1. The buffer-wide owner guard must leave exactly one launch recording, flag
    the buffer, and the engine must refuse that flagged buffer instead of reading a
    spliced timeline. Two waves of ONE launch still both record."""
    from tests.unit.test_checks import PLAN, evidence
    from weaveprof import checks, decode

    mixed, same = tmp_path / "mixed.bin", tmp_path / "same.bin"
    output = _run([recorder_overlap_program, mixed, same])
    assert "both-open=0" in output and "one-open=200" in output and "flagged=200" in output
    assert "SAME-LAUNCH both-open=1 flagged=0" in output

    bad = records.split(mixed.read_bytes(), 3, 2)
    assert bad.mixed_launch is True and bad.launch_owner != 0
    assert int((bad.state != 0).sum()) == 1  # one launch's wave recorded, the other nothing
    bad_dir, good_dir = tmp_path / "bad", tmp_path / "good"
    bad_dir.mkdir()
    good_dir.mkdir()
    result = checks.records(evidence(bad_dir, gpus={"0": decode.timeline_of(bad, 1, PLAN)}))
    assert not result.passed
    assert result.summary["mixed_launch_gpus"] == ["0"]
    assert any(p.who == "user" and "overlapping launches" in p.what for p in result.problems)

    good = records.split(same.read_bytes(), 3, 2)
    assert good.mixed_launch is False and good.launch_owner != 0
    assert int((good.state != 0).sum()) == 2  # both waves of one launch recorded
    ok = checks.records(evidence(good_dir, gpus={"0": decode.timeline_of(good, 1, PLAN)}))
    assert ok.summary["mixed_launch_gpus"] == []


# --- Astra Round-4 precise counterexample regressions (1 P0 + 3 P1) -------------------


def test_sealed_cu_map_survives_cross_machine_reexport(tmp_path, monkeypatch):
    """P0-1: the physical_id -> display_row map is sealed into summary.json per GPU, and a
    post-hoc re-export reads ONLY that sealed map (by GPU label) — never the engine's mutable
    cross-run cache and never a position in env.gpus_used. Two machines whose local caches
    would renumber the units differently must select the identical units from one artifact."""
    import json
    import struct

    from weaveprof import decode, pipeline
    from weaveprof.export import Selection
    from weaveprof.formats import records

    out = tmp_path / "artifact"
    (out / "input").mkdir(parents=True)
    # Two warps on sparse physical CUs 4 and 9, the marker bit set as the HIP recorder writes.
    physical, log2 = [4, 9], 3
    seg = 16 << log2
    buf = bytearray(len(physical) * seg + 40)
    begin_tag, end_tag = 1, 2 | records.TAG_END
    for w, phys in enumerate(physical):
        base = w * seg
        struct.pack_into("<4I", buf, base, records.STATE_CLOSED, 7, 1, 0)
        t0, c0 = 1_000_000 + 10 * w, 5000
        aux = records.AUX_SPARSE_PHYSICAL | phys
        rows = [(t0, records.TAG_OPEN, aux), (c0, records.TAG_CLOCK, 0),
                (c0 + 100, begin_tag, 0), (c0 + 600, end_tag, 0),
                (t0 + 2000, records.TAG_CLOSE, aux), (c0 + 1000, records.TAG_CLOCK, 0)]
        for i, (clock, tag, a) in enumerate(rows, start=1):
            struct.pack_into("<QII", buf, base + 16 * i, clock, tag, a)
    struct.pack_into("<10I", buf, len(physical) * seg, 1, 1, 1, 128, 1, 1, 0, 0, 0, 0)
    (out / "records.bin").write_bytes(bytes(buf))
    summary = {
        "schema": 1, "code": 0,
        "kernel": {"name": "k", "compiled": "_Z1kPf", "launch": 0, "grid": [1, 1, 1],
                   "block": [128, 1, 1], "warps_per_cta": 2, "segment_records": 1 << log2},
        "probes": [{"tag": begin_tag, "kind": "region_begin", "ref": "/regions/0"},
                   {"tag": end_tag, "kind": "region_end", "ref": "/regions/0"}],
        # gpus_used[0] is a decoy: a positional cards[gpu] lookup would bind the wrong device.
        "env": {"device": "MI308X",
                "gpus_used": [{"uuid": "decoy", "pci_bus": None},
                              {"uuid": "u-sparse", "pci_bus": None}]},
        "per_gpu": [{"gpu": 0, "device": {"uuid": "u-sparse", "ordinal": 0},
                     "cu_rows": {"4": 0, "9": 1}}],
    }
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "input" / "probe.json").write_text(json.dumps({
        "kernel": "k", "sources": {"k.hip": "sha256:" + "ab" * 32},
        "regions": [{"name": "work", "file": "k.hip", "lines": [1, 2]}],
    }))

    def _no_cache(*_a, **_k):
        raise AssertionError("re-export consulted the engine-global CU cache")

    monkeypatch.setattr(pipeline, "_known_cu_rows", _no_cache)
    assert pipeline._sealed_cu_rows(summary, 0) == {4: 0, 9: 1}
    constants = pipeline._layout(out / "records.bin", 1 << log2, 2)
    plan = pipeline._vocabulary(summary, out)
    timeline = decode.read_timeline(
        out / "records.bin", constants, plan, pipeline._sealed_cu_rows(summary, 0)
    )
    assert timeline.sparse_physical is True
    assert timeline.warps["physical_id"].tolist() == [4, 9]
    assert timeline.warps["sm"].tolist() == [0, 1]

    covers = []
    for machine in ("A", "B"):
        cache = tmp_path / f"cache-{machine}"
        cache.mkdir()
        monkeypatch.setattr(pipeline.paths, "cu_maps", lambda c=cache: c)
        target = tmp_path / f"trace-{machine}.perfetto-trace.gz"
        answer = pipeline.export_trace(out, 0, Selection((0, 1), None), target)
        assert answer["bytes"] > 0
        covers.append(answer["covers"]["sms_chosen_for_detail"])
    assert covers[0] == covers[1] == [0, 1]


def test_dcs_joint_pid_device_attribution_rejects_cross_mismatch(tmp_path, monkeypatch):
    """P1-1: PID 100 ran on GPU A, so its DCS series physically on GPU B must not be adopted
    just because PID 100 is in the trace and GPU B was requested. Attribution is the JOINT
    (pid, physical_device) pair, and the merge records the device-level observation scope."""
    from tests.unit.test_amd import _dcs_window, _mi308x, _two_cards, _write_dcs
    from weaveprof.platforms import amd

    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    p = _mi308x()
    base = 5_000_000_000_000_000
    windows = [(base + i * 100_000, base + (i + 1) * 100_000, _dcs_window(142_000.0, 50.0, 90.0))
               for i in range(3)]
    uuid_a, uuid_b = "9df375f0f4e516de", "56a24ecf03af2238"
    devices = [(0, uuid_a), (1, uuid_b)]
    path_b = tmp_path / "dcs_100_0000-80-00.0.csv"
    _write_dcs(path_b, windows, pci="0000:80:00.0")  # PID 100's series physically on GPU B
    # The old PID-set-only check would wrongly adopt GPU B's series for a PID seen on GPU A.
    assert amd._dcs_merge([path_b], p, devices, None, target_pids={100}) is not None
    # The joint (pid, physical_device) check refuses the cross-mismatch.
    assert amd._dcs_merge([path_b], p, devices, None, target_pairs={(100, uuid_a)}) is None
    # The matching pair is adopted, and the observation scope is recorded in metadata.
    hw = amd._dcs_merge([path_b], p, devices, None, target_pairs={(100, uuid_b)})
    assert hw is not None and hw.uuids == {1: uuid_b}
    assert hw.metadata["observation_scope"] == "(pid, physical_device, measurement_window)"
    assert {"pid": 100, "uuid": uuid_b} in hw.metadata["observed"]


def test_processes_seen_requires_every_declared_index(tmp_path, monkeypatch):
    """P1-2: 'PID 7 is using 2 DRM devices' must return None when only one index line arrives,
    or a banner closes the log before the second index, or a new PID header interrupts — never
    a partial count and never a false zero."""
    from tests.unit.test_amd import _two_cards
    from weaveprof.platforms import amd

    monkeypatch.setattr(amd, "_smi_cards", _two_cards)
    monkeypatch.setattr(amd.shutil, "which", lambda name: "/usr/bin/rocm-smi")
    drm = tmp_path / "drm"
    for minor, pci in ((128, "0000:0a:00.0"), (136, "0000:80:00.0")):
        (drm / f"renderD{minor}").mkdir(parents=True)
        (tmp_path / pci).mkdir()
        (drm / f"renderD{minor}" / "device").symlink_to(tmp_path / pci)
    # Both declared indices arrive: confirmed counts, one process per GPU.
    monkeypatch.setattr(amd, "_ask", lambda cmd: "PID 7 is using 2 DRM device(s):\n0 1\n")
    assert amd._processes_seen(drm_root=drm) == {"9df375f0f4e516de": 1, "56a24ecf03af2238": 1}
    # Only one of the two declared indices arrives before EOF: None, never a partial count.
    monkeypatch.setattr(amd, "_ask", lambda cmd: "PID 7 is using 2 DRM device(s):\n0\n")
    assert amd._processes_seen(drm_root=drm) is None
    # A banner closes the log before the second index arrives: None, never a false zero.
    monkeypatch.setattr(amd, "_ask", lambda cmd: (
        "PID 7 is using 2 DRM device(s):\n0\n"
        "==== ROCm System Management Interface ====\n"
    ))
    assert amd._processes_seen(drm_root=drm) is None
    # A new PID header before the previous one's indices all arrived: None.
    monkeypatch.setattr(amd, "_ask", lambda cmd: (
        "PID 7 is using 2 DRM device(s):\n0\nPID 8 is using 1 DRM device(s):\n1\n"
    ))
    assert amd._processes_seen(drm_root=drm) is None

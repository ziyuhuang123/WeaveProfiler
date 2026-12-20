"""Offline native regressions for the HIP recorder and the HIP VMM run-once shim."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_hip_runonce import _FAKE_HIP_HEADER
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


_FAKE_HIP_C = r"""
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <string.h>
#define WP_BASE 0x600000000000ULL
static char calls[4096];
static int failures[16];
static void note(char call) {
    size_t n = strlen(calls);
    if (n + 1 < sizeof(calls)) { calls[n] = call; calls[n + 1] = 0; }
}
static hipError_t fail_at(int op, char call) {
    note(call);
    return failures[op];
}
void fake_reset(void) { memset(calls, 0, sizeof(calls)); memset(failures, 0, sizeof(failures)); }
void fake_fail(int op, int code) { failures[op] = code; }
const char* fake_calls(void) { return calls; }
hipError_t hipInit(unsigned int flags) { (void)flags; return hipSuccess; }
const char* hipGetErrorName(hipError_t error) { (void)error; return "fake HIP failure"; }
hipError_t hipGetDevice(int* device) { *device = 0; return hipSuccess; }
hipError_t hipDeviceSynchronize(void) { return hipSuccess; }
hipError_t hipDeviceGetUuid(hipUUID* id, hipDevice_t device) {
    (void)device; memcpy(id->bytes, "0123456789abcdef", 16); return hipSuccess;
}
hipError_t hipDeviceGetPCIBusId(char* bus, int size, int device) {
    (void)device; snprintf(bus, (size_t)size, "0000:a4:00.0"); return hipSuccess;
}
hipError_t hipMemGetAllocationGranularity(
    size_t* granularity, const hipMemAllocationProp* prop,
    hipMemAllocationGranularity_flags flags) {
    (void)prop; (void)flags; *granularity = 4096; return hipSuccess;
}
hipError_t hipMemAddressReserve(
    void** out, size_t size, size_t alignment, void* address, unsigned long long flags) {
    (void)size; (void)alignment; (void)address; (void)flags;
    hipError_t error = fail_at(1, 'R');
    if (error) return error;
    *out = failures[9] ? (void*)0x700000000000ULL : (void*)WP_BASE;
    return hipSuccess;
}
hipError_t hipMemAddressFree(void* address, size_t size) {
    (void)address; (void)size; return fail_at(8, 'F');
}
hipError_t hipMemCreate(
    hipMemGenericAllocationHandle_t* handle, size_t size, const hipMemAllocationProp* prop,
    unsigned long long flags) {
    (void)size; (void)prop; (void)flags;
    hipError_t error = fail_at(2, 'C');
    if (!error) *handle = (void*)0x1234;
    return error;
}
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle) {
    (void)handle; return fail_at(7, 'H');
}
hipError_t hipMemMap(
    void* address, size_t size, size_t offset, hipMemGenericAllocationHandle_t handle,
    unsigned long long flags) {
    (void)address; (void)size; (void)offset; (void)handle; (void)flags;
    return fail_at(3, 'M');
}
hipError_t hipMemUnmap(void* address, size_t size) {
    (void)address; (void)size; return fail_at(6, 'U');
}
hipError_t hipMemSetAccess(
    void* address, size_t size, const hipMemAccessDesc* desc, size_t count) {
    (void)address; (void)size; (void)desc; (void)count; return fail_at(4, 'A');
}
hipError_t hipMemsetD8(hipDeviceptr_t address, unsigned char value, size_t size) {
    (void)address; (void)value; (void)size; return fail_at(5, 'Z');
}
hipError_t hipMemcpyDtoH(void* host, hipDeviceptr_t device, size_t size) {
    (void)device; note('D'); memset(host, 0, size); return hipSuccess;
}
hipError_t hipProfilerStart(void) { return hipSuccess; }
hipError_t hipProfilerStop(void) { return hipSuccess; }
"""

_RUNONCE_HARNESS = r"""
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
void fake_reset(void);
void fake_fail(int, int);
const char* fake_calls(void);
int wp_open(int*, char[33], char[32]);
int wp_map(unsigned long long);
int wp_zero(void);
int wp_read(void*, unsigned long long, unsigned long long);
int wp_unmap(void);
const char* wp_error(void);
#define CHECK(condition, code) do { \
    if (!(condition)) { \
        fprintf(stderr, "check failed line %d: %s; calls=%s error=%s\n", \
                __LINE__, #condition, fake_calls(), wp_error()); \
        return code; \
    } \
} while (0)
static int open_runtime(void) {
    int ordinal = -1;
    char uuid[33], bus[32];
    return wp_open(&ordinal, uuid, bus) == 0 && ordinal == 0 ? 0 : 2;
}
static int cleanup_cases(void) {
    struct Case { int op, code; const char* calls; const char* error; };
    const struct Case cases[] = {
        {1, 41, "R", "cannot reserve"},
        {9, hipErrorInvalidValue, "RF", "must be at device address"},
        {2, 42, "RCF", "cannot allocate"},
        {3, 43, "RCMHF", "cannot map"},
        {4, 44, "RCMAUHF", "cannot give access"},
        {5, 45, "RCMAZUHF", "cannot clear"},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        fake_reset();
        fake_fail(cases[i].op, cases[i].code);
        CHECK(wp_map(65536) == cases[i].code, 10);
        CHECK(!strcmp(fake_calls(), cases[i].calls), 11);
        CHECK(strstr(wp_error(), cases[i].error) != NULL, 12);
        // Every failed map reset all ownership/resource state, so a clean map works.
        fake_reset();
        CHECK(wp_map(65536) == 0, 13);
        CHECK(wp_unmap() == 0, 14);
    }
    puts("RUNONCE map-failures=reverse-cleanup state=reset");
    return 0;
}
static int unmap_failures(void) {
    CHECK(wp_map(65536) == 0, 20);
    fake_reset();
    fake_fail(6, 61);
    fake_fail(7, 62);
    fake_fail(8, 63);
    CHECK(wp_unmap() == 61, 21);
    CHECK(!strcmp(fake_calls(), "UHF"), 22);
    CHECK(strstr(wp_error(), "cannot unmap") != NULL, 23);
    fake_reset();
    CHECK(wp_unmap() == 0, 24);
    CHECK(!strcmp(fake_calls(), ""), 25);
    CHECK(wp_map(65536) == 0, 26);
    CHECK(wp_unmap() == 0, 27);
    puts("RUNONCE unmap=UHF first-error=61 state=reset");
    return 0;
}
static int fork_isolation(void) {
    CHECK(wp_map(65536) == 0, 30);
    fake_reset();
    pid_t child = fork();
    CHECK(child >= 0, 31);
    if (child == 0) {
        unsigned char byte = 0;
        int zero = wp_zero();
        int read = wp_read(&byte, 0, 1);
        int unmap = wp_unmap();
        int map = wp_map(65536);
        _exit(zero != 0 && read != 0 && unmap != 0 && map != 0
                      && !strcmp(fake_calls(), "") ? 0 : 1);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child, 32);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, 33);
    CHECK(!strcmp(fake_calls(), ""), 34);
    CHECK(wp_zero() == 0, 35);
    unsigned char byte = 1;
    CHECK(wp_read(&byte, 0, 1) == 0 && byte == 0, 36);
    fake_reset();
    CHECK(wp_unmap() == 0, 37);
    CHECK(!strcmp(fake_calls(), "UHF"), 38);
    puts("RUNONCE fork-child-calls=0 parent-mapping=intact");
    return 0;
}
int main(int argc, char** argv) {
    if (argc != 2 || open_runtime()) return 64;
    if (!strcmp(argv[1], "cleanup")) return cleanup_cases();
    if (!strcmp(argv[1], "unmap")) return unmap_failures();
    if (!strcmp(argv[1], "fork")) return fork_isolation();
    return 64;
}
"""


@pytest.fixture(scope="module")
def runonce_program(tmp_path_factory):
    if CC is None:
        pytest.skip("no offline C compiler")
    root = tmp_path_factory.mktemp("runonce-native")
    include = root / "include/hip"
    include.mkdir(parents=True)
    (include / "hip_runtime_api.h").write_text(_FAKE_HIP_HEADER)
    fake = root / "fake_hip.c"
    fake.write_text(_FAKE_HIP_C)
    fake_lib = root / "libamdhip64.so"
    _compile([
        CC, "-O1", "-std=gnu99", "-shared", "-fPIC", f"-I{root / 'include'}",
        str(fake), "-Wl,-soname,libamdhip64.so", "-o", str(fake_lib),
    ])
    shim_lib = root / "libwp_runonce_test.so"
    _compile([
        CC, "-O1", "-std=gnu99", "-shared", "-fPIC", "-D__HIP_PLATFORM_AMD__",
        f"-I{root / 'include'}", str(RUNONCE_SOURCE), "-o", str(shim_lib), "-ldl",
    ])
    harness = root / "runonce_harness.c"
    harness.write_text(_RUNONCE_HARNESS)
    program = root / "runonce_harness"
    _compile([
        CC, "-O1", "-std=gnu99", f"-I{root / 'include'}", str(harness),
        f"-L{root}", "-lwp_runonce_test", "-lamdhip64", f"-Wl,-rpath,{root}",
        "-o", str(program), "-ldl",
    ])
    return program


def test_hip_runonce_every_map_failure_cleans_up_in_reverse_order(runonce_program):
    output = _run([runonce_program, "cleanup"])
    assert "map-failures=reverse-cleanup" in output
    assert "state=reset" in output


def test_hip_runonce_unmap_runs_all_cleanup_and_keeps_first_error(runonce_program):
    output = _run([runonce_program, "unmap"])
    assert "unmap=UHF first-error=61 state=reset" in output


def test_hip_runonce_fork_child_never_touches_parent_mapping(runonce_program):
    output = _run([runonce_program, "fork"])
    assert "fork-child-calls=0" in output
    assert "parent-mapping=intact" in output


def _make_dcs_headers(root):
    include = root / "include/rocprofiler-sdk"
    include.mkdir(parents=True)
    (include / "fake.h").write_text(r"""
#ifndef WP_FAKE_ROCPROFILER_H
#define WP_FAKE_ROCPROFILER_H
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef int rocprofiler_status_t;
typedef uint64_t rocprofiler_timestamp_t;
typedef struct { uint64_t handle; } rocprofiler_context_id_t;
typedef struct { uint64_t handle; } rocprofiler_counter_config_id_t;
typedef struct { uint64_t handle; } rocprofiler_agent_id_t;
typedef struct { uint64_t handle; } rocprofiler_counter_id_t;
typedef struct { uint64_t handle; } rocprofiler_buffer_id_t;
typedef struct { uint64_t value; } rocprofiler_user_data_t;
typedef struct { const char* name; } rocprofiler_client_id_t;
typedef void (*rocprofiler_client_finalize_t)(void*);
typedef struct { uint64_t id; double counter_value; } rocprofiler_counter_record_t;
typedef struct { const char* name; } rocprofiler_counter_info_v0_t;
typedef struct { uint64_t instance_id; } fake_dimension_instance_t;
typedef struct {
    size_t size;
    size_t dimensions_instances_count;
    fake_dimension_instance_t** dimensions_instances;
} rocprofiler_counter_info_v1_t;
typedef int rocprofiler_agent_version_t;
typedef struct {
    int type;
    rocprofiler_agent_id_t id;
    unsigned domain;
    unsigned location_id;
    unsigned cu_count;
    unsigned num_xcc;
} rocprofiler_agent_v0_t;
typedef void (*rocprofiler_device_counting_agent_cb_t)(
    rocprofiler_context_id_t, rocprofiler_counter_config_id_t);
typedef struct {
    size_t size;
    rocprofiler_status_t (*initialize)(rocprofiler_client_finalize_t, void*);
    void (*finalize)(void*);
    void* data;
} rocprofiler_tool_configure_result_t;
#define ROCPROFILER_STATUS_SUCCESS 0
#define ROCPROFILER_STATUS_ERROR_FINALIZED -1
#define ROCPROFILER_STATUS_ERROR -2
#define ROCPROFILER_AGENT_TYPE_GPU 2
#define ROCPROFILER_AGENT_INFO_VERSION_0 0
#define ROCPROFILER_COUNTER_INFO_VERSION_0 0
#define ROCPROFILER_COUNTER_INFO_VERSION_1 1
#define ROCPROFILER_COUNTER_FLAG_NONE 0
rocprofiler_status_t rocprofiler_get_timestamp(rocprofiler_timestamp_t*);
rocprofiler_status_t rocprofiler_create_context(rocprofiler_context_id_t*);
rocprofiler_status_t rocprofiler_start_context(rocprofiler_context_id_t);
rocprofiler_status_t rocprofiler_stop_context(rocprofiler_context_id_t);
rocprofiler_status_t rocprofiler_query_counter_info(
    rocprofiler_counter_id_t, int, void*);
rocprofiler_status_t rocprofiler_create_counter_config(
    rocprofiler_agent_id_t, rocprofiler_counter_id_t*, size_t,
    rocprofiler_counter_config_id_t*);
rocprofiler_status_t rocprofiler_query_available_agents(
    rocprofiler_agent_version_t,
    rocprofiler_status_t (*)(rocprofiler_agent_version_t, const void**, size_t, void*),
    size_t, void*);
rocprofiler_status_t rocprofiler_iterate_agent_supported_counters(
    rocprofiler_agent_id_t,
    rocprofiler_status_t (*)(rocprofiler_agent_id_t, rocprofiler_counter_id_t*, size_t,
                             void*),
    void*);
rocprofiler_status_t rocprofiler_configure_device_counting_service(
    rocprofiler_context_id_t, rocprofiler_buffer_id_t, rocprofiler_agent_id_t,
    void (*)(rocprofiler_context_id_t, rocprofiler_agent_id_t,
             rocprofiler_device_counting_agent_cb_t, void*),
    void*);
rocprofiler_status_t rocprofiler_sample_device_counting_service(
    rocprofiler_context_id_t, rocprofiler_user_data_t, int,
    rocprofiler_counter_record_t*, size_t*);
#ifdef __cplusplus
}
#endif
#endif
""")
    for name in (
        "agent.h",
        "context.h",
        "counter_config.h",
        "counters.h",
        "device_counting_service.h",
        "fwd.h",
        "registration.h",
        "rocprofiler.h",
    ):
        (include / name).write_text('#include "fake.h"\n')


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


def test_half_overlap_counter_windows_flagged_and_excluded_from_pure_mean():
    """P1-3: a DCS counter window whose bracket straddles the kernel boundary is flagged and
    kept out of the pure in-kernel mean; every window's bracket, SCLK sample instant and
    kernel_overlap_ratio are recorded."""
    from types import SimpleNamespace

    import numpy as np

    from weaveprof.decode import _alignment

    # Kernel window [1000, 2000] on the collector clock; the records' span matches it exactly.
    timeline = SimpleNamespace(warps=np.array([(1000,)], dtype=[("end", "<f8")]))
    dtype = np.dtype([("time", "<i8"), ("sm_active_pct", "<f8"),
                      ("counter_window_begin_ns", "<i8"), ("counter_window_end_ns", "<i8"),
                      ("sclk_sample_ns", "<i8")])
    samples = np.array([
        (1150, 50.0, 1100, 1200, 1190),   # fully inside
        (2000, 90.0, 1900, 2100, 2090),   # straddles the kernel's end: half overlap
        (1350, 70.0, 1300, 1400, 1390),   # fully inside
    ], dtype=dtype)
    aligned, block = _alignment.align_hardware(
        timeline, (1000, 2000), samples, "dcs", resolution="time_series"
    )
    assert block["available"] is True
    assert len(aligned) == 3  # the boundary window still rides along for the figure
    # The pure in-kernel mean excludes the half-overlap window: (50 + 70) / 2, not with 90.
    assert block["curves"]["sm_active_pct"]["mean"] == 60.0
    assert block["boundary_windows_excluded"] == 1
    windows = block["counter_windows"]
    assert len(windows) == 3
    assert [w["boundary_crossing"] for w in windows] == [False, True, False]
    assert [w["kernel_overlap_ratio"] for w in windows] == [1.0, 0.5, 1.0]
    assert windows[1]["counter_window_begin_ns"] == 1900
    assert windows[1]["counter_window_end_ns"] == 2100
    assert windows[1]["sclk_sample_ns"] == 2090


def test_all_boundary_crossing_windows_keep_pure_curves_empty():
    """P1-1 (Astra R4): when EVERY in-window counter window crosses the kernel boundary,
    `boundary_windows_excluded` must agree with the pure in-kernel statistic. `curves` stays
    empty (mean None, never the crossing windows' 50%); the rough crossing-window estimate is
    reported separately in `boundary_inclusive_curves`, and the block stays JSON-safe."""
    import json
    from types import SimpleNamespace

    import numpy as np

    from weaveprof.decode import _alignment

    # Kernel [100_000, 300_000] ns; the records' span matches it exactly (200_000 ns).
    timeline = SimpleNamespace(warps=np.array([(200_000,)], dtype=[("end", "<f8")]))
    dtype = np.dtype([("time", "<i8"), ("mfma_active_pct", "<f8"),
                      ("counter_window_begin_ns", "<i8"), ("counter_window_end_ns", "<i8"),
                      ("sclk_sample_ns", "<i8")])
    samples = np.array([
        (150_000, 20.0, 60_000, 160_000, 150_000),   # straddles the kernel's start: 0.6 overlap
        (250_000, 80.0, 240_000, 340_000, 250_000),  # straddles the kernel's end: 0.6 overlap
    ], dtype=dtype)
    aligned, block = _alignment.align_hardware(
        timeline, (100_000, 300_000), samples, "dcs", resolution="time_series"
    )
    assert block["available"] is True
    assert len(aligned) == 2  # the crossing windows still ride along for the figure
    assert block["boundary_windows_excluded"] == 2
    # The pure in-kernel statistic is empty, never the crossing windows' (20 + 80) / 2.
    assert block["curves"]["mfma_active_pct"]["mean"] is None
    assert block["curves"]["mfma_active_pct"]["peak"] is None
    assert block["boundary_inclusive_curves"]["mfma_active_pct"]["mean"] == pytest.approx(50.0)
    assert block["boundary_note"]
    assert [w["boundary_crossing"] for w in block["counter_windows"]] == [True, True]
    assert [w["kernel_overlap_ratio"] for w in block["counter_windows"]] == [0.6, 0.6]
    json.dumps(block, allow_nan=False)  # no NaN / non-serializable value leaks into summary.json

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
static unsigned fake_dispatch[8] = {};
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
static void* host_dispatch() { return fake_dispatch; }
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
#define __builtin_amdgcn_workgroup_id_x() host_zero()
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


@pytest.fixture(scope="module")
def recorder_program(tmp_path_factory):
    if CXX is None:
        pytest.skip("no offline C++ compiler")
    root = tmp_path_factory.mktemp("recorder-native")
    # Replace only the AMD instruction block with its host cursor equivalent. The actual
    # production full-segment accounting and KernelScope code are compiled and executed.
    marker = 'asm volatile(\n        "v_add_u32_e32'
    source = RECORDER_SOURCE.read_text()
    assert source.count(marker) == 1
    source = source.replace(marker, 'WP_HOST_RECORD_ASM(\n        "v_add_u32_e32')
    (root / "recorder_host.hpp").write_text(source)
    harness = root / "recorder_harness.cpp"
    harness.write_text(_RECORDER_PREFIX + '\n#include "recorder_host.hpp"\n' + _RECORDER_MAIN)
    program = root / "recorder_harness"
    _compile([
        CXX, "-O1", "-std=gnu++17", "-pthread", "-D_GNU_SOURCE", f"-I{root}",
        str(harness), "-o", str(program),
    ])
    return program


def test_hip_recorder_sparse_cu_lost_accounting_and_atomic_launch_ticket(recorder_program):
    output = _run([recorder_program])
    assert int(_fields(output)["MARKER"]) == records.AUX_SPARSE_PHYSICAL
    assert "sparse-cu=marked-distinct" in output
    assert "lost=2 inert=0" in output
    assert "ticket-winners=1" in output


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

_DCS_HARNESS = r"""
// Includes the production tool so its anonymous-namespace state is reachable, and drives
// read_device() round by round with scripted instance sets (no sampling thread needed).
#include "wp_rocm_dcs.cpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

static int g_mode = 0;  // 0: scripted windows, 1: dimension query fails, 2: every device
static size_t g_round = 0;
static uint64_t g_clock = 1000;
static std::vector<std::vector<std::pair<uint64_t, double>>> g_script;

static void script_windows() {
    g_script = {
        {{100, 100.0}, {101, 100.0}},                    // baseline
        {{100, 120.0}, {101, 120.0}},                    // complete: one row
        {{100, 90.0}, {101, 90.0}},                      // cumulative rollback: invalid
        {{100, 130.0}},                                  // missing instance: invalid
        {{100, 140.0}, {100, 140.0}, {101, 140.0}},      // duplicate instance: invalid
        {{100, 200.0}, {101, 200.0}},                    // complete: rebuilt baseline
        {{100, 220.0}, {101, 220.0}},                    // complete: one row
    };
}

extern "C" {
rocprofiler_status_t rocprofiler_get_timestamp(rocprofiler_timestamp_t* ts) {
    *ts = g_clock;
    g_clock += 100000;
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_create_context(rocprofiler_context_id_t* ctx) {
    ctx->handle = 5;
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_start_context(rocprofiler_context_id_t) {
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_stop_context(rocprofiler_context_id_t) {
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_query_counter_info(
    rocprofiler_counter_id_t, int version, void* out) {
    if (version == ROCPROFILER_COUNTER_INFO_VERSION_0) {
        static rocprofiler_counter_info_v0_t v0{"A"};
        *static_cast<rocprofiler_counter_info_v0_t*>(out) = v0;
        return ROCPROFILER_STATUS_SUCCESS;
    }
    if (g_mode == 1) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    static fake_dimension_instance_t i0{100}, i1{101};
    static fake_dimension_instance_t* instances[2] = {&i0, &i1};
    static rocprofiler_counter_info_v1_t v1{sizeof(v1), 2, instances};
    *static_cast<rocprofiler_counter_info_v1_t*>(out) = v1;
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_create_counter_config(
    rocprofiler_agent_id_t, rocprofiler_counter_id_t*, size_t,
    rocprofiler_counter_config_id_t* cfg) {
    cfg->handle = 7;
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_query_available_agents(
    rocprofiler_agent_version_t,
    rocprofiler_status_t (*cb)(rocprofiler_agent_version_t, const void**, size_t, void*),
    size_t, void* user) {
    static rocprofiler_agent_v0_t a{ROCPROFILER_AGENT_TYPE_GPU, rocprofiler_agent_id_t{1},
                                    0, 0xa400u, 80, 4};
    static rocprofiler_agent_v0_t b{ROCPROFILER_AGENT_TYPE_GPU, rocprofiler_agent_id_t{2},
                                    0, 0xc800u, 80, 4};
    const void* agents[2] = {&a, &b};
    return cb(ROCPROFILER_AGENT_INFO_VERSION_0, agents, g_mode == 2 ? 2 : 1, user);
}
rocprofiler_status_t rocprofiler_iterate_agent_supported_counters(
    rocprofiler_agent_id_t,
    rocprofiler_status_t (*cb)(rocprofiler_agent_id_t, rocprofiler_counter_id_t*, size_t, void*),
    void* user) {
    rocprofiler_counter_id_t ids[1] = {rocprofiler_counter_id_t{10}};
    return cb(rocprofiler_agent_id_t{1}, ids, 1, user);
}
rocprofiler_status_t rocprofiler_configure_device_counting_service(
    rocprofiler_context_id_t, rocprofiler_buffer_id_t, rocprofiler_agent_id_t,
    void (*)(rocprofiler_context_id_t, rocprofiler_agent_id_t,
             rocprofiler_device_counting_agent_cb_t, void*),
    void*) {
    return ROCPROFILER_STATUS_SUCCESS;
}
rocprofiler_status_t rocprofiler_sample_device_counting_service(
    rocprofiler_context_id_t, rocprofiler_user_data_t, int,
    rocprofiler_counter_record_t* records, size_t* count) {
    if (g_round >= g_script.size()) return ROCPROFILER_STATUS_ERROR_FINALIZED;
    const auto& round = g_script[g_round++];
    size_t n = 0;
    for (const auto& value : round) {
        records[n].id = value.first;
        records[n].counter_value = value.second;
        ++n;
    }
    *count = n;
    return ROCPROFILER_STATUS_SUCCESS;
}
}

int main(int argc, char** argv) {
    if (argc < 3) return 64;
    g_mode = atoi(argv[2]);
    setenv("WP_DCS_OUT_DIR", argv[1], 1);
    setenv("WP_DCS_COUNTERS", "A", 1);
    setenv("WP_DCS_PCI", g_mode == 2 ? "all" : "0000:a4:00.0", 1);
    // The same state tool_init() derives from the environment, without its sampling thread.
    snprintf(g_out_dir, sizeof(g_out_dir), "%s", argv[1]);
    g_want_all = g_mode == 2;
    if (!g_want_all) g_want_pci = split("0000:a4:00.0", ',');
    if (g_mode == 1) {
        if (configure()) return 10;  // a counter with no queryable dimensions never registers
        puts("DCS nodims=refused");
        return 0;
    }
    script_windows();
    if (!configure()) return 8;
    if (g_devices.size() != (g_mode == 2 ? 2u : 1u)) return 9;
    for (auto& dev : g_devices)
        if (dev.expected != 2) return 9;
    for (auto& dev : g_devices) write_header(dev);  // what sample_loop writes once started
    if (g_mode == 2) {
        for (auto& dev : g_devices) {
            g_round = 0;
            int status = 0;
            if (!read_device(dev, 1000, 1, &status)) return 10;
            if (!read_device(dev, 2000, 2, &status)) return 10;
            fprintf(dev.out, "# end rows=%llu\n", (unsigned long long)dev.rows);
            fclose(dev.out);
            dev.out = nullptr;
            printf("DEVICE %s rows=%llu\n", dev.pci, (unsigned long long)dev.rows);
        }
        puts("DCS multi=2");
        return 0;
    }
    Device& dev = g_devices[0];
    bool ok[7];
    for (int i = 0; i < 7; ++i) {
        int status = 0;
        ok[i] = read_device(dev, 1000 + 1000 * i, i + 1, &status);
        if (!ok[i]) dev.have_previous = false;  // the sampling loop rebuilds the baseline
    }
    if (!(ok[0] && ok[1] && !ok[2] && !ok[3] && !ok[4] && ok[5] && ok[6])) return 10;
    if (dev.rows != 2) return 11;
    fprintf(dev.out, "# end rows=%llu\n", (unsigned long long)dev.rows);
    fclose(dev.out);
    dev.out = nullptr;
    char safe[32];
    snprintf(safe, sizeof(safe), "%s", dev.pci);
    for (char* p = safe; *p; ++p)
        if (*p == ':' || *p == '/') *p = '-';
    printf("OUTPUT %s/dcs_%d_%s.csv\n", argv[1], (int)getpid(), safe);
    puts("DCS expected=2 rows=2 invalid=3");
    return 0;
}
"""


@pytest.fixture(scope="module")
def dcs_program(tmp_path_factory):
    if CXX is None:
        pytest.skip("no offline C++ compiler")
    root = tmp_path_factory.mktemp("dcs-native")
    _make_dcs_headers(root)
    harness = root / "dcs_harness.cpp"
    harness.write_text(_DCS_HARNESS)
    program = root / "dcs_harness"
    _compile([
        CXX, "-O1", "-std=c++17", "-pthread", f"-I{root / 'include'}",
        f"-I{DCS_SOURCE.parent}", str(harness), "-o", str(program),
    ])
    return program


def test_dcs_registers_after_dimensions_and_invalidates_incomplete_windows(dcs_program, tmp_path):
    out = tmp_path / "windows"
    out.mkdir()
    text = _run([dcs_program, out, "0"])
    assert "DCS expected=2 rows=2 invalid=3" in text
    lines = Path(_fields(text)["OUTPUT"]).read_text().splitlines()
    assert any(ln.startswith("# agent pci=0000:a4:00.0 cu=80 xcc=4") for ln in lines)
    rows = [ln.split() for ln in lines if ln.startswith("S ")]
    # Only the two complete, monotonic windows emit a row: the missing, duplicate and
    # rollback rounds invalidate themselves and rebuild the differential baseline (P0-5).
    assert [float(row[5]) for row in rows] == [40.0, 40.0]
    assert lines[-1] == "# end rows=2"


def test_dcs_refuses_a_counter_whose_dimensions_cannot_be_queried(dcs_program, tmp_path):
    out = tmp_path / "nodims"
    out.mkdir()
    assert "DCS nodims=refused" in _run([dcs_program, out, "1"])
    assert list(out.iterdir()) == []


def test_dcs_covers_every_requested_device_with_its_own_isolated_file(dcs_program, tmp_path):
    out = tmp_path / "multi"
    out.mkdir()
    text = _run([dcs_program, out, "2"])
    assert "DCS multi=2" in text
    files = sorted(out.iterdir())
    assert len(files) == 2  # one file per device, never one shared destination (P0-6)
    assert len({p.name.split("_")[1] for p in files}) == 1  # one process, one pid prefix
    # The BDF is filesystem-safe in the name; the real PCI identity stays in the header.
    assert {p.name.split("_", 2)[2] for p in files} == {
        "0000-a4-00.0.csv", "0000-c8-00.0.csv"
    }
    for path in files:
        assert any(
            ln.startswith("# agent pci=0000:") for ln in path.read_text().splitlines()
        )

/* The HIP C core of the run-once helper (UI 1.1, 1.3, 1.5).
 *
 * Same C ABI as wp_runonce.c: a current HIP device; the record buffer at the
 * recorder's fixed device address through the VMM API (reserve, create, map,
 * set access, clear, read back, unmap); waiting for the device; copying an
 * output to the host; profiler range markers.
 *
 * The runtime library is opened when the helper starts, not linked. The file
 * is compiled as C with -D__HIP_PLATFORM_AMD__ -I<hip include>.
 *
 * The 1 GiB span and 1 GiB alignment mirror the CUDA backend: reserve a whole
 * GiB at the fixed address and back only the buffer's own size with memory. */

#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* Must equal WP_BASE in backends/runtimes/hip/wp_recorder_hip.hpp; a test compares the two. */
#define WP_BASE 0x600000000000ULL
#define WP_ALIGN (1ULL << 30)

static char g_error[512];
static void* g_driver;
static int (*g_roctx_resume)(int);
static int (*g_roctx_pause)(int);
static void* g_buffer;   /* reserved fixed address, valid while g_reserved is set */
static size_t g_size;    /* created and, when g_mapped is set, mapped bytes */
static size_t g_span;    /* reserved: g_size rounded up to whole GiB */
static hipMemGenericAllocationHandle_t g_handle;
static int g_reserved;
static int g_created;
static int g_mapped;
static pid_t g_owner_pid;

#define WP_FUNCTIONS(X)                                                                      \
    X(hipInit) X(hipGetErrorName) X(hipGetDevice) X(hipDeviceSynchronize)                    \
    X(hipDeviceGetUuid) X(hipDeviceGetPCIBusId) X(hipMemGetAllocationGranularity)            \
    X(hipMemAddressReserve) X(hipMemAddressFree) X(hipMemCreate) X(hipMemRelease)            \
    X(hipMemMap) X(hipMemUnmap) X(hipMemSetAccess) X(hipMemsetD8) X(hipMemcpyDtoH)           \
    X(hipProfilerStart) X(hipProfilerStop)

#define WP_POINTER(f) static __typeof__(&f) p_##f;
WP_FUNCTIONS(WP_POINTER)

/* Keep a sentence about a failure for wp_error(); returns the code it was given. */
static int fail(hipError_t code, const char* format, ...) {
    const char* name = "";
    if (code != hipSuccess && g_driver) {
        name = p_hipGetErrorName(code);
    }
    va_list args;
    va_start(args, format);
    int n = vsnprintf(g_error, sizeof g_error, format, args);
    va_end(args);
    if (n >= 0 && (size_t)n < sizeof g_error && code != hipSuccess)
        snprintf(g_error + n, sizeof g_error - n, " (%s)", name ? name : "?");
    return code == hipSuccess ? -1 : (int)code;
}

#define WP_CHECK(call, ...)                                       \
    do {                                                          \
        hipError_t wp_r_ = (call);                                \
        if (wp_r_ != hipSuccess) return fail(wp_r_, __VA_ARGS__); \
    } while (0)

const char* wp_error(void) { return g_error; }

unsigned long long wp_base(void) { return WP_BASE; }
unsigned long long wp_mapped_size(void) { return (unsigned long long)g_size; }

/* Open the runtime and say which device is current. */
int wp_open(int* ordinal, char uuid[33], char bus[32]) {
    if (!g_driver) {
        void* driver = dlopen("libamdhip64.so", RTLD_NOW | RTLD_GLOBAL);
        if (!driver) {
            const char* first = dlerror();
            driver = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW | RTLD_GLOBAL);
            if (!driver) {
                return fail(hipSuccess, "cannot open libamdhip64.so: %s",
                            first ? first : "not found");
            }
        }
#define WP_LOAD(f)                                                                       \
        p_##f = (__typeof__(&f))dlsym(driver, #f);                                       \
        if (!p_##f) {                                                                    \
            dlclose(driver);                                                             \
            return fail(hipSuccess, "libamdhip64.so has no %s", #f);                     \
        }
        WP_FUNCTIONS(WP_LOAD)
        g_driver = driver;
    }
    WP_CHECK(p_hipInit(0), "hipInit failed");
    int device = 0;
    WP_CHECK(p_hipGetDevice(&device), "cannot ask which device is current");
    hipUUID id;
    memset(&id, 0, sizeof id);
    WP_CHECK(p_hipDeviceGetUuid(&id, device), "cannot read the device's UUID");
    int ascii_hex = 1;
    for (int i = 0; i < 16; ++i) {
        char c = id.bytes[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
            ascii_hex = 0;
            break;
        }
    }
    if (ascii_hex) {
        /* HIP reports the 16-character hex unique id as ASCII bytes on ROCm. */
        for (int i = 0; i < 16; ++i) {
            char c = id.bytes[i];
            uuid[i] = (c >= 'A' && c <= 'F') ? (char)(c + ('a' - 'A')) : c;
        }
        uuid[16] = '\0';
    } else {
        for (int i = 0; i < 16; ++i) {
            snprintf(uuid + 2 * i, 3, "%02x", (unsigned char)id.bytes[i]);
        }
    }
    WP_CHECK(p_hipDeviceGetPCIBusId(bus, 32, device), "cannot read the device's PCI bus id");
    *ordinal = device;
    return 0;
}

#define WP_OPENED() \
    if (!g_driver) return fail(hipSuccess, "the runtime is not open: wp_open has not succeeded")

static int foreign_mapping_owner(void) {
    return g_owner_pid != 0 && getpid() != g_owner_pid;
}

/* Release every resource that was actually acquired, even when an earlier release
 * fails. `result` is an optional earlier mapping error and is never overwritten. */
static int cleanup_mapping(int result) {
    hipError_t r;
    if (g_mapped) {
        r = p_hipMemUnmap(g_buffer, g_size);
        if (r != hipSuccess && result == 0) result = fail(r, "cannot unmap the record buffer");
    }
    if (g_created) {
        r = p_hipMemRelease(g_handle);
        if (r != hipSuccess && result == 0) result = fail(r, "cannot release the record buffer");
    }
    if (g_reserved) {
        r = p_hipMemAddressFree(g_buffer, g_span);
        if (r != hipSuccess && result == 0)
            result = fail(r, "cannot free the record buffer's address range");
    }
    g_buffer = NULL;
    g_size = 0;
    g_span = 0;
    memset(&g_handle, 0, sizeof g_handle);
    g_reserved = 0;
    g_created = 0;
    g_mapped = 0;
    g_owner_pid = 0;
    return result;
}

/* Wait for the device. An error left by an earlier launch shows up here. */
int wp_sync(void) {
    WP_OPENED();
    WP_CHECK(p_hipDeviceSynchronize(), "the device reported an error");
    return 0;
}

/* Map `bytes` of device memory at the fixed address and clear it. Never
 * anywhere else: the instrumented kernel has the address compiled in. */
int wp_map(unsigned long long bytes) {
    WP_OPENED();
    if (foreign_mapping_owner())
        return fail(hipSuccess, "the record buffer belongs to another process");
    if (g_reserved || g_created || g_mapped)
        return fail(hipSuccess, "the record buffer is already mapped");
    g_owner_pid = getpid();
    int device = 0;
    hipError_t r = p_hipGetDevice(&device);
    if (r != hipSuccess) return cleanup_mapping(fail(r, "no current device"));
    hipMemAllocationProp prop;
    memset(&prop, 0, sizeof prop);
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    size_t granularity = 0;
    r = p_hipMemGetAllocationGranularity(&granularity, &prop,
                                        hipMemAllocationGranularityMinimum);
    if (r != hipSuccess)
        return cleanup_mapping(fail(r, "cannot ask for the allocation granularity"));
    size_t size = (size_t)((bytes + granularity - 1) / granularity * granularity);
    size_t span = (size_t)((size + WP_ALIGN - 1) / WP_ALIGN * WP_ALIGN);
    void* got = NULL;
    r = p_hipMemAddressReserve(&got, span, WP_ALIGN, (void*)WP_BASE, 0);
    if (r != hipSuccess)
        return cleanup_mapping(fail(
            r, "cannot reserve %llu bytes of device addresses for the record buffer",
            (unsigned long long)span));
    g_buffer = got;
    g_span = span;
    g_reserved = 1;
    if (got != (void*)WP_BASE)
        return cleanup_mapping(fail(
            hipErrorInvalidValue,
            "the record buffer must be at device address 0x%llx, but %llu bytes could not be "
            "reserved there (the runtime offered %p): something else in this process "
            "already uses that address range",
            WP_BASE, (unsigned long long)span, got));
    r = p_hipMemCreate(&g_handle, size, &prop, 0);
    if (r != hipSuccess)
        return cleanup_mapping(fail(
            r, "cannot allocate %llu bytes of device memory for the record buffer",
            (unsigned long long)size));
    g_created = 1;
    g_size = size;
    r = p_hipMemMap(g_buffer, g_size, 0, g_handle, 0);
    if (r != hipSuccess) return cleanup_mapping(fail(r, "cannot map the record buffer"));
    g_mapped = 1;
    hipMemAccessDesc access;
    memset(&access, 0, sizeof access);
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    r = p_hipMemSetAccess(g_buffer, g_size, &access, 1);
    if (r != hipSuccess)
        return cleanup_mapping(fail(r, "cannot give access to the record buffer"));
    r = p_hipMemsetD8((hipDeviceptr_t)g_buffer, 0, g_size);
    if (r != hipSuccess) return cleanup_mapping(fail(r, "cannot clear the record buffer"));
    return 0;
}

/* Clear the whole buffer: the recorder counts launches from the last clear. */
int wp_zero(void) {
    if (foreign_mapping_owner())
        return fail(hipSuccess, "the record buffer belongs to another process");
    if (!g_mapped) return fail(hipSuccess, "no record buffer is mapped");
    WP_CHECK(p_hipMemsetD8((hipDeviceptr_t)g_buffer, 0, g_size), "cannot clear the record buffer");
    return 0;
}

int wp_read(void* host, unsigned long long offset, unsigned long long bytes) {
    if (foreign_mapping_owner())
        return fail(hipSuccess, "the record buffer belongs to another process");
    if (!g_mapped || offset + bytes > g_size)
        return fail(hipSuccess, "read outside the record buffer");
    WP_CHECK(p_hipMemcpyDtoH(host, (hipDeviceptr_t)((char*)g_buffer + offset), (size_t)bytes),
             "cannot read the record buffer");
    return 0;
}

/* Copy `bytes` from a device address the program owns (an output) to the host. */
int wp_copy(void* host, unsigned long long device, unsigned long long bytes) {
    WP_OPENED();
    WP_CHECK(p_hipMemcpyDtoH(host, (hipDeviceptr_t)device, (size_t)bytes),
             "cannot copy an output to the host");
    return 0;
}

/* Prefer the ROCTx profiler range control when present (rocprofv3 honors it with
 * --selected-regions); fall back to the runtime markers otherwise. */
static int load_roctx(void) {
    if (!g_roctx_resume || !g_roctx_pause) {
        void* self = dlopen(NULL, RTLD_NOW);
        if (self) {
            g_roctx_resume = (int (*)(int))dlsym(self, "roctxProfilerResume");
            g_roctx_pause = (int (*)(int))dlsym(self, "roctxProfilerPause");
        }
    }
    if (!g_roctx_resume || !g_roctx_pause) {
        void* lib = dlopen("librocprofiler-sdk-roctx.so", RTLD_NOW | RTLD_GLOBAL);
        if (!lib) {
            lib = dlopen("/opt/rocm/lib/librocprofiler-sdk-roctx.so", RTLD_NOW | RTLD_GLOBAL);
        }
        if (lib) {
            g_roctx_resume = (int (*)(int))dlsym(lib, "roctxProfilerResume");
            g_roctx_pause = (int (*)(int))dlsym(lib, "roctxProfilerPause");
        }
    }
    return g_roctx_resume != NULL && g_roctx_pause != NULL;
}

/* Start (1) or stop (0) the profiler range marker. */
int wp_mark(int start) {
    WP_OPENED();
    if (load_roctx()) {
        int rc = start ? g_roctx_resume(0) : g_roctx_pause(0);
        if (rc == 0) return 0;
    }
    if (start) WP_CHECK(p_hipProfilerStart(), "cannot start the profiler range");
    else WP_CHECK(p_hipProfilerStop(), "cannot stop the profiler range");
    return 0;
}

int wp_unmap(void) {
    if (foreign_mapping_owner())
        return fail(hipSuccess, "the record buffer belongs to another process");
    if (!g_reserved && !g_created && !g_mapped) return 0;
    return cleanup_mapping(0);
}

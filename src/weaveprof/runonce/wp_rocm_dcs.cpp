// Periodic device-counter sampling tool for the ROCm profiler SDK (L5, in-kernel layer).
//
// Loaded into the target process through ROCP_TOOL_LIBRARIES beside the collector, it
// samples a fixed set of basic counters with the device counting service and writes one
// line per sampling window. Nothing here is interpolated: every number is the difference
// of two hardware reads, and the timestamps come from rocprofiler_get_timestamp(), the
// same clock the collector's kernel trace is written on.
//
// Environment contract (all optional except WP_DCS_OUT_DIR, which arms the tool):
//
//   WP_DCS_OUT_DIR        directory the per-device series are written into; unset means
//                         the tool stays inert. Each covered device writes its own
//                         dcs_<pid>_<pci>.csv so concurrent processes and multi-GPU runs
//                         never share one fopen(..., "w") destination.
//   WP_DCS_PCI            comma-separated "dddd:bb:dd.f" list of devices to sample, or
//                         "all" for every GPU agent. Default: every GPU agent.
//   WP_DCS_INTERVAL_US    requested window length; the engine derives it from the user's
//                         frequency configuration instead of a hardcoded period.
//   WP_DCS_RETRY_INTERVAL_US  lower-rate retry window used after a failed read.
//   WP_DCS_MAX_ROWS     stop after this many windows per device, default 200000
//   WP_DCS_COUNTERS     comma-separated counter names, default the set below
//   WP_DCS_SYSFS_ROOT   sysfs mount point, default /sys (where the SCLK sensor is read)
//   WP_DCS_DEBUG        when set, one diagnostic line per failure on stderr
//
// Output (text, one header block then one line per window, per device file):
//
//   # wp_dcs 3
//   # agent pci=0000:a4:00.0 cu=80 xcc=4 id=<agent handle>
//   # interval_us 90
//   # counters NAME NAME ...
//   S <seq> <begin_ns> <end_ns> <records> <read_begin_ns> <read_end_ns> <sclk_mhz> <delta> ...
//   # end rows=<n>
//
// The first read only establishes the baseline; the first `S` line is the second read's
// difference from it. `begin_ns`/`end_ns` bracket the window the deltas belong to, and
// both are THIS device's own read timestamps: devices are read one after another, so a
// shared loop timestamp would hide every later card's serial read delay. `read_begin_ns`
// and `read_end_ns` are the bracket of this device's own SDK call (the SCLK read happens
// inside it), and `sclk_mhz` is the real CU working clock sampled synchronously in that
// same window — `nan` when no sensor could be read. Nothing here is filled in afterwards.
// The header's pci is the BDF actually read from the agent, so the reader can bind the
// series to a known device by identity rather than by guesswork.
//
// Integrity of every window: a counter is registered only after its dimension query
// succeeds and its expected instance set is known, no instance id is registered twice,
// every requested counter registers, and every requested PCI is among the configured
// devices. Each round must collect every expected instance exactly once (no missing, no
// duplicate), every value must be finite, and EVERY instance must be >= its own previous
// value: a per-counter sum can hide one instance going backwards ((100,100) -> (10,210)
// still sums upwards), so the comparison is per slot, never per sum. Any violation
// invalidates the whole window — no line is emitted and every instance baseline is
// rebuilt — so a dropped or rolled-back instance can never masquerade as a spike.
//
// Why the shape it has (measured on gfx942, ROCm 7.2):
//   - the context and the counter config must be created in rocprofiler_configure's
//     initializer: creating either from another thread returns CONFIGURATION_LOCKED;
//   - start_context returns HSA_NOT_LOADED until the runtime has initialised, so it is
//     retried from a thread of our own rather than at load time;
//   - a null buffer with a caller-supplied record array is the synchronous path and
//     costs ~40 us per read; attaching a buffer as well makes every read wait ~100 ms;
//   - only basic counters fit: adding the derived FETCH_SIZE/WRITE_SIZE expressions to
//     this set returns EXCEEDS_HW_LIMIT;
//   - the sampling thread is detached and stopped by an atexit handler of our own: a
//     static std::thread is destroyed before the SDK's own atexit handler runs, and its
//     destructor calls std::terminate on a still-joinable thread.

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/device_counting_service.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

const char* const kDefaultCounters =
    "SQ_VALU_MFMA_BUSY_CYCLES,SQ_BUSY_CU_CYCLES,GRBM_GUI_ACTIVE,"
    "TCC_EA0_RDREQ_sum,TCC_EA0_WRREQ_sum,TCC_BUBBLE_sum";

std::atomic<bool> g_stop{false};
std::atomic<bool> g_exited{false};
std::atomic<bool> g_closed{false};
int g_interval_us = 90;
int g_retry_us = 200;
int g_max_rows = 200000;
bool g_debug = false;
char g_sysfs_root[4096] = "/sys";

void note(const char* what, int status) {
    if (g_debug) fprintf(stderr, "[wp_dcs] %s -> %d\n", what, status);
}

uint64_t now_ns() {
    rocprofiler_timestamp_t ts = 0;
    rocprofiler_get_timestamp(&ts);
    return static_cast<uint64_t>(ts);
}

std::vector<std::string> split(const char* text, char sep) {
    std::string s(text ? text : "");
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t cut = s.find(sep, pos);
        if (cut == std::string::npos) cut = s.size();
        if (cut > pos) out.push_back(s.substr(pos, cut - pos));
        pos = cut + 1;
    }
    return out;
}

// One registered counter: its name, id, and the contiguous slot range its expected
// instances occupy in the device's per-round completeness checklist.
struct Counter {
    std::string name;
    rocprofiler_counter_id_t id{};
    size_t slot_begin = 0;
    size_t slot_count = 0;
};

// One sampled device: its own context/config (so a read's records belong to it alone),
// its real BDF, its own output file, and its own per-instance differential baseline.
struct Device {
    rocprofiler_agent_id_t agent{};
    rocprofiler_context_id_t ctx{};
    rocprofiler_counter_config_id_t cfg{};
    unsigned cu = 0;
    unsigned xcc = 0;
    char pci[32] = "unknown";
    std::vector<Counter> counters;
    std::vector<rocprofiler_counter_id_t> ids;
    std::unordered_map<uint64_t, size_t> slot_of;  // instance_id -> slot
    std::vector<size_t> slot_counter;              // slot -> counter index
    size_t expected = 0;
    FILE* out = nullptr;
    // The baseline is per instance, never per counter sum: one instance of a sum can go
    // backwards while another goes further forwards, and the sum would still rise.
    std::vector<double> previous_instance;
    std::vector<double> values;
    std::vector<double> deltas;
    std::vector<unsigned char> seen;
    bool have_previous = false;
    bool bad_registration = false;
    uint64_t previous_t = 0;
    uint64_t rows = 0;
    // The SCLK sensor resolved once at init and read synchronously in every window.
    int sclk_fd = -1;
    int sclk_kind = 0;  // 0: none, 1: hwmon freq1_input (Hz), 2: pp_dpm_sclk level
};

// The counters this run asks for, parsed once from the environment.
const std::vector<std::string>& requested_counters() {
    static const std::vector<std::string> want = split(
        getenv("WP_DCS_COUNTERS") ? getenv("WP_DCS_COUNTERS") : kDefaultCounters, ',');
    return want;
}

// The real CU working clock, read inside the sampling window. `nan` when unreadable:
// an activity-cycle rate is not a clock and is never substituted for one.
//
// pread at offset 0, never a buffered FILE* rewound: sysfs regenerates the attribute on
// every read, while a stream keeps what it first read in its buffer and answers every
// later window with that stale value (measured: a clock that rose 1400 -> 1850 MHz between
// two windows was reported as 1400 in both).
double read_sclk(Device& dev) {
    if (dev.sclk_fd < 0 || dev.sclk_kind == 0) return std::nan("");
    char text[4096];
    const ssize_t got = pread(dev.sclk_fd, text, sizeof(text) - 1, 0);
    if (got <= 0) return std::nan("");
    text[got] = '\0';
    if (dev.sclk_kind == 1) {
        char* end = nullptr;
        double hz = strtod(text, &end);
        if (end == text || !std::isfinite(hz) || hz <= 0.0) return std::nan("");
        return hz / 1e6;
    }
    for (char* line = text; line && *line;) {
        char* next = strchr(line, '\n');
        if (next) *next++ = '\0';
        if (strchr(line, '*')) {
            // "1: 1420Mhz *" — the level the hardware is actually at.
            const char* mhz = strstr(line, "Mhz");
            if (!mhz) mhz = strstr(line, "MHz");
            if (mhz) {
                const char* p = mhz;
                while (p > line && (p[-1] == ' ' || p[-1] == '\t')) --p;
                const char* start = p;
                while (start > line && isdigit(static_cast<unsigned char>(start[-1]))) --start;
                if (start != p) {
                    double value = strtod(std::string(start, p).c_str(), nullptr);
                    if (std::isfinite(value) && value > 0.0) return value;
                }
            }
        }
        line = next;
    }
    return std::nan("");
}

// Resolve and open this device's SCLK source once: hwmon freq1_input labelled sclk, or
// the current pp_dpm_sclk level. A device with neither keeps sclk_kind 0 and writes nan.
void open_sclk(Device& dev) {
    char base[8192], hwmon[8448];
    snprintf(base, sizeof(base), "%s/bus/pci/devices/%s", g_sysfs_root, dev.pci);
    snprintf(hwmon, sizeof(hwmon), "%s/hwmon", base);
    if (DIR* dir = opendir(hwmon)) {
        while (const dirent* entry = readdir(dir)) {
            if (strncmp(entry->d_name, "hwmon", 5) != 0) continue;
            char path[8704];
            snprintf(path, sizeof(path), "%s/%s/freq1_label", hwmon, entry->d_name);
            FILE* label = fopen(path, "r");
            if (!label) continue;
            char text[64] = "";
            if (fgets(text, sizeof(text), label)) text[strcspn(text, "\r\n")] = '\0';
            fclose(label);
            if (strcmp(text, "sclk") != 0) continue;
            snprintf(path, sizeof(path), "%s/%s/freq1_input", hwmon, entry->d_name);
            dev.sclk_fd = open(path, O_RDONLY | O_CLOEXEC);
            if (dev.sclk_fd >= 0) { dev.sclk_kind = 1; closedir(dir); return; }
        }
        closedir(dir);
    }
    char path[8704];
    snprintf(path, sizeof(path), "%s/pp_dpm_sclk", base);
    dev.sclk_fd = open(path, O_RDONLY | O_CLOEXEC);
    if (dev.sclk_fd >= 0) dev.sclk_kind = 2;
}

std::vector<Device> g_devices;
std::vector<std::string> g_want_pci;
bool g_want_all = true;
char g_out_dir[4096] = "";

bool pci_requested(unsigned domain, unsigned location) {
    if (g_want_all) return true;
    char bdf[32];
    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%u", domain, (location >> 8) & 0xffu,
             (location >> 3) & 0x1fu, location & 0x7u);
    for (const auto& want : g_want_pci)
        if (want == bdf) return true;
    return false;
}

// Register counters for one device. A counter joins the set only after its dimension
// query succeeds, so its expected instance set is fixed before any sampling. An instance
// id that is already registered is a duplicate, not a second slot: it would let one
// hardware instance stand in for another, so the whole registration is refused.
rocprofiler_status_t collect_counters(rocprofiler_agent_id_t, rocprofiler_counter_id_t* ids,
                                      size_t count, void* user) {
    auto* dev = static_cast<Device*>(user);
    const std::vector<std::string>& want = requested_counters();
    for (size_t i = 0; i < count; ++i) {
        rocprofiler_counter_info_v0_t info{};
        if (rocprofiler_query_counter_info(ids[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info)
            != ROCPROFILER_STATUS_SUCCESS)
            continue;
        if (!info.name) continue;
        bool asked = false;
        for (const auto& name : want) asked = asked || name == info.name;
        if (!asked) continue;
        rocprofiler_counter_info_v1_t v1{};
        v1.size = sizeof(v1);
        if (rocprofiler_query_counter_info(ids[i], ROCPROFILER_COUNTER_INFO_VERSION_1, &v1)
            != ROCPROFILER_STATUS_SUCCESS)
            continue;  // dimension query failed: do not register this counter
        if (v1.dimensions_instances_count == 0) continue;
        Counter counter;
        counter.name = info.name;
        counter.id = ids[i];
        counter.slot_begin = dev->expected;
        counter.slot_count = v1.dimensions_instances_count;
        for (uint64_t k = 0; k < v1.dimensions_instances_count; ++k) {
            uint64_t instance = v1.dimensions_instances[k]->instance_id;
            if (dev->slot_of.count(instance)) {
                note("duplicate_instance_id", ROCPROFILER_STATUS_ERROR);
                dev->bad_registration = true;
                return ROCPROFILER_STATUS_ERROR;
            }
            dev->slot_of[instance] = dev->expected + static_cast<size_t>(k);
            dev->slot_counter.push_back(dev->counters.size());
        }
        dev->expected += counter.slot_count;
        dev->counters.push_back(std::move(counter));
        dev->ids.push_back(ids[i]);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

void set_config_cb(rocprofiler_context_id_t ctx, rocprofiler_agent_id_t,
                   rocprofiler_device_counting_agent_cb_t set, void* user) {
    auto* dev = static_cast<Device*>(user);
    if (dev->cfg.handle != 0) set(ctx, dev->cfg);
}

rocprofiler_status_t choose_agents(rocprofiler_agent_version_t, const void** agents, size_t count,
                                   void*) {
    for (size_t i = 0; i < count; ++i) {
        const auto* agent = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
        if (agent->type != ROCPROFILER_AGENT_TYPE_GPU) continue;
        if (!pci_requested(agent->domain, agent->location_id)) continue;
        Device dev;
        dev.agent = agent->id;
        dev.cu = agent->cu_count;
        dev.xcc = agent->num_xcc;
        snprintf(dev.pci, sizeof(dev.pci), "%04x:%02x:%02x.%u", agent->domain,
                 (agent->location_id >> 8) & 0xffu, (agent->location_id >> 3) & 0x1fu,
                 agent->location_id & 0x7u);
        g_devices.push_back(std::move(dev));
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

}  // namespace

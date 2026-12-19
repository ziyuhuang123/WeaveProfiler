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
//   WP_DCS_DEBUG        when set, one diagnostic line per failure on stderr
//
// Output (text, one header block then one line per window, per device file):
//
//   # wp_dcs 2
//   # agent pci=0000:a4:00.0 cu=80 xcc=4 id=<agent handle>
//   # interval_us 90
//   # counters NAME NAME ...
//   S <seq> <begin_ns> <end_ns> <records> <delta> <delta> ...
//   # end rows=<n>
//
// The first read only establishes the baseline; the first `S` line is the second read's
// difference from it. `begin_ns`/`end_ns` bracket the window the deltas belong to. The
// header's pci is the BDF actually read from the agent, so the reader can bind the series
// to a known device by identity rather than by guesswork.
//
// Integrity of every window (P0-5): a counter is registered only after its dimension
// query succeeds and its expected instance set is known. Each round must collect every
// expected instance exactly once (no missing, no duplicate); a missing/duplicate instance
// or a cumulative counter that went backwards (curr < prev) invalidates that window — no
// line is emitted and the differential baseline is rebuilt — so a dropped instance can
// never masquerade as a negative or positive spike.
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

#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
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
// its real BDF, and its own output file and differential baseline.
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
    std::vector<double> previous;
    std::vector<double> sums;
    std::vector<unsigned char> seen;
    bool have_previous = false;
    uint64_t previous_t = 0;
    uint64_t rows = 0;
};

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
// query succeeds, so its expected instance set is fixed before any sampling (P0-5).
rocprofiler_status_t collect_counters(rocprofiler_agent_id_t, rocprofiler_counter_id_t* ids,
                                      size_t count, void* user) {
    auto* dev = static_cast<Device*>(user);
    static const std::vector<std::string> want = split(getenv("WP_DCS_COUNTERS")
                                                           ? getenv("WP_DCS_COUNTERS")
                                                           : kDefaultCounters,
                                                       ',');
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

void write_header(Device& dev) {
    fprintf(dev.out, "# wp_dcs 2\n");
    fprintf(dev.out, "# agent pci=%s cu=%u xcc=%u id=%llu\n", dev.pci, dev.cu, dev.xcc,
            (unsigned long long)dev.agent.handle);
    fprintf(dev.out, "# interval_us %d\n", g_interval_us);
    fprintf(dev.out, "# counters");
    for (const auto& counter : dev.counters) fprintf(dev.out, " %s", counter.name.c_str());
    fprintf(dev.out, "\n");
    fflush(dev.out);
}

// Open one isolated output file per device: dcs_<pid>_<pci>.csv under WP_DCS_OUT_DIR.
bool open_output(Device& dev) {
    char safe[32];
    snprintf(safe, sizeof(safe), "%s", dev.pci);
    for (char* p = safe; *p; ++p)
        if (*p == ':' || *p == '/') *p = '-';
    char path[8192];
    snprintf(path, sizeof(path), "%s/dcs_%d_%s.csv", g_out_dir, (int)getpid(), safe);
    dev.out = fopen(path, "w");
    return dev.out != nullptr;
}

bool configure() {
    g_devices.clear();
    rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0, choose_agents,
                                       sizeof(rocprofiler_agent_v0_t), nullptr);
    if (g_devices.empty()) return false;
    for (auto& dev : g_devices) {
        rocprofiler_iterate_agent_supported_counters(dev.agent, collect_counters, &dev);
        if (dev.ids.empty()) return false;  // a requested device with no counters: refuse
        int status = rocprofiler_create_counter_config(dev.agent, dev.ids.data(),
                                                       dev.ids.size(), &dev.cfg);
        note("create_counter_config", status);
        if (status != ROCPROFILER_STATUS_SUCCESS) return false;
        status = rocprofiler_create_context(&dev.ctx);
        note("create_context", status);
        if (status != ROCPROFILER_STATUS_SUCCESS) return false;
        // A null buffer selects the synchronous path: records land in the caller's array.
        status = rocprofiler_configure_device_counting_service(dev.ctx, rocprofiler_buffer_id_t{0},
                                                               dev.agent, set_config_cb, &dev);
        note("configure_device_counting_service", status);
        if (status != ROCPROFILER_STATUS_SUCCESS) return false;
        if (!open_output(dev)) return false;
        dev.previous.assign(dev.counters.size(), 0.0);
        dev.sums.assign(dev.counters.size(), 0.0);
        dev.seen.assign(dev.expected, 0);
    }
    return true;
}

// Read one device's counters for this window. Returns false when the window must be
// invalidated: a missing/duplicate instance or a cumulative counter that went backwards.
// `status_out` receives the SDK status so the caller can stop cleanly on FINALIZED.
bool read_device(Device& dev, uint64_t began, uint64_t seq, int* status_out) {
    std::vector<rocprofiler_counter_record_t> records(dev.expected + 64);
    rocprofiler_user_data_t user{};
    user.value = seq;
    size_t count = records.size();
    int status = rocprofiler_sample_device_counting_service(dev.ctx, user,
                                                            ROCPROFILER_COUNTER_FLAG_NONE,
                                                            records.data(), &count);
    *status_out = status;
    if (status != ROCPROFILER_STATUS_SUCCESS) {
        note("sample_device_counting_service", status);
        return false;
    }
    std::fill(dev.sums.begin(), dev.sums.end(), 0.0);
    std::fill(dev.seen.begin(), dev.seen.end(), 0);
    for (size_t i = 0; i < count; ++i) {
        auto found = dev.slot_of.find(records[i].id);
        if (found == dev.slot_of.end()) continue;
        size_t slot = found->second;
        dev.seen[slot]++;
        dev.sums[dev.slot_counter[slot]] += records[i].counter_value;
    }
    // Every expected instance exactly once: no missing, no duplicate (P0-5).
    for (size_t slot = 0; slot < dev.expected; ++slot)
        if (dev.seen[slot] != 1) return false;
    if (dev.have_previous) {
        for (size_t k = 0; k < dev.counters.size(); ++k)
            if (dev.sums[k] < dev.previous[k]) return false;  // cumulative rollback
        fprintf(dev.out, "S %llu %llu %llu %zu", (unsigned long long)seq,
                (unsigned long long)dev.previous_t, (unsigned long long)began, count);
        for (size_t k = 0; k < dev.counters.size(); ++k)
            fprintf(dev.out, " %.0f", dev.sums[k] - dev.previous[k]);
        fprintf(dev.out, "\n");
        ++dev.rows;
        if ((dev.rows & 0x3ffu) == 0) fflush(dev.out);
    }
    dev.previous = dev.sums;
    dev.previous_t = began;
    dev.have_previous = true;
    return true;
}

void sample_loop() {
    // The runtime is not up when the tool is loaded: retry until every context can start.
    bool started = false;
    bool finalized = false;
    for (int attempt = 0; attempt < 300000 && !g_stop.load() && !finalized; ++attempt) {
        bool all = true;
        for (auto& dev : g_devices) {
            int status = rocprofiler_start_context(dev.ctx);
            if (status != ROCPROFILER_STATUS_SUCCESS) {
                if (attempt == 0) note("start_context", status);
                if (status == ROCPROFILER_STATUS_ERROR_FINALIZED) { finalized = true; all = false; break; }
                rocprofiler_stop_context(dev.ctx);
                all = false;
            }
        }
        if (all) { started = true; break; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (!started) { g_exited.store(true); return; }
    for (auto& dev : g_devices) write_header(dev);
    uint64_t rows = 0;
    uint64_t next_t = now_ns();
    int failures = 0;
    while (!g_stop.load() && rows < static_cast<uint64_t>(g_max_rows) && failures < 5) {
        uint64_t now = now_ns();
        if (next_t > now)
            std::this_thread::sleep_for(std::chrono::nanoseconds(next_t - now));
        const uint64_t began = now_ns();
        bool all_ok = true;
        bool finalized = false;
        for (auto& dev : g_devices) {
            if (dev.rows >= static_cast<uint64_t>(g_max_rows)) continue;
            // An invalid window rebuilds the baseline rather than emitting a spike; a
            // FINALIZED context means the runtime is gone, so stop sampling cleanly.
            int status = ROCPROFILER_STATUS_SUCCESS;
            if (!read_device(dev, began, dev.rows + 1, &status)) {
                dev.have_previous = false;
                all_ok = false;
                if (status == ROCPROFILER_STATUS_ERROR_FINALIZED) finalized = true;
            }
        }
        if (finalized) break;
        if (!all_ok) {
            ++failures;
            std::this_thread::sleep_for(std::chrono::microseconds(g_retry_us));
            next_t = now_ns();
            continue;
        }
        failures = 0;
        ++rows;
        next_t = began + static_cast<uint64_t>(g_interval_us) * 1000u;
    }
    for (auto& dev : g_devices) {
        if (dev.out) {
            fprintf(dev.out, "# end rows=%llu\n", (unsigned long long)dev.rows);
            fflush(dev.out);
        }
    }
    g_exited.store(true);
}

void* sample_thread(void*) {
    sample_loop();
    g_exited.store(true);
    return nullptr;
}

// Runs before the SDK's own atexit handler (registered earlier, so called later).
void shutdown() {
    if (g_closed.exchange(true)) return;
    g_stop.store(true);
    for (int i = 0; i < 20000 && !g_exited.load(); ++i) usleep(100);
    for (auto& dev : g_devices) {
        if (dev.ctx.handle) rocprofiler_stop_context(dev.ctx);
        if (dev.out) {
            fflush(dev.out);
            if (g_exited.load()) { fclose(dev.out); dev.out = nullptr; }
        }
    }
}

int tool_init(rocprofiler_client_finalize_t, void*) {
    const char* dir = getenv("WP_DCS_OUT_DIR");
    if (!dir || !*dir) return 0;
    snprintf(g_out_dir, sizeof(g_out_dir), "%s", dir);
    g_debug = getenv("WP_DCS_DEBUG") != nullptr;
    if (const char* e = getenv("WP_DCS_INTERVAL_US")) g_interval_us = atoi(e);
    if (const char* e = getenv("WP_DCS_RETRY_INTERVAL_US")) g_retry_us = atoi(e);
    if (const char* e = getenv("WP_DCS_MAX_ROWS")) g_max_rows = atoi(e);
    if (g_interval_us < 1) g_interval_us = 1;
    if (g_retry_us < 1) g_retry_us = g_interval_us;
    if (g_max_rows < 1) g_max_rows = 1;
    const char* pci = getenv("WP_DCS_PCI");
    if (pci && *pci && strcmp(pci, "all") != 0) {
        g_want_all = false;
        g_want_pci = split(pci, ',');
    }
    if (!configure()) return 0;
    pthread_t thread{};
    if (pthread_create(&thread, nullptr, sample_thread, nullptr) == 0) pthread_detach(thread);
    atexit(shutdown);
    return 0;
}

void tool_fini(void*) { shutdown(); }

}  // namespace

extern "C" rocprofiler_tool_configure_result_t* rocprofiler_configure(
    uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client) {
    static rocprofiler_tool_configure_result_t result{
        sizeof(rocprofiler_tool_configure_result_t), tool_init, tool_fini, nullptr};
    if (client) client->name = "weaveprof_dcs";
    return &result;
}

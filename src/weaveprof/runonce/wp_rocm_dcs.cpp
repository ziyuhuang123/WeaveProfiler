// Periodic device-counter sampling tool for the ROCm profiler SDK (L5, in-kernel layer).
//
// Loaded into the target process through ROCP_TOOL_LIBRARIES beside the collector, it
// samples a fixed set of basic counters with the device counting service and writes one
// line per sampling window. Nothing here is interpolated: every number is the difference
// of two hardware reads, and the timestamps come from rocprofiler_get_timestamp(), the
// same clock the collector's kernel trace is written on.
//
// Environment contract (all optional except WP_DCS_OUT, which arms the tool):
//
//   WP_DCS_OUT          file the series is written to; unset means the tool stays inert
//   WP_DCS_PCI          "dddd:bb:dd.f" of the device to sample; default: first GPU agent
//   WP_DCS_INTERVAL_US  requested window length, default 50 (the read itself costs ~40)
//   WP_DCS_MAX_ROWS     stop after this many windows, default 200000
//   WP_DCS_COUNTERS     comma-separated counter names, default the set below
//   WP_DCS_DEBUG        when set, one diagnostic line per failure on stderr
//
// Output (text, one header block then one line per window):
//
//   # wp_dcs 1
//   # agent pci=0000:a4:00.0 cu=80 xcc=4
//   # interval_us 50
//   # counters NAME NAME ...
//   S <seq> <begin_ns> <end_ns> <records> <delta> <delta> ...
//   # end rows=<n>
//
// The first read only establishes the baseline; the first `S` line is the second read's
// difference from it. `begin_ns`/`end_ns` bracket the window the deltas belong to.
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
rocprofiler_context_id_t g_ctx{};
rocprofiler_counter_config_id_t g_cfg{};
std::vector<std::string> g_names;
std::vector<rocprofiler_counter_id_t> g_ids;
std::unordered_map<uint64_t, size_t> g_instance;
size_t g_expected = 0;
int g_interval_us = 50;
int g_max_rows = 200000;
bool g_debug = false;
unsigned g_want_location = 0;
unsigned g_want_domain = 0;
bool g_want_pci = false;
FILE* g_out = nullptr;
char g_pci[32] = "unknown";
unsigned g_cu = 0;
unsigned g_xcc = 0;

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

// "0000:a4:00.0" -> domain 0, location 0xa400 (bus << 8 | device << 3 | function).
void parse_pci(const char* text) {
    unsigned domain = 0, bus = 0, dev = 0, func = 0;
    if (!text) return;
    if (sscanf(text, "%x:%x:%x.%u", &domain, &bus, &dev, &func) != 4) return;
    g_want_domain = domain;
    g_want_location = (bus << 8) | (dev << 3) | func;
    g_want_pci = true;
}

rocprofiler_status_t collect_counters(rocprofiler_agent_id_t, rocprofiler_counter_id_t* ids,
                                      size_t count, void*) {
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
        g_names.emplace_back(info.name);
        g_ids.push_back(ids[i]);
        rocprofiler_counter_info_v1_t v1{};
        v1.size = sizeof(v1);
        if (rocprofiler_query_counter_info(ids[i], ROCPROFILER_COUNTER_INFO_VERSION_1, &v1)
            != ROCPROFILER_STATUS_SUCCESS)
            continue;
        g_expected += v1.dimensions_instances_count;
        for (uint64_t k = 0; k < v1.dimensions_instances_count; ++k)
            g_instance[v1.dimensions_instances[k]->instance_id] = g_ids.size() - 1;
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

struct Pick {
    rocprofiler_agent_id_t id{};
    bool found = false;
    bool any_gpu = false;
};

rocprofiler_status_t choose_agent(rocprofiler_agent_version_t, const void** agents, size_t count,
                                  void* user) {
    auto* pick = static_cast<Pick*>(user);
    for (size_t i = 0; i < count; ++i) {
        const auto* agent = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
        if (agent->type != ROCPROFILER_AGENT_TYPE_GPU) continue;
        bool match = g_want_pci ? (agent->domain == g_want_domain
                                   && agent->location_id == g_want_location)
                                : !pick->any_gpu;
        if (!match) continue;
        pick->id = agent->id;
        pick->found = true;
        pick->any_gpu = true;
        g_cu = agent->cu_count;
        g_xcc = agent->num_xcc;
        snprintf(g_pci, sizeof(g_pci), "%04x:%02x:%02x.%u", agent->domain,
                 (agent->location_id >> 8) & 0xffu, (agent->location_id >> 3) & 0x1fu,
                 agent->location_id & 0x7u);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

void set_config(rocprofiler_context_id_t ctx, rocprofiler_agent_id_t,
                rocprofiler_device_counting_agent_cb_t set, void*) {
    if (g_cfg.handle != 0) set(ctx, g_cfg);
}

bool configure() {
    Pick pick{};
    rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0, choose_agent,
                                       sizeof(rocprofiler_agent_v0_t), &pick);
    if (!pick.found) return false;
    rocprofiler_iterate_agent_supported_counters(pick.id, collect_counters, nullptr);
    if (g_ids.empty()) return false;
    int status = rocprofiler_create_counter_config(pick.id, g_ids.data(), g_ids.size(), &g_cfg);
    note("create_counter_config", status);
    if (status != ROCPROFILER_STATUS_SUCCESS) return false;
    // A null buffer selects the synchronous path: records land in the caller's array.
    status = rocprofiler_configure_device_counting_service(g_ctx, rocprofiler_buffer_id_t{0},
                                                           pick.id, set_config, nullptr);
    note("configure_device_counting_service", status);
    return status == ROCPROFILER_STATUS_SUCCESS;
}

void write_header() {
    fprintf(g_out, "# wp_dcs 1\n");
    fprintf(g_out, "# agent pci=%s cu=%u xcc=%u\n", g_pci, g_cu, g_xcc);
    fprintf(g_out, "# interval_us %d\n", g_interval_us);
    fprintf(g_out, "# counters");
    for (const auto& name : g_names) fprintf(g_out, " %s", name.c_str());
    fprintf(g_out, "\n");
    fflush(g_out);
}

void sample_loop() {
    // The runtime is not up when the tool is loaded: retry until the context can start.
    bool started = false;
    for (int attempt = 0; attempt < 300000 && !g_stop.load(); ++attempt) {
        int status = rocprofiler_start_context(g_ctx);
        if (status == ROCPROFILER_STATUS_SUCCESS) { started = true; break; }
        if (attempt == 0) note("start_context", status);
        if (status == ROCPROFILER_STATUS_ERROR_FINALIZED) break;
        rocprofiler_stop_context(g_ctx);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (!started) { g_exited.store(true); return; }
    write_header();
    std::vector<rocprofiler_counter_record_t> records(g_expected + 64);
    std::vector<double> previous(g_names.size(), 0.0);
    bool have_previous = false;
    uint64_t previous_t = 0;
    uint64_t rows = 0;
    uint64_t next_t = now_ns();
    int failures = 0;
    while (!g_stop.load() && rows < static_cast<uint64_t>(g_max_rows) && failures < 5) {
        uint64_t now = now_ns();
        if (next_t > now)
            std::this_thread::sleep_for(std::chrono::nanoseconds(next_t - now));
        const uint64_t began = now_ns();
        rocprofiler_user_data_t user{};
        user.value = rows + 1;
        size_t count = records.size();
        int status = rocprofiler_sample_device_counting_service(
            g_ctx, user, ROCPROFILER_COUNTER_FLAG_NONE, records.data(), &count);
        if (status != ROCPROFILER_STATUS_SUCCESS) {
            note("sample_device_counting_service", status);
            if (status == ROCPROFILER_STATUS_ERROR_FINALIZED) break;
            ++failures;
            std::this_thread::sleep_for(std::chrono::microseconds(g_interval_us));
            next_t = now_ns();
            continue;
        }
        failures = 0;
        std::vector<double> sum(g_names.size(), 0.0);
        for (size_t i = 0; i < count; ++i) {
            auto found = g_instance.find(records[i].id);
            if (found != g_instance.end()) sum[found->second] += records[i].counter_value;
        }
        if (have_previous) {
            fprintf(g_out, "S %llu %llu %llu %zu", (unsigned long long)(rows + 1),
                    (unsigned long long)previous_t, (unsigned long long)began, count);
            for (size_t k = 0; k < g_names.size(); ++k)
                fprintf(g_out, " %.0f", sum[k] - previous[k]);
            fprintf(g_out, "\n");
            ++rows;
            if ((rows & 0x3ffu) == 0) fflush(g_out);
        }
        previous = sum;
        previous_t = began;
        have_previous = true;
        next_t = began + static_cast<uint64_t>(g_interval_us) * 1000u;
    }
    fprintf(g_out, "# end rows=%llu\n", (unsigned long long)rows);
    fflush(g_out);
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
    if (g_ctx.handle) rocprofiler_stop_context(g_ctx);
    if (g_out) {
        fflush(g_out);
        if (g_exited.load()) { fclose(g_out); g_out = nullptr; }
    }
}

int tool_init(rocprofiler_client_finalize_t, void*) {
    const char* out = getenv("WP_DCS_OUT");
    if (!out || !*out) return 0;
    g_debug = getenv("WP_DCS_DEBUG") != nullptr;
    if (const char* e = getenv("WP_DCS_INTERVAL_US")) g_interval_us = atoi(e);
    if (const char* e = getenv("WP_DCS_MAX_ROWS")) g_max_rows = atoi(e);
    if (g_interval_us < 1) g_interval_us = 1;
    if (g_max_rows < 1) g_max_rows = 1;
    parse_pci(getenv("WP_DCS_PCI"));
    g_out = fopen(out, "w");
    if (!g_out) return 0;
    int status = rocprofiler_create_context(&g_ctx);
    note("create_context", status);
    if (status != ROCPROFILER_STATUS_SUCCESS) { fclose(g_out); g_out = nullptr; return 0; }
    if (!configure()) { fclose(g_out); g_out = nullptr; return 0; }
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

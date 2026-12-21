// WeaveProfiler NVBit SASS runtime recorder (L5 in-kernel), writing the layout of
// engine/formats/records.py at WP_BASE: one segment per warp, record 0 its header
// {state, count, launches, lost}, then ten info words {grid xyz, block xyz, dynamic shared,
// launch flags, 64-bit launch-owner token}. The host half owns every identity decision and
// verifies it BEFORE enabling; the device half obeys the host's token or refuses to write.
#include <cstdint>
#define WP_BASE 0x600000000000ULL
#define WP_STATE_OPEN 1u
#define WP_STATE_CLOSED 2u
#define WP_FLAG_UNWRAPPED 4u
#define WP_FLAG_STALE 8u
#define WP_FLAGS_ (WP_FLAG_UNWRAPPED | WP_FLAG_STALE)
#define WP_TAG_OPEN 0x40000000u
#define WP_TAG_CLOSE 0x08000000u
#define WP_TAG_CLOCK 0x10000000u
#define WP_INFO_FLAGS_ 7u
#define WP_INFO_OWNER_ 8u
#define WP_INFO_WORDS_ 10u
#define WP_FLAG_MIXED_LAUNCH 1u
#define WP_FLAG_OVERFLOW 2u
#define WP_SAT 0xffffffffu

#ifdef WP_NVBIT_DEVICE
__device__ __forceinline__ uint32_t wp_shift(uint32_t cfg) { return (cfg & 1u) ? 4u : (((cfg >> 1) & 31u) + 4u); }
__device__ __forceinline__ uint32_t* wp_hdr(uint64_t seg, uint32_t cfg) { return reinterpret_cast<uint32_t*>(WP_BASE + (seg << wp_shift(cfg))); }
__device__ __forceinline__ uint32_t* wp_info(uint32_t n_seg, uint32_t cfg) { return wp_hdr(n_seg, cfg); }
__device__ __forceinline__ uint32_t wp_lane() { uint32_t l; asm("mov.u32 %0, %%laneid;" : "=r"(l)); return l; }
// Saturating add with a persistent overflow flag: a wrapped counter reads as a small one.
__device__ __forceinline__ void wp_sat_add(uint32_t* p, uint32_t n, uint32_t* flags) {
    for (uint32_t old = *p; old != WP_SAT;) {
        uint32_t want = (old > WP_SAT - n) ? WP_SAT : old + n, prev = atomicCAS(p, old, want);
        if (prev == old) { if (want == WP_SAT) atomicOr(flags, WP_FLAG_OVERFLOW); return; } old = prev;
    }
    atomicOr(flags, WP_FLAG_OVERFLOW);
}
// Indices are computed in 64 bits: a grid past 2**32 warps flags overflow, never wraps.
__device__ __forceinline__ uint64_t wp_seg(uint32_t cfg) {
    const uint32_t tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const uint64_t cta = blockIdx.x + (uint64_t)gridDim.x * (blockIdx.y + (uint64_t)gridDim.y * blockIdx.z);
    const uint32_t w = (cfg & 1u) ? ((blockDim.x * blockDim.y * blockDim.z + 31u) >> 5) : ((cfg >> 6) & 127u);
    return (uint64_t)cta * (uint64_t)w + (uint64_t)(tid >> 5);
}
// An anchor is TWO records (32 bytes): the wall-clock/SM pair and its cycle pair.
__device__ __forceinline__ void wp_anchor(uint64_t cur, uint32_t tag, uint32_t n_seg, uint32_t cfg) {
    const uint64_t off = 16ull * cur;
    if (off + 32ull > ((uint64_t)n_seg << wp_shift(cfg))) return;
    uint32_t* r = reinterpret_cast<uint32_t*>(WP_BASE + off);
    uint64_t wall, cyc; uint32_t sm;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(wall)); asm volatile("mov.u64 %0, %%clock64;" : "=l"(cyc)); asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    r[0] = (uint32_t)wall; r[1] = (uint32_t)(wall >> 32); r[2] = tag; r[3] = sm;
    r[4] = (uint32_t)cyc; r[5] = (uint32_t)(cyc >> 32); r[6] = WP_TAG_CLOCK; r[7] = 0u;
}
// Buffer-wide admission: a wave of another launch flags the buffer, never splices two.
__device__ __forceinline__ bool wp_claim(uint32_t n_seg, uint32_t cfg, uint64_t token) {
    uint32_t* info = wp_info(n_seg, cfg); uint64_t* owner = reinterpret_cast<uint64_t*>(info + WP_INFO_OWNER_);
    uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)owner, 0ull, (unsigned long long)token);
    if (prev == 0ull || prev == token) return true;
    atomicOr(info + WP_INFO_FLAGS_, WP_FLAG_MIXED_LAUNCH); return false;
}
// A probe or close of a launch that does not own the buffer: refuse it, and flag the overlap.
__device__ __forceinline__ bool wp_owned(uint32_t* h, uint32_t n_seg, uint32_t cfg, uint64_t token) {
    uint32_t* info = wp_info(n_seg, cfg);
    const uint64_t owner = (uint64_t)atomicAdd((unsigned long long*)(info + WP_INFO_OWNER_), 0ull);
    if (token == 0ull) {
        if ((h[0] & WP_STATE_OPEN) != 0u && owner != 0ull) atomicOr(info + WP_INFO_FLAGS_, WP_FLAG_MIXED_LAUNCH); return false;
    }
    if (owner != token) { atomicOr(info + WP_INFO_FLAGS_, WP_FLAG_MIXED_LAUNCH); return false; }
    return true;
}
// A warp the host mapped no segment for: flag the capacity overflow once, never write.
__device__ __forceinline__ bool wp_seg_ok(uint64_t seg, uint32_t n_seg, uint32_t cfg) {
    if (seg >= (uint64_t)n_seg) { atomicOr(wp_info(n_seg, cfg) + WP_INFO_FLAGS_, WP_FLAG_OVERFLOW); return false; }
    return true;
}
// The lowest lane still executing records: under a predicated EXIT lane 0 may leave first.
extern "C" __device__ __noinline__ void wp_sass_open(uint64_t token, uint32_t n_seg, uint32_t cfg) {
    if (wp_lane() != (uint32_t)(__ffs((int)__activemask()) - 1)) return;
    const uint64_t seg = wp_seg(cfg); if (!wp_seg_ok(seg, n_seg, cfg)) return;
    uint32_t* info = wp_info(n_seg, cfg); uint32_t* h = wp_hdr(seg, cfg);
    wp_sat_add(h + 2, 1u, info + WP_INFO_FLAGS_);
    if (token == 0ull || !wp_claim(n_seg, cfg, token)) return;
    const uint32_t w = (blockDim.x * blockDim.y * blockDim.z + 31u) >> 5;
    if (!(cfg & 1u) && (w != ((cfg >> 6) & 127u) || (uint64_t)gridDim.x * gridDim.y * gridDim.z * w > n_seg)) {
        atomicOr(info + WP_INFO_FLAGS_, WP_FLAG_OVERFLOW); return;
    }
    if ((h[0] & WP_STATE_OPEN) != 0u) { h[0] |= WP_FLAG_UNWRAPPED; return; }
    if (seg == 0u) {
        uint32_t dyn = 0u; asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
        info[0] = gridDim.x; info[1] = gridDim.y; info[2] = gridDim.z; info[3] = blockDim.x; info[4] = blockDim.y; info[5] = blockDim.z; info[6] = dyn;
    }
    const uint32_t co = cfg & 1u, log2 = (cfg >> 1) & 31u; h[3] = 0u;
    if (!co) wp_anchor(((uint64_t)seg << log2) | 1u, WP_TAG_OPEN, n_seg, cfg);
    h[1] = 3u; h[0] = WP_STATE_OPEN | (h[0] & WP_FLAGS_);
}
// A guarded site elects the lowest lane whose predicate HOLDS, not the lowest active lane:
// lane 0 may be the one the guard excludes. The ballot precedes every return, so its mask
// is the whole warp.
extern "C" __device__ __noinline__ void wp_sass_probe(int pred, uint32_t tag, uint64_t token, uint32_t n_seg, uint32_t cfg) {
    uint32_t active = __activemask(); uint32_t lanes = __ballot_sync(active, pred != 0);
    if (!lanes || wp_lane() != (uint32_t)(__ffs((int)lanes) - 1)) return;
    const uint64_t seg = wp_seg(cfg); if (!wp_seg_ok(seg, n_seg, cfg)) return;
    uint32_t* info = wp_info(n_seg, cfg); uint32_t* h = wp_hdr(seg, cfg);
    if (!wp_owned(h, n_seg, cfg, token) || (h[0] & (WP_STATE_OPEN | WP_FLAG_UNWRAPPED)) != WP_STATE_OPEN) return;
    const uint32_t idx = h[1], co = cfg & 1u, log2 = (cfg >> 1) & 31u;
    if (co) { wp_sat_add(h + 1, 1u, info + WP_INFO_FLAGS_); return; }
    if (idx + 1u >= (1u << log2) || ((idx + 1u) & ((1u << log2) - 1u)) == 0u || 16ull * (((uint64_t)seg << log2) | idx) + 16ull > ((uint64_t)n_seg << wp_shift(cfg))) {
        wp_sat_add(h + 3, 1u, info + WP_INFO_FLAGS_); return;
    }
    uint64_t cyc; asm volatile("mov.u64 %0, %%clock64;" : "=l"(cyc));
    uint32_t* r = reinterpret_cast<uint32_t*>(WP_BASE + 16ull * (((uint64_t)seg << log2) | idx));
    r[0] = (uint32_t)cyc; r[1] = (uint32_t)(cyc >> 32); r[2] = tag; r[3] = 0u;
    wp_sat_add(h + 1, 1u, info + WP_INFO_FLAGS_);
}
// A partial predicated EXIT leaves lanes alive: closing the warp here would drop their later
// probes. Only the last surviving batch closes; a segment left open is refused, not truncated.
extern "C" __device__ __noinline__ void wp_sass_close(uint64_t token, int pred, uint32_t n_seg, uint32_t cfg) {
    uint32_t active = __activemask(); uint32_t lanes = __ballot_sync(active, pred != 0);
    if (!lanes || lanes != active || wp_lane() != (uint32_t)(__ffs((int)lanes) - 1)) return;
    const uint64_t seg = wp_seg(cfg); if (!wp_seg_ok(seg, n_seg, cfg)) return;
    uint32_t* info = wp_info(n_seg, cfg); uint32_t* h = wp_hdr(seg, cfg);
    if (!wp_owned(h, n_seg, cfg, token) || (h[0] & (WP_STATE_OPEN | WP_FLAG_UNWRAPPED)) != WP_STATE_OPEN) return;
    const uint32_t idx = h[1], co = cfg & 1u, log2 = (cfg >> 1) & 31u;
    if (co) wp_sat_add(h + 1, 2u, info + WP_INFO_FLAGS_);
    else if (idx + 2u <= ((1u << log2) - 1u)) {
        wp_anchor(((uint64_t)seg << log2) | idx, WP_TAG_CLOSE, n_seg, cfg);
        wp_sat_add(h + 1, 2u, info + WP_INFO_FLAGS_);
    } else wp_sat_add(h + 3, 2u, info + WP_INFO_FLAGS_);
    h[0] = WP_STATE_CLOSED | (h[0] & WP_FLAGS_);
}
#else  // host half
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>
#include "nvbit.h"
#include "nvbit_tool.h"
namespace {
struct SiteRule { std::string func; uint32_t pc; int after; uint32_t tag; int guarded; };
std::mutex g_mu;
std::vector<SiteRule> g_rules;
std::string g_func, g_plan_digest, g_func_digest, g_run_id, g_alloc, g_runtime, g_tool_sha;
size_t g_n_ins = 0;
uint32_t g_first_pc = 0, g_last_pc = 0, g_nseg = 0, g_launch = 0, g_cfg = 0;
int g_sm = 0;
bool g_valid = false;
std::map<std::pair<CUcontext, CUfunction>, uint64_t> g_ord;
std::map<CUcontext, std::set<CUfunction>> g_done;
uint64_t g_seq = 0;
uint32_t shift_of(uint32_t cfg) { return (cfg & 1u) ? 4u : (((cfg >> 1) & 31u) + 4u); }
uint64_t need_bytes() { return ((uint64_t)g_nseg << shift_of(g_cfg)) + 4ull * WP_INFO_WORDS_; }
std::string env(const char* n) { const char* v = std::getenv(n); return v ? v : ""; }
std::string trim(const char* s) {
    std::string t(s ? s : ""); size_t a = t.find_first_not_of(" \t\r\n");
    return a == t.npos ? "" : t.substr(a, t.find_last_not_of(" \t\r\n") - a + 1);
}
std::string json_str(const std::string& s) {
    std::string o = "\""; for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if ((unsigned char)c >= 0x20) o += c; }
    return o + "\"";
}
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint64_t n = 0; unsigned char buf[64]; size_t used = 0;
    static uint32_t ror(uint32_t x, int k) { return (x >> k) | (x << (32 - k)); }
    void block(const unsigned char* p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64], v[8]; std::memcpy(v, h, sizeof v);
        for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4*i]<<24 | (uint32_t)p[4*i+1]<<16 | (uint32_t)p[4*i+2]<<8 | (uint32_t)p[4*i+3];
        for (int i = 16; i < 64; ++i) { uint32_t a = w[i-15], b = w[i-2]; w[i] = w[i-16] + (ror(a,7)^ror(a,18)^(a>>3)) + w[i-7] + (ror(b,17)^ror(b,19)^(b>>10)); }
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = v[7] + (ror(v[4],6)^ror(v[4],11)^ror(v[4],25)) + ((v[4]&v[5])^(~v[4]&v[6])) + k[i] + w[i];
            uint32_t t2 = (ror(v[0],2)^ror(v[0],13)^ror(v[0],22)) + ((v[0]&v[1])^(v[0]&v[2])^(v[1]&v[2]));
            v[7]=v[6]; v[6]=v[5]; v[5]=v[4]; v[4]=v[3]+t1; v[3]=v[2]; v[2]=v[1]; v[1]=v[0]; v[0]=t1+t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    void update(const std::string& s) { n += s.size(); for (char c : s) { buf[used++] = (unsigned char)c; if (used == 64) { block(buf); used = 0; } } }
    std::string hex() {
        uint64_t bits = n * 8; std::string pad = "\x80", out;
        while ((n + pad.size()) % 64 != 56) pad += '\0';
        for (int i = 7; i >= 0; --i) pad += (char)((bits >> (8*i)) & 0xff);
        update(pad); const char* d = "0123456789abcdef";
        for (int i = 0; i < 8; ++i) for (int j = 3; j >= 0; --j) { unsigned b = (h[i] >> (8*j)) & 0xffu; out += d[b >> 4]; out += d[b & 15]; }
        return out;
    }
};
long long branch_target(Instr* ins) {
    std::string mn = ins->getOpcodeShort(), sass = ins->getSass(); size_t at = sass.find("0x");
    if ((mn != "BRA" && mn != "JMP") || at == std::string::npos) return -1;
    return (long long)strtoll(sass.c_str() + at, nullptr, 16);
}
// Operand text both digests hash: the predicate is its own field, braces/semicolon go, one
// space between tokens, none after a comma, hex immediates without leading zeros (P0-3).
std::string canon_text(const char* sass) {
    std::string t = trim(sass), o;
    if (!t.empty() && t[0] == '@') { size_t sp = t.find_first_of(" \t"); t = sp == t.npos ? "" : trim(t.c_str() + sp); }
    for (char c : t) { if (c == '{' || c == '}' || c == ';') continue; if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { if (!o.empty() && o.back() != ' ') o += ' '; } else o += c; }
    o = std::regex_replace(o, std::regex(",\\s+"), ",");
    return trim(std::regex_replace(o, std::regex("0[xX]0*([0-9a-fA-F]+)"), "0x$1").c_str());
}
// Canonical text: pc, full opcode, predicate, target and EVERY operand. A changed register
// operand or a flipped predicate changes the digest even at the same count and PCs (P0-3).
std::string digest_of(const std::vector<Instr*>& v) {
    Sha256 d;
    for (Instr* ins : v) {
        std::string pred; if (ins->hasPred()) {
            pred = std::string(ins->isPredNeg() ? "@!" : "@") + (ins->isPredUniform() ? "U" : "");
            pred += (ins->getPredNum() == 7 ? "PT" : "P" + std::to_string(ins->getPredNum()));
        }
        long long t = branch_target(ins); std::ostringstream os;
        os << std::hex << ins->getOffset() << "\t" << trim(ins->getOpcode()) << "\t" << pred << "\t";
        if (t < 0) os << "-"; else os << std::hex << t;
        d.update(os.str() + "\t" + canon_text(ins->getSass()) + "\n");
    }
    return d.hex();
}
std::string uuid_of(CUdevice dev) {
    CUuuid id; char out[33];
    if (cuDeviceGetUuid(&id, dev) != CUDA_SUCCESS) return "";
    for (int i = 0; i < 16; ++i) snprintf(out + 2*i, 3, "%02x", (unsigned char)id.bytes[i]);
    return std::string(out, 32);
}
// Library-loaded kernels use CUkernel handles, for which cuFuncGetAttribute is invalid.
bool func_attr(CUfunction f, CUfunction_attribute attr, int* value) {
    if (cuFuncGetAttribute(value, attr, f) == CUDA_SUCCESS) return true;
    CUdevice dev = 0;  // a library-loaded kernel answers only through cuKernelGetAttribute
    return cuCtxGetDevice(&dev) == CUDA_SUCCESS && cuKernelGetAttribute(value, attr, reinterpret_cast<CUkernel>(f), dev) == CUDA_SUCCESS;
}
bool is_exit(Instr* ins) { std::string mn = ins->getOpcodeShort(); return mn == "EXIT" || mn == "RET"; }
bool resources(CUfunction f, int* regs, int* shared, int* local) {
    return func_attr(f, CU_FUNC_ATTRIBUTE_NUM_REGS, regs) && *regs > 0 &&
           func_attr(f, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, shared) && *shared >= 0 && func_attr(f, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, local) && *local >= 0;
}
std::string field(const std::string& text, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    size_t at = text.find(pat);
    if (at == std::string::npos) return "";
    for (at += pat.size(); at < text.size() && (text[at] == ' ' || text[at] == '\t');) ++at;
    if (at >= text.size()) return "";
    if (text[at] == '"') { size_t e = text.find('"', at + 1); return e == std::string::npos ? "" : text.substr(at + 1, e - at - 1); }
    size_t e = text.find_first_of(",}\n\r\t ", at); return text.substr(at, e == std::string::npos ? e : e - at);
}
// P0-1: the helper's allocation descriptor plus the driver's range, metadata included.
bool alloc_ok(CUdevice dev) {
    if (g_alloc.empty() || g_run_id.empty()) return false;
    const std::string uuid = uuid_of(dev), pid = std::to_string((long)getpid());
    if (uuid.empty()) return false;
    std::ifstream in(g_alloc + "." + pid + "." + uuid + ".json");
    if (!in) return false;
    std::string text, ln;
    while (std::getline(in, ln)) text += ln;
    if (field(text, "run_id") != g_run_id || field(text, "pid") != pid || field(text, "gpu_uuid") != uuid ||
        strtoull(field(text, "base").c_str(), nullptr, 0) != WP_BASE ||
        strtoull(field(text, "bytes").c_str(), nullptr, 0) < need_bytes()) return false;
    CUdeviceptr base = 0; size_t size = 0;
    return cuMemGetAddressRange_v2(&base, &size, (CUdeviceptr)WP_BASE) == CUDA_SUCCESS &&
           base == (CUdeviceptr)WP_BASE && size >= need_bytes();
}
std::string counts_json(const std::vector<Instr*>& v, int* stl, int* ldl) {
    std::map<std::string, int> m; *stl = *ldl = 0;
    for (Instr* ins : v) {
        std::string mn = ins->getOpcodeShort(); m[mn] += 1;
        if (mn == "STL") *stl += 1;
        if (mn == "LDL") *ldl += 1;
    }
    std::string o = "{"; size_t k = 0;
    for (const auto& kv : m) { if (k++) o += ","; o += json_str(kv.first) + ":" + std::to_string(kv.second); }
    return o + "}";
}
// The exposed instruction sequence itself, in order, and the spans its backward branches
// cover, by index. The host reads these for structure and spill attribution: a local-memory
// byte delta is reported as bytes and never turned into an instruction count.
std::string mnemonics_json(const std::vector<Instr*>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) o += ","; o += json_str(v[i]->getOpcodeShort()); }
    return o + "]";
}
std::string loops_json(const std::vector<Instr*>& v) {
    std::map<uint32_t, size_t> at;
    for (size_t i = 0; i < v.size(); ++i) at[v[i]->getOffset()] = i;
    std::string o = "["; size_t k = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        long long t = branch_target(v[i]);
        auto hit = t < 0 ? at.end() : at.find((uint32_t)t);
        if (hit == at.end() || hit->second > i) continue;
        if (k++) o += ",";
        o += "[" + std::to_string(hit->second) + "," + std::to_string(i) + "]";
    }
    return o + "]";
}
void add_consts(Instr* ins) { for (uint32_t v : {g_nseg, g_cfg}) nvbit_add_call_arg_const_val32(ins, v); }
// Identity checks, then installation, then the manifest. False unless the plan matches.
bool install(CUcontext ctx, CUfunction f, CUdevice dev, const std::string& name) {
    size_t need = 0;
    for (const auto& r : g_rules) if (r.func == name) ++need;
    if (!need || !alloc_ok(dev)) return false;
    const std::vector<Instr*>& pre = nvbit_get_instrs(ctx, f);
    if (pre.empty() || pre.size() != g_n_ins || pre.front()->getOffset() != g_first_pc ||
        pre.back()->getOffset() != g_last_pc || digest_of(pre) != g_func_digest) return false;
    int maj = 0, min_v = 0, oregs = -1, oshared = -1, olocal = -1;
    if (cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&min_v, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS ||
        maj * 10 + min_v != g_sm) return false;
    if (!resources(f, &oregs, &oshared, &olocal)) return false;
    // EVERY rule hits exactly once (a duplicate PC or a missed rule is refused, not a total)
    // and an EXIT exists BEFORE enabling: no partial install.
    std::set<uint32_t> tags = {WP_TAG_OPEN}; std::vector<std::string> sites;
    std::vector<size_t> rule_hits(g_rules.size(), 0); bool has_exit = false;
    for (Instr* ins : pre) {
        for (size_t i = 0; i < g_rules.size(); ++i) {
            const SiteRule& r = g_rules[i];
            if (r.func != name || r.pc != ins->getOffset()) continue;
            ++rule_hits[i]; tags.insert(r.tag);
            sites.push_back("{\"pc\":" + std::to_string(r.pc) + ",\"after\":" + (r.after ? "true" : "false") + ",\"tag\":" + std::to_string(r.tag) + ",\"guarded\":" + (r.guarded ? "true" : "false") + "}");
        }
        if (is_exit(ins)) has_exit = true;
    }
    for (size_t i = 0; i < g_rules.size(); ++i) if (g_rules[i].func == name && rule_hits[i] != 1) return false;
    if (!has_exit) return false;
    // `pre` is a reference NVBit reallocates while instrumenting: snapshot the original count
    // and histogram here, and never read `pre` again after enabling.
    const size_t pre_n = pre.size(); int ostl = 0, oldl = 0;
    const std::string oc = counts_json(pre, &ostl, &oldl);
    nvbit_insert_call(pre.front(), "wp_sass_open", IPOINT_BEFORE);
    nvbit_add_call_arg_launch_val64(pre.front(), 0); add_consts(pre.front());
    for (Instr* ins : pre) {
        for (const auto& r : g_rules) {
            if (r.func != name || r.pc != ins->getOffset()) continue;
            nvbit_insert_call(ins, "wp_sass_probe", r.after ? IPOINT_AFTER : IPOINT_BEFORE);
            if (r.guarded) nvbit_add_call_arg_guard_pred_val(ins); else nvbit_add_call_arg_const_val32(ins, 1);
            nvbit_add_call_arg_const_val32(ins, r.tag); nvbit_add_call_arg_launch_val64(ins, 0); add_consts(ins);
        }
        if (is_exit(ins)) {
            nvbit_insert_call(ins, "wp_sass_close", IPOINT_BEFORE);
            nvbit_add_call_arg_launch_val64(ins, 0);
            nvbit_add_call_arg_guard_pred_val(ins); add_consts(ins); tags.insert(WP_TAG_CLOSE);
        }
    }
    nvbit_enable_instrumented(ctx, f, true);
    // What NVBit really exposes after enabling: nothing inferred, nothing synthesized.
    const std::vector<Instr*>& post = nvbit_get_instrs(ctx, f);
    int iregs = -1, ishared = -1, ilocal = -1, istl = 0, ildl = 0;
    if (!resources(f, &iregs, &ishared, &ilocal)) { nvbit_enable_instrumented(ctx, f, false); return false; }
    const std::string ic = counts_json(post, &istl, &ildl);
    const bool observed = post.size() != pre_n || digest_of(post) != g_func_digest;
    const long pid = (long)getpid(); const std::string uuid = uuid_of(dev);
    if (g_runtime.empty() || uuid.empty()) { nvbit_enable_instrumented(ctx, f, false); return false; }
    std::ostringstream os;
    os << "{\"run_id\":" << json_str(g_run_id) << ",\"pid\":" << pid << ",\"gpu_uuid\":" << json_str(uuid)
       << ",\"sm\":" << (maj*10+min_v) << ",\"function\":" << json_str(name) << ",\"plan_digest\":" << json_str(g_plan_digest)
       << ",\"func_digest\":" << json_str(g_func_digest) << ",\"tool_so_sha256\":" << json_str(g_tool_sha)
       << ",\"orig_instrs\":" << pre_n << ",\"inst_instrs\":" << post.size() << ",\"first_pc\":" << g_first_pc << ",\"last_pc\":" << g_last_pc
       << ",\"orig_regs\":" << oregs << ",\"orig_shared\":" << oshared << ",\"orig_local\":" << olocal
       << ",\"inst_regs\":" << iregs << ",\"inst_shared\":" << ishared << ",\"inst_local\":" << ilocal << ",\"local_bytes_delta\":" << (ilocal-olocal)
       << ",\"orig_stl\":" << ostl << ",\"inst_stl\":" << istl << ",\"orig_ldl\":" << oldl << ",\"inst_ldl\":" << ildl
       << ",\"inst_binary_observed\":" << (observed ? "true" : "false") << ",\"orig_counts\":" << oc << ",\"inst_counts\":" << ic
       << ",\"inst_mnemonics\":" << mnemonics_json(post) << ",\"inst_loop_spans\":" << loops_json(post)
       << ",\"installed_sites\":[";
    for (size_t i = 0; i < sites.size(); ++i) { if (i) os << ","; os << sites[i]; }
    os << "],\"installed_tags\":["; size_t k = 0;
    for (uint32_t t : tags) { if (k++) os << ","; os << t; }
    os << "]}\n";
    const std::string dst = g_runtime + "." + g_run_id + "." + std::to_string(pid) + "." + uuid + ".json";
    const std::string tmp = dst + "." + std::to_string(pid) + ".tmp";
    { std::ofstream out(tmp, std::ios::trunc); out << os.str(); }
    if (std::rename(tmp.c_str(), dst.c_str()) != 0) { nvbit_enable_instrumented(ctx, f, false); return false; }
    return true;
}
void reset_ordinals(CUcontext ctx) { for (auto it = g_ord.begin(); it != g_ord.end();) { if (it->first.first == ctx) it = g_ord.erase(it); else ++it; } }
}  // namespace
void nvbit_at_init() {
    uint32_t co = 1, nseg = 0, launch = 0, log2 = 0, wpc = 1;
    const std::string cs = env("WP_SASS_CONSTANTS");
    if (cs.empty() || std::sscanf(cs.c_str(), "%u,%u,%u,%u,%u", &co, &nseg, &launch, &log2, &wpc) != 5 ||
        co > 1u || nseg == 0u || (co ? (log2 != 0u) : (log2 < 3u || log2 > 30u)) || wpc < 1u || wpc > 64u ||
        ((uint64_t(nseg) << log2) >= (1ULL << 32))) return;
    g_nseg = nseg; g_launch = launch; g_cfg = (co & 1u) | ((log2 & 31u) << 1) | ((wpc & 127u) << 6);
    g_run_id = env("WP_SASS_RUN_ID"); g_alloc = env("WP_SASS_ALLOC");
    g_runtime = env("WP_SASS_RUNTIME"); g_tool_sha = env("WP_SASS_TOOL_SHA256");
    const std::string want = env("WP_SASS_PLAN_DIGEST");
    std::ifstream in(env("WP_SASS_PLAN").empty() ? ".wp_sass_plan.tsv" : env("WP_SASS_PLAN"));
    bool meta = false; Sha256 plan;
    for (std::string ln; std::getline(in, ln);) {
        if (ln.empty()) continue;
        std::istringstream iss(ln);
        if (ln[0] == '#') {
            std::string h, ar, fd, pd; int sm = 0;
            if (!(iss >> h >> ar >> g_func >> std::dec >> g_n_ins >> std::hex >> g_first_pc >> g_last_pc >> fd >> pd >> std::dec >> sm) || ar.compare(0, 3, "sm_") != 0) continue;
            g_sm = sm; g_func_digest = fd; g_plan_digest = pd; meta = true;
        } else {
            SiteRule r;
            if (!(iss >> r.func >> std::hex >> r.pc >> std::dec >> r.after >> std::hex >> r.tag >> r.guarded)) continue;
            g_rules.push_back(r); plan.update(ln + "\n");
        }
    }
    // The digest is RECOMPUTED from the rule lines actually parsed, then held equal to both
    // the metadata's claim and the digest this run was handed: a lying header is refused.
    const std::string computed = plan.hex();
    g_valid = meta && !g_func.empty() && g_n_ins > 0 && !g_func_digest.empty() && !g_plan_digest.empty() &&
              !g_rules.empty() && !g_run_id.empty() && !want.empty() && computed == g_plan_digest && computed == want;
}
void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char*, void* params, CUresult* status) {
    // A destroyed context or an unloaded module can hand the same handle to new code: every
    // install decision and ordinal of the context is dropped, so the next launch re-verifies.
    if (cbid == API_CUDA_cuCtxDestroy_v2 || cbid == API_CUDA_cuModuleUnload || cbid == API_CUDA_cuLibraryUnload) {
        if (is_exit && (!status || *status == CUDA_SUCCESS)) { std::lock_guard<std::mutex> lk(g_mu); reset_ordinals(ctx); g_done.erase(ctx); }
        return;
    }
    // The helper clears the buffer before the recorded call: ordinals restart only once the
    // memset really succeeded, never on a call that failed or was merely entered.
    if (cbid == API_CUDA_cuMemsetD8_v2 || cbid == API_CUDA_cuMemsetD8_v2_ptds ||
        cbid == API_CUDA_cuMemsetD8Async || cbid == API_CUDA_cuMemsetD8Async_ptsz) {
        if (is_exit && (!status || *status == CUDA_SUCCESS) &&
            reinterpret_cast<cuMemsetD8_v2_params*>(params)->dstDevice == (CUdeviceptr)WP_BASE) {
            std::lock_guard<std::mutex> lk(g_mu); reset_ordinals(ctx);
        }
        return;
    }
    if (is_exit || !g_valid) return;
    CUfunction f = nullptr; CUstream stream = nullptr;
    if (cbid == API_CUDA_cuLaunchKernel || cbid == API_CUDA_cuLaunchKernel_ptsz ||
        cbid == API_CUDA_cuLaunchCooperativeKernel || cbid == API_CUDA_cuLaunchCooperativeKernel_ptsz) {
        auto* p = reinterpret_cast<cuLaunchKernel_params*>(params); f = p->f; stream = p->hStream;
    } else if (cbid == API_CUDA_cuLaunchKernelEx || cbid == API_CUDA_cuLaunchKernelEx_ptsz) {
        auto* p = reinterpret_cast<cuLaunchKernelEx_params*>(params); f = p->f; stream = p->config ? p->config->hStream : nullptr;
    }
    if (!f) return;
    std::lock_guard<std::mutex> lk(g_mu);
    const std::string name = nvbit_get_func_name(ctx, f, true);
    bool any = false;
    for (const auto& r : g_rules) if (r.func == name) any = true;
    if (!any) return;
    CUdevice dev = 0;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) { nvbit_enable_instrumented(ctx, f, false); return; }
    if (!g_done[ctx].count(f)) {
        if (!install(ctx, f, dev, name)) { nvbit_enable_instrumented(ctx, f, false); return; }
        g_done[ctx].insert(f);
    } else if (!alloc_ok(dev)) {
        // The mapping may have been unmapped and remapped since the install: re-check it on
        // EVERY launch, and revoke rather than record into a mapping that is no longer ours.
        nvbit_enable_instrumented(ctx, f, false); g_done[ctx].erase(f); return;
    }
    // One central ordinal per (context, function): never a per-segment count (P0-2).
    const uint64_t ordinal = ++g_ord[{ctx, f}];
    uint64_t token = 0;
    if (ordinal == (uint64_t)g_launch + 1ull) token = ((uint64_t)getpid() << 32) | (++g_seq);
    nvbit_set_at_launch(ctx, f, token, stream);
}
#endif

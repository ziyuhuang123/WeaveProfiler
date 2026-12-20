// The WeaveProfiler recorder for HIP C++ (wave64): the code that runs inside the kernel.
//
// The injector pastes this text, after the constants of the build, at the top
// of every instrumented source file, and then uses eight macros and nothing else:
//
//   WP_KERNEL_SCOPE()        once, in the entry function of the profiled kernel
//   WP_SCOPE()               once, in every other function that holds a probe
//                            or leads to one
//   WP_OUT()  WP_IN()        before and after a statement that calls such a function
//   WP_REC(id)               a probe: one record
//   WP_REC_SLOT(id, expr)    a probe that also records the value of `expr`
//   WP_REC_SYNC(id)          a probe with a compiler memory clobber (wait/barrier sites)
//   WP_REC_SLOT_SYNC(id, e)  a slot probe with a compiler memory clobber (async wait sites)
//
// How it works
//
//   The host maps a buffer at a fixed device address before the kernel is
//   launched, so the kernel needs no extra argument and no signature changes.
//   Each wave owns one segment of the buffer: 2^K records of 16 bytes, K being
//   WP_SEGMENT_LOG2. Record 0 of a segment is its header: {state, count,
//   launches, lost}.
//
//   The only mutable state is the cursor: one 32-bit value, (segment << K) | index
//   of the next record. It lives in a local variable of the function, which the
//   compiler keeps in a register; that is why a probe costs one clock read and
//   one store and nothing else. A value that is passed around in a register
//   cannot follow a call, so a function saves the cursor in the segment header
//   before calling another instrumented function and reloads it afterwards
//   (WP_OUT, WP_IN), and the callee loads it on entry and saves it on every way
//   out (WP_SCOPE: a constructor and a destructor).
//
//   Only lane 0 of each wave records: one timeline per wave (wave64: 64 lanes).
//   A wave records only while its segment is open, and only the entry function
//   of the profiled kernel opens it: other kernels that run the same instrumented
//   code find the segment not open and get the inert cursor, with which a probe
//   does nothing.
//
//   A call the injector did not wrap is caught here. Saving the cursor marks
//   it as handed over; taking it clears the mark. A function that is entered
//   and finds the cursor not handed over was called without the save: its
//   caller still holds the cursor in a register and will write over whatever
//   this function records. Nothing in the records would show it, so the segment
//   is flagged instead, and the engine refuses the run.
//
//   The other way round is caught too: the caller writing with its own cursor
//   while it has handed it over. WP_OUT keeps a copy of the cursor in the
//   caller's scope object; WP_IN compares it with the cursor and flags the
//   segment if they differ.
//
// The constants, defined by the injector before this text:
//
//   WP_NSEGMENTS       number of segments the host mapped
//   WP_LAUNCH          which launch of the kernel records, counted from 0
//   WP_COUNT_ONLY      defined in the counting build (see below), or else:
//   WP_SEGMENT_LOG2    K: a segment holds 2^K records
//   WP_SEGMENT_MASK    2^K - 1, as a literal
//   WP_SEGMENT_BYTES   16 * 2^K, as a literal
//   WP_WARPS_PER_CTA   waves in one CTA: segment = CTA * this + wave
//
// The counting build
//
//   How many records a wave writes is not known before the kernel has run.
//   So the kernel is first built with WP_COUNT_ONLY: probes add one to the
//   cursor and write nothing, a segment is its header alone, and the segment of
//   a wave is computed from the block size at run time. The host reads the
//   counts and the grid, and the final build gets its constants from them.
//
// What whoever builds or reads the buffer must keep to
//
//   A segment of 2^K records holds at most 2^K - 1 of them, its header
//   included: index 2^K - 1 is never written, because the index after it
//   wraps to 0, which is how a probe tells that the segment is full. So 2^K
//   must be at least the count of the counting build plus one.
//
//   A probe's id, without the end bit 0x80000000, is below 0x08000000: the
//   bits above are the tags of the records the recorder writes on its own.
//
//   WP_NSEGMENTS << K is below 2^32, or the cursor would wrap into another
//   segment (checked at compile time below).
//
//   The ten words after the last segment hold the grid and block size of the
//   recorded launch, then the shared memory it was given at launch (dynamic,
//   in bytes), then the launch flags and the 64-bit launch-owner token. The
//   reader compares the sizes with the constants: in the counting build the
//   waves beyond WP_NSEGMENTS are not counted, and in the final build a block
//   of other than WP_WARPS_PER_CTA waves puts two waves in one segment. The
//   shared memory is what the occupancy check needs and the compiled file does
//   not hold.
//
//   Overlapping launches: a per-segment ticket alone lets launch A win segment 0
//   while launch B wins segment 1, splicing one timeline out of two. So the first
//   winner also claims the WHOLE buffer for its dispatch (the owner token, the
//   dispatch packet every wave of one launch shares), and a winner from another
//   dispatch sets WP_FLAG_MIXED_LAUNCH and records nothing. The reader refuses a
//   flagged buffer, so a mixed timeline can never pass as one launch's.
//
//   Clocks: __builtin_amdgcn_s_memrealtime() is the card-wide 100 MHz monotonic
//   counter (1 tick = 10 ns), so wall_ns = s_memrealtime * 10. Cycles are the
//   per-CU __builtin_readcyclecounter(). Each anchor records WP_AUX_SPARSE alongside
//   the sparse physical CU encoding (xcc << 6) | (se << 4) | cu, which preserves the
//   real hardware identity across harvested CU gaps. Readers keep that id as the unit's
//   identity and take its display row from a map that does not depend on the observed subset.
//
//   Probes write one 16-byte record with a single masked global_store_dwordx4
//   (off nt streaming) after v_cmp_ne_u32_e64 / s_and_saveexec_b64, restoring
//   exec afterwards: no branch, only lane 0 of the wave is active, and the
//   probe tag literal stays visible in the disassembly for the structure check.

#ifndef WP_RECORDER_HIP_HPP
#define WP_RECORDER_HIP_HPP

#define WP_BASE 0x600000000000ULL
#define WP_LOST_WORD 0x60000000000cULL
#define WP_INERT 0xffffffffu

// Header word 0: the state of the segment.
#define WP_STATE_OPEN 1u
#define WP_STATE_CLOSED 2u
#define WP_FLAG_UNWRAPPED 4u
#define WP_FLAG_STALE 8u
#define WP_FLAGS_ (WP_FLAG_UNWRAPPED | WP_FLAG_STALE)
// Header word 1: the index of the next record, and whether the cursor was handed over.
#define WP_HANDED 0x80000000u

// Tags of the records the recorder writes on its own. A probe's tag is its id.
#define WP_TAG_OPEN 0x40000000u
#define WP_TAG_CLOSE 0x08000000u
#define WP_TAG_CLOCK 0x10000000u
// Anchor aux: the low bits are a sparse physical CU id, preserved as the unit's identity.
#define WP_AUX_SPARSE 0x80000000u
// Trailing info block: word 7 holds the launch flags, words 8..9 the 64-bit owner token.
#define WP_INFO_FLAGS_ 7
#define WP_INFO_OWNER_ 8
#define WP_FLAG_MIXED_LAUNCH 1u

#define WP_STR2_(x) #x
#define WP_STR_(x) WP_STR2_(x)

#ifdef WP_COUNT_ONLY
#define WP_HEADER_SHIFT_ 4
#define WP_CURSOR_(segment, index) (index)
#define WP_INDEX_(cur) (cur)
#define WP_SEGMENT_OF_(cur) (::wp::lane0_segment())
#define WP_HAS_ROOM_(cur, n) true
#else
#define WP_HEADER_SHIFT_ (WP_SEGMENT_LOG2 + 4)
#define WP_CURSOR_(segment, index) (((segment) << WP_SEGMENT_LOG2) | (index))
#define WP_INDEX_(cur) ((cur) & WP_SEGMENT_MASK)
#define WP_SEGMENT_OF_(cur) ((cur) >> WP_SEGMENT_LOG2)
#define WP_HAS_ROOM_(cur, n) (WP_INDEX_(cur) + (n) <= WP_SEGMENT_MASK)
static_assert(WP_SEGMENT_MASK == (1u << WP_SEGMENT_LOG2) - 1u,
              "WP_SEGMENT_MASK must be 2^WP_SEGMENT_LOG2 - 1");
static_assert(WP_SEGMENT_BYTES == 16u << WP_SEGMENT_LOG2,
              "WP_SEGMENT_BYTES must be 16 * 2^WP_SEGMENT_LOG2");
static_assert(WP_SEGMENT_LOG2 >= 3, "a segment must hold its header and both anchors");
static_assert((static_cast<unsigned long long>(WP_NSEGMENTS) << WP_SEGMENT_LOG2)
                  < (1ull << 32),
              "the cursor, segment << K | index, must fit in 32 bits");
#endif

namespace wp {

typedef unsigned __attribute__((ext_vector_type(4))) u4;

static_assert(WP_BASE == 0x600000000000ULL, "WP_BASE must match the host's fixed VMM base");
static_assert(WP_LOST_WORD == WP_BASE + 12ULL, "WP_LOST_WORD must be WP_BASE + 12");
static_assert(WP_TAG_CLOSE <= WP_TAG_OPEN && WP_TAG_CLOCK != 0u, "recorder tag layout");
static_assert(WP_AUX_SPARSE == 0x80000000u, "sparse anchor aux marker must match records.py");
static_assert((static_cast<unsigned long long>(WP_NSEGMENTS)
                   * (sizeof(unsigned) << WP_HEADER_SHIFT_)
               + 4ull * WP_INFO_OWNER_) % 8ull == 0ull,
              "the 64-bit launch-owner token must be 8-byte aligned");

__attribute__((device, always_inline)) inline unsigned workgroup_size_x() {
    return __builtin_amdgcn_workgroup_size_x();
}
__attribute__((device, always_inline)) inline unsigned workgroup_size_y() {
    return __builtin_amdgcn_workgroup_size_y();
}
__attribute__((device, always_inline)) inline unsigned workgroup_size_z() {
    return __builtin_amdgcn_workgroup_size_z();
}
__attribute__((device, always_inline)) inline unsigned grid_dim_x() {
    unsigned w = __builtin_amdgcn_workgroup_size_x();
    return w ? __builtin_amdgcn_grid_size_x() / w : 0u;
}
__attribute__((device, always_inline)) inline unsigned grid_dim_y() {
    unsigned w = __builtin_amdgcn_workgroup_size_y();
    return w ? __builtin_amdgcn_grid_size_y() / w : 0u;
}
__attribute__((device, always_inline)) inline unsigned grid_dim_z() {
    unsigned w = __builtin_amdgcn_workgroup_size_z();
    return w ? __builtin_amdgcn_grid_size_z() / w : 0u;
}
__attribute__((device, always_inline)) inline unsigned linear_tid() {
    return __builtin_amdgcn_workitem_id_x()
        + workgroup_size_x() * (__builtin_amdgcn_workitem_id_y()
        + workgroup_size_y() * __builtin_amdgcn_workitem_id_z());
}
__attribute__((device, always_inline)) inline unsigned linear_cta() {
    const unsigned x = __builtin_amdgcn_workgroup_id_x();
    const unsigned y = __builtin_amdgcn_workgroup_id_y();
    const unsigned z = __builtin_amdgcn_workgroup_id_z();
    if ((y | z) == 0u) return x;
    return x + grid_dim_x() * (y + grid_dim_y() * z);
}
__attribute__((device, always_inline)) inline unsigned block_threads() {
    return workgroup_size_x() * workgroup_size_y() * workgroup_size_z();
}
__attribute__((device, always_inline)) inline unsigned physical_cu() {
    // gfx942: s_getreg(reg) where reg = (hwreg_space << 11) | (offset << 6) | id.
    unsigned cu = __builtin_amdgcn_s_getreg((3u << 11) | (8u << 6) | 4u);
    unsigned se = __builtin_amdgcn_s_getreg((1u << 11) | (13u << 6) | 4u);
    unsigned xcc = __builtin_amdgcn_s_getreg((3u << 11) | (0u << 6) | 20u);
    // Preserve and mark the sparse hardware identity. In particular, CU 4 and CU 5 are
    // distinct; compressing either one to a guessed dense rank aliases anchors.
    return WP_AUX_SPARSE | ((xcc << 6) | (se << 4) | cu);
}
// The identity of this launch: the dispatch packet, which every wave of one launch reads
// the same and two concurrent launches never do. It is the buffer-wide admission token.
__attribute__((device, always_inline)) inline unsigned long long launch_token() {
    return reinterpret_cast<unsigned long long>(__builtin_amdgcn_dispatch_ptr());
}

__attribute__((device, always_inline)) inline unsigned dynamic_shared() {
    unsigned total = ((const unsigned __attribute__((address_space(4)))*)
                      __builtin_amdgcn_dispatch_ptr())[7];
    unsigned stat = __builtin_amdgcn_groupstaticsize();
    return total > stat ? total - stat : 0u;
}

// The segment of this thread's wave (wave64); WP_INERT for every lane but lane 0,
// and for a wave the host mapped no segment for.
__attribute__((device, always_inline)) inline unsigned lane0_segment() {
    const unsigned thread = linear_tid();
    const unsigned cta = linear_cta();
#ifdef WP_COUNT_ONLY
    const unsigned warps_per_cta = (block_threads() + 63u) >> 6;
#else
    const unsigned warps_per_cta = WP_WARPS_PER_CTA;
#endif
    const unsigned segment = cta * warps_per_cta + (thread >> 6);
    return ((thread & 63u) == 0u && segment < WP_NSEGMENTS) ? segment : WP_INERT;
}

// The four header words of a segment. Segment WP_NSEGMENTS does not exist: its place
// holds the kernel's grid and block size, for the host to read.
__attribute__((device, always_inline)) inline unsigned* header(unsigned segment) {
    return reinterpret_cast<unsigned*>(
        WP_BASE + (static_cast<unsigned long long>(segment) << WP_HEADER_SHIFT_));
}

// Take the cursor over from the segment header, if the segment is open. If it was
// not handed over, flag the segment: a call to this function was not wrapped.
__attribute__((device, always_inline)) inline unsigned take() {
    const unsigned segment = lane0_segment();
    if (segment == WP_INERT) return WP_INERT;
    unsigned* h = header(segment);
    const unsigned state = h[0];
    if ((state & WP_STATE_OPEN) == 0u) return WP_INERT;
    const unsigned word = h[1];
    if ((word & WP_HANDED) == 0u) h[0] = state | WP_FLAG_UNWRAPPED;
    h[1] = word & ~WP_HANDED;
    return WP_CURSOR_(segment, word & ~WP_HANDED);
}

// Hand the cursor over in the segment header, for whoever records next.
__attribute__((device, always_inline)) inline void hand_over(unsigned cur) {
    if (cur != WP_INERT) header(WP_SEGMENT_OF_(cur))[1] = WP_INDEX_(cur) | WP_HANDED;
}

// Back from a wrapped call: `held` is the cursor as it was handed over, `cur`
// as it is now. If they differ, something wrote with the caller's cursor while
// the callee held it: flag the segment.
__attribute__((device, always_inline)) inline void check_held(unsigned held, unsigned cur) {
    if (cur != held) {
        unsigned* h = header(WP_SEGMENT_OF_(held));
        h[0] = h[0] | WP_FLAG_STALE;
    }
}

// Two records that tie the cycle counter of this wave to wall time and say
// which physical CU it runs on. Returns the cursor after them.
__attribute__((device, always_inline)) inline unsigned anchor(unsigned cur, unsigned tag) {
#ifndef WP_COUNT_ONLY
    unsigned* record = reinterpret_cast<unsigned*>(WP_BASE)
        + 4 * static_cast<unsigned long long>(cur);
    unsigned long long wall = __builtin_amdgcn_s_memrealtime() * 10ULL;
    unsigned long long cycles = __builtin_readcyclecounter();
    unsigned cu = physical_cu();
    record[0] = static_cast<unsigned>(wall);
    record[1] = static_cast<unsigned>(wall >> 32);
    record[2] = tag;
    record[3] = cu;
    record[4] = static_cast<unsigned>(cycles);
    record[5] = static_cast<unsigned>(cycles >> 32);
    record[6] = WP_TAG_CLOCK;
    record[7] = 0u;
#endif
    return cur + 2;
}

// One probe: one cycle read, one masked 16-byte streaming store.
template <unsigned ID>
__attribute__((device, always_inline)) inline void record(unsigned& cur, unsigned aux) {
#ifndef WP_COUNT_ONLY
    unsigned long long cycles = __builtin_readcyclecounter();
    unsigned long long addr = WP_BASE + (static_cast<unsigned long long>(cur) << 4);
    u4 data = {
        static_cast<unsigned>(cycles), static_cast<unsigned>(cycles >> 32),
        static_cast<unsigned>(ID), aux
    };
    unsigned long long saved;
    unsigned next;
    asm volatile(
        "v_add_u32_e32 %[next], 1, %[cur]\n\t"
        "v_and_b32_e32 %[next], " WP_STR_(WP_SEGMENT_MASK) ", %[next]\n\t"
        "v_cmp_ne_u32_e64 vcc, %[next], 0\n\t"
        "v_add_u32_e32 %[next], 1, %[cur]\n\t"
        "v_cndmask_b32_e32 %[cur], %[cur], %[next], vcc\n\t"
        "s_and_saveexec_b64 %[saved], vcc\n\t"
        "global_store_dwordx4 %[addr], %[data], off nt\n\t"
        "s_mov_b64 exec, %[saved]\n\t"
        : [saved] "=&s"(saved), [next] "=&v"(next), [cur] "+v"(cur)
        : [addr] "v"(addr), [data] "v"(data)
        : "vcc", "scc"
    );
    // The write is dropped exactly when the wrapped index is zero, which leaves the cursor
    // parked on the segment's last usable index: every later probe of this wave is lost as
    // well and each one is counted here. A successful write into that last slot advances the
    // cursor to it without counting. Only lane 0 carries a real cursor (the rest are
    // WP_INERT), so this counts once per dropped probe.
    if (cur != WP_INERT && (next & WP_SEGMENT_MASK) == 0u)
        header(WP_SEGMENT_OF_(cur))[3] += 1u;
#else
    (void)aux;
#endif
}

__attribute__((device, always_inline)) inline void compiler_barrier() {
    asm volatile("" : : : "memory");
}

// In a function that holds probes or leads to them: take the cursor over on
// entry, hand it back on every way out.
struct Scope {
    unsigned cur;
    unsigned held = WP_INERT;
    __attribute__((device, always_inline)) Scope() : cur(take()) {}
    __attribute__((device, always_inline)) ~Scope() { hand_over(cur); }
    __attribute__((device, always_inline)) void out() { held = cur; hand_over(cur); }
    __attribute__((device, always_inline)) void in() { check_held(held, cur); cur = take(); }
};

// Claim the whole buffer for this launch. The per-segment ticket only says this wave won
// its own segment; two overlapping launches can win different segments of the same buffer
// and splice one timeline out of two. The first winner stores its dispatch token, and a
// winner carrying another token flags the buffer and records nothing.
__attribute__((device, always_inline)) inline bool claim_buffer() {
    unsigned* info = header(WP_NSEGMENTS);
    const unsigned long long token = launch_token();
    unsigned long long* owner =
        reinterpret_cast<unsigned long long*>(info + WP_INFO_OWNER_);
    unsigned long long expected = 0ull;
    if (__atomic_compare_exchange_n(owner, &expected, token, false, __ATOMIC_RELAXED,
                                    __ATOMIC_RELAXED))
        return true;
    if (expected == token) return true;  // another wave of this same launch
    __atomic_fetch_or(info + WP_INFO_FLAGS_, WP_FLAG_MIXED_LAUNCH, __ATOMIC_RELAXED);
    return false;
}

// In the entry function of the profiled kernel: atomically take this segment's launch
// ticket, open it only for the selected launch, and close it on every way out. The atomic
// ticket is required because overlapping launches execute constructors concurrently.
struct KernelScope {
    unsigned cur;
    unsigned held = WP_INERT;
    __attribute__((device, always_inline)) KernelScope() : cur(WP_INERT) {
        const unsigned segment = lane0_segment();
        if (segment == WP_INERT) return;
        unsigned* h = header(segment);
        // A compiler builtin, not the runtime's atomicAdd: this header carries no external
        // dependency and is injected ahead of the target's own includes.
        const unsigned launch = __atomic_fetch_add(h + 2, 1u, __ATOMIC_RELAXED);
        if (launch != WP_LAUNCH) return;
        if (!claim_buffer()) return;
        if (segment == 0u) {
            unsigned* info = header(WP_NSEGMENTS);
            info[0] = grid_dim_x(); info[1] = grid_dim_y(); info[2] = grid_dim_z();
            info[3] = workgroup_size_x(); info[4] = workgroup_size_y();
            info[5] = workgroup_size_z();
#ifndef WP_COUNT_ONLY
            info[6] = dynamic_shared();
#else
            info[6] = 0u;
#endif
        }
        h[3] = 0u;
        cur = anchor(WP_CURSOR_(segment, 1), WP_TAG_OPEN);
        h[1] = WP_INDEX_(cur);
        h[0] = WP_STATE_OPEN;
    }
    __attribute__((device, always_inline)) ~KernelScope() {
        if (cur == WP_INERT) return;
        unsigned* h = header(WP_SEGMENT_OF_(cur));
        if (WP_HAS_ROOM_(cur, 2)) cur = anchor(cur, WP_TAG_CLOSE);
        else h[3] += 2;
        h[1] = WP_INDEX_(cur);
        h[0] = WP_STATE_CLOSED | (h[0] & WP_FLAGS_);
    }
    __attribute__((device, always_inline)) void out() { held = cur; hand_over(cur); }
    __attribute__((device, always_inline)) void in() { check_held(held, cur); cur = take(); }
};

}  // namespace wp

#define WP_KERNEL_SCOPE() ::wp::KernelScope wp_s
#define WP_SCOPE() ::wp::Scope wp_s
#define WP_OUT() wp_s.out()
#define WP_IN() wp_s.in()

#ifdef WP_COUNT_ONLY

#define WP_REC(ID) (wp_s.cur += (wp_s.cur != WP_INERT) ? 1u : 0u)
#define WP_REC_SLOT(ID, EXPR) WP_REC(ID)
#define WP_REC_SYNC(ID) WP_REC(ID)
#define WP_REC_SLOT_SYNC(ID, EXPR) WP_REC_SLOT(ID, EXPR)

#else

#define WP_REC(ID) ::wp::record<static_cast<unsigned>(ID)>(wp_s.cur, 0u)
#define WP_REC_SLOT(ID, EXPR) \
    ::wp::record<static_cast<unsigned>(ID)>(wp_s.cur, static_cast<unsigned>(EXPR))
#define WP_REC_SYNC(ID) \
    (::wp::compiler_barrier(), ::wp::record<static_cast<unsigned>(ID)>(wp_s.cur, 0u))
#define WP_REC_SLOT_SYNC(ID, EXPR) \
    (::wp::compiler_barrier(), \
     ::wp::record<static_cast<unsigned>(ID)>(wp_s.cur, static_cast<unsigned>(EXPR)))

#endif  // WP_COUNT_ONLY

#endif  // WP_RECORDER_HIP_HPP

// The WeaveProfiler recorder for Ascend C: the code that runs inside the kernel.
//
// Same eight macros and the same 16-byte record wire format as the CUDA C++
// recorder, so decode reads it unchanged. Differences are device facts only:
//   * get_sys_cnt() is a synchronized system counter. On dav-c220 it runs
//     at 50 MHz, on dav-c310 (950DT 9582) at 1 GHz. Keep raw ticks for
//     the probe/clock pair and convert just the wall anchors to nanoseconds.
//   * one lane of a block is one lane group (warp_size 1). On a homogeneous
//     kernel a block is one lane; on a MIX kernel (WP_MIX) lane 0 runs on a cube
//     unit and lanes 1..WP_MIX_AIV on vector units, each a separate physical unit.
//     Verified on CANN 8.3/8.5 / dav-c220: raw get_block_idx() is the MIX block
//     index on BOTH engines, get_subblockid() is 0 on cube and 0..1 on vector,
//     and get_block_num() is the MIX block count on both. So the physical unit is
//     blk on a cube and block_num + blk * WP_MIX_AIV + sub on a vector.
//   * the record buffer is allocated by the device runtime at a real address,
//     passed in as the kernel's first argument (WP_BUF) -- never a fixed constant.
//   * scalar stores to GM land in the D-Cache, so the exit path drains the pipes
//     and flushes the whole data cache to HBM (dcci) before the host reads back.
#ifndef WP_RECORDER_ASCEND_H
#define WP_RECORDER_ASCEND_H

#include <cstdint>

#ifndef __aicore__
#define __aicore__ [aicore]
#endif
#ifndef WP_BUF
#error "the Ascend C frontend must define WP_BUF as the kernel's record-buffer argument"
#endif

#define WP_LOST_WORD_OFF 3u
#define WP_INERT 0xffffffffu

#define WP_STATE_OPEN 1u
#define WP_STATE_CLOSED 2u
#define WP_FLAG_UNWRAPPED 4u
#define WP_FLAG_STALE 8u
#define WP_FLAGS_ (WP_FLAG_UNWRAPPED | WP_FLAG_STALE)
#define WP_HANDED 0x80000000u

#define WP_TAG_OPEN 0x40000000u
#define WP_TAG_CLOSE 0x08000000u
#define WP_TAG_CLOCK 0x10000000u

#ifdef WP_COUNT_ONLY
// Separate core-local dirty lines must not flush over adjacent headers.
#define WP_HEADER_SHIFT_ (WP_COUNT_LOG2 + 4)
#define WP_CURSOR_(segment, index) (index)
#define WP_INDEX_(cur) (cur)
#define WP_SEGMENT_OF_(cur) (::wp::segment())
#define WP_HAS_ROOM_(cur, n) true
#else
#define WP_HEADER_SHIFT_ (WP_SEGMENT_LOG2 + 4)
#define WP_CURSOR_(segment, index) (((segment) << WP_SEGMENT_LOG2) | (index))
#define WP_INDEX_(cur) ((cur) & WP_SEGMENT_MASK)
#define WP_SEGMENT_OF_(cur) ((cur) >> WP_SEGMENT_LOG2)
#define WP_HAS_ROOM_(cur, n) (WP_INDEX_(cur) + (n) <= WP_SEGMENT_MASK)
#endif

namespace wp {

// The record buffer base, set once by the entry function from its first argument.
static __gm__ uint32_t *wp_buf_ptr = nullptr;

// Which lane of its block this core runs: lane 0 on a cube unit, 1.. on vector units.
__aicore__ static inline uint32_t lane() {
#ifdef WP_MIX
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    return 1u + (uint32_t)get_subblockid();
#else
    return 0u;
#endif
#else
    return 0u;
#endif
}

#ifndef WP_AIV_BASE
#define WP_AIV_BASE ((uint32_t)get_block_num())
#endif

// The physical unit this lane runs on: cube units first, then vector units.
__aicore__ static inline uint32_t unit_id() {
    const uint32_t blk = (uint32_t)get_block_idx();
#ifdef WP_MIX
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    return WP_AIV_BASE + blk * WP_MIX_AIV + (uint32_t)get_subblockid();
#else
    return blk;
#endif
#else
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    return WP_AIV_BASE + blk;
#else
    return blk;
#endif
#endif
}

__aicore__ static inline uint32_t segment() {
    const uint32_t seg = (uint32_t)get_block_idx() * WP_WARPS_PER_CTA + lane();
    return seg < WP_NSEGMENTS ? seg : WP_INERT;
}

__aicore__ static inline __gm__ uint32_t *header(uint32_t seg) {
    return wp_buf_ptr + ((uint64_t)seg << (WP_HEADER_SHIFT_ - 2));
}

__aicore__ static inline uint32_t take() {
    const uint32_t seg = segment();
    if (seg == WP_INERT) return WP_INERT;
    __gm__ uint32_t *h = header(seg);
    const uint32_t state = h[0];
    if ((state & WP_STATE_OPEN) == 0u) return WP_INERT;
    const uint32_t word = h[1];
    if ((word & WP_HANDED) == 0u) h[0] = state | WP_FLAG_UNWRAPPED;
    h[1] = word & ~WP_HANDED;
    return WP_CURSOR_(seg, word & ~WP_HANDED);
}

__aicore__ static inline void hand_over(uint32_t cur) {
    if (cur != WP_INERT) header(WP_SEGMENT_OF_(cur))[1] = WP_INDEX_(cur) | WP_HANDED;
}

__aicore__ static inline void check_held(uint32_t held, uint32_t cur) {
    if (cur != held) header(WP_SEGMENT_OF_(held))[0] |= WP_FLAG_STALE;
}

// Two records tying this core's counter to wall time and naming its physical unit.
__aicore__ static inline uint32_t anchor(uint32_t cur, uint32_t tag, uint64_t cnt) {
#ifndef WP_COUNT_ONLY
#if defined(__DAV_C310__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    const uint64_t wall = cnt;
#else
    const uint64_t wall = cnt * 20ULL;
#endif
    __gm__ uint32_t *r = wp_buf_ptr + 4ull * (uint64_t)cur;
    r[0] = (uint32_t)wall; r[1] = (uint32_t)(wall >> 32);
    r[2] = tag; r[3] = unit_id();
    r[4] = (uint32_t)cnt; r[5] = (uint32_t)(cnt >> 32);
    r[6] = WP_TAG_CLOCK; r[7] = 0u;
#endif
    return cur + 2u;
}

struct Scope {
    uint32_t cur;
    uint32_t held = WP_INERT;
    __aicore__ inline Scope() : cur(take()) {}
    __aicore__ inline ~Scope() { hand_over(cur); }
    __aicore__ inline void out() { held = cur; hand_over(cur); }
    __aicore__ inline void in() { check_held(held, cur); cur = take(); }
};

struct KernelScope {
    uint32_t cur;
    uint32_t held = WP_INERT;
    __aicore__ inline KernelScope(__gm__ uint64_t *buf) : cur(WP_INERT) {
        // Timestamp entry before the first read of the recorder's GM header.
        const uint64_t entry = get_sys_cnt();
        wp_buf_ptr = (__gm__ uint32_t *)buf;
        const uint32_t seg = segment();
        if (seg == WP_INERT) return;
        __gm__ uint32_t *h = header(seg);
        const uint32_t launch = h[2];
        h[2] = launch + 1u;
        if (launch != WP_LAUNCH) return;
        if (seg == 0u) {
            __gm__ uint32_t *info = header(WP_NSEGMENTS);
            info[0] = (uint32_t)get_block_num(); info[1] = 1u; info[2] = 1u;
            info[3] = WP_WARPS_PER_CTA; info[4] = 1u; info[5] = 1u;
            info[6] = 0u;   // dynamic shared memory: none on this device
        }
        h[3] = 0u;
        cur = anchor(WP_CURSOR_(seg, 1u), WP_TAG_OPEN, entry);
        h[1] = WP_INDEX_(cur);
        h[0] = WP_STATE_OPEN;
    }
    __aicore__ inline ~KernelScope() {
        // Include outstanding async kernel work in the exit anchor. Keep the
        // cache writeback after the final header and clock stores.
        pipe_barrier(PIPE_ALL);
        if (cur != WP_INERT) {
            __gm__ uint32_t *h = header(WP_SEGMENT_OF_(cur));
            if (WP_HAS_ROOM_(cur, 2u)) cur = anchor(cur, WP_TAG_CLOSE, get_sys_cnt());
            else h[3] += 2u;
            h[1] = WP_INDEX_(cur);
            h[0] = WP_STATE_CLOSED | (h[0] & WP_FLAGS_);
        }
        // Land every core's scalar stores in HBM before the host reads them back.
        pipe_barrier(PIPE_ALL);
        dcci(wp_buf_ptr, ENTIRE_DATA_CACHE, CACHELINE_OUT);
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void out() { held = cur; hand_over(cur); }
    __aicore__ inline void in() { check_held(held, cur); cur = take(); }
};

}  // namespace wp

#define WP_KERNEL_SCOPE() ::wp::KernelScope wp_s(WP_BUF)
#define WP_SCOPE() ::wp::Scope wp_s
#define WP_OUT() wp_s.out()
#define WP_IN() wp_s.in()

#ifdef WP_COUNT_ONLY

#define WP_REC(ID) (wp_s.cur += (wp_s.cur != WP_INERT) ? 1u : 0u)
#define WP_REC_SLOT(ID, EXPR) WP_REC(ID)
#define WP_REC_SYNC(ID) WP_REC(ID)
#define WP_REC_SLOT_SYNC(ID, EXPR) WP_REC_SLOT(ID, EXPR)

#else

// One record: one counter read and one 16-byte store. The id is a literal so a
// probe can be found in the device disassembly by its id.
#define WP_PROBE_(ID, AUX)                                                          \
    do {                                                                            \
        uint32_t cur_ = wp_s.cur;                                                   \
        if (cur_ != WP_INERT) {                                                     \
            if (WP_INDEX_(cur_) + 1u <= WP_SEGMENT_MASK) {                          \
                uint64_t cnt_ = get_sys_cnt();                                      \
                __gm__ uint32_t *r_ = wp::wp_buf_ptr + 4ull * (uint64_t)cur_;       \
                r_[0] = (uint32_t)cnt_; r_[1] = (uint32_t)(cnt_ >> 32);             \
                r_[2] = (ID); r_[3] = (AUX);                                        \
                wp_s.cur = cur_ + 1u;                                               \
            } else {                                                                \
                wp::header(WP_SEGMENT_OF_(cur_))[WP_LOST_WORD_OFF] += 1u;           \
            }                                                                       \
        }                                                                           \
    } while (0)

#define WP_REC(ID) WP_PROBE_(ID, 0u)
#define WP_REC_SLOT(ID, EXPR) WP_PROBE_(ID, (uint32_t)(EXPR))
#define WP_REC_SYNC(ID) do { pipe_barrier(PIPE_ALL); WP_PROBE_(ID, 0u); } while (0)
#define WP_REC_SLOT_SYNC(ID, EXPR) \
    do { pipe_barrier(PIPE_ALL); WP_PROBE_(ID, (uint32_t)(EXPR)); } while (0)

#endif  // WP_COUNT_ONLY

#endif  // WP_RECORDER_ASCEND_H

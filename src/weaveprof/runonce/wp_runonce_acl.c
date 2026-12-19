/* The WeaveProfiler run-once core for a dynamically loaded device runtime (ACL).
 *
 * Same ABI as wp_runonce.c, but the record buffer is allocated by the device
 * runtime (aclrtMalloc) at whatever real address it returns -- never a fixed
 * constant. wp_base() reports that address so the host launch can pass it into
 * the kernel. libascendcl.so is resolved with dlopen so this core needs no
 * vendor headers or link-time dependency to build.
 *
 * Two rules keep a run's buffer its own:
 *   * every entry point checks the process that opened the device. A forked
 *     child inherits the parent's mappings but must never clear, read or free
 *     them: it gets an error, not the parent's memory.
 *   * an operation that fails part-way unwinds what it acquired in reverse
 *     order and reports the FIRST error, not whatever the cleanup hit last.
 */
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The record buffer is aligned to one cache line so the in-kernel flush lands
 * every core's writes in HBM; the allocation is over-sized by one line for it. */
#define WP_LINE 512u

static void *g_lib;
static void *g_raw;          /* allocation base, for free */
static void *g_buf;          /* cache-line aligned record buffer */
static uint64_t g_bytes;
static int g_opened;         /* the device is set and its runtime is bound */
static int g_mapped;         /* the record buffer is allocated and cleared */
static pid_t g_owner;        /* the process that owns the mapping, 0 before wp_open */
static char g_err[512];
static int g_rc;             /* first error code of the operation in progress */

static int (*p_aclInit)(const char *);
static int (*p_aclrtSetDevice)(int32_t);
static int (*p_aclrtGetDevice)(int32_t *);
static int (*p_aclrtSynchronizeDevice)(void);
static int (*p_aclrtMalloc)(void **, size_t, int);
static int (*p_aclrtFree)(void *);
static int (*p_aclrtMemset)(void *, size_t, uint8_t, size_t);
static int (*p_aclrtMemcpy)(void *, size_t, const void *, size_t, int);

/* Keep the first failure of an operation: a cleanup error must not hide the cause. */
static void note(int rc, const char *format, ...) {
    if (g_rc != 0) return;
    g_rc = rc != 0 ? rc : 1;
    va_list args;
    va_start(args, format);
    vsnprintf(g_err, sizeof g_err, format, args);
    va_end(args);
}

/* Every entry point starts a fresh operation and refuses another process's mapping. */
#define WP_BEGIN()                                                           \
    do {                                                                     \
        g_rc = 0; g_err[0] = 0;                                              \
        if (g_owner != 0 && getpid() != g_owner) {                           \
            note(1, "the device mapping belongs to process %d, not %d: a "   \
                    "forked child must not touch its parent's record buffer",\
                 (int)g_owner, (int)getpid());                               \
            return g_rc;                                                     \
        }                                                                    \
    } while (0)

#define WP_OPENED()                                                          \
    do {                                                                     \
        if (!g_opened) { note(1, "wp_open has not succeeded"); return g_rc; }\
    } while (0)

#define WP_MAPPED()                                                          \
    do {                                                                     \
        if (!g_mapped) { note(1, "no record buffer is mapped"); return g_rc; }\
    } while (0)

#define BIND(name)                                                           \
    do {                                                                     \
        *(void **)(&p_##name) = dlsym(g_lib, #name);                         \
        if (!p_##name) {                                                     \
            note(1, "libascendcl.so missing " #name);                        \
            return g_rc;                                                     \
        }                                                                    \
    } while (0)

#define CALL(fn, ...)                                                        \
    do {                                                                     \
        int rc_ = p_##fn(__VA_ARGS__);                                       \
        if (rc_ != 0) { note(rc_, #fn " returned %d", rc_); return g_rc; }   \
    } while (0)

static int is_sep(char c) {
    return c == ' ' || c == ',' || c == '\t' || c == '\n' || c == '\r';
}

/* The n-th comma/space separated number of a list, or -1 when it has no n-th entry.
 * Only whole-digit tokens count, the same filter the engine's Python parser applies,
 * so both ends read one list the same way. */
static int nth_number(const char *text, int n) {
    if (!text || n < 0) return -1;
    int index = 0;
    const char *p = text;
    while (*p) {
        while (is_sep(*p)) p++;
        if (!*p) break;
        const char *tok = p;
        while (*p && !is_sep(*p)) p++;
        const char *c = tok;
        while (c < p && *c >= '0' && *c <= '9') c++;
        if (c != p) continue;
        if (index == n) return (int)strtol(tok, NULL, 10);
        index++;
    }
    return -1;
}

/* The physical card a runtime ordinal names, by the same four-quadrant rule as the
 * engine's Python _device_identities(): with a container card list
 * (ASCEND_VISIBLE_DEVICES) the selection (ASCEND_RT_VISIBLE_DEVICES) indexes it BY
 * POSITION - visible[selected[ordinal]], or visible[ordinal] when nothing selects;
 * without a card list the selection names the physical cards themselves, and with
 * neither variable the runtime ordinal is the physical card. Reading the two lists
 * the other way round swaps the cards under an unsorted selection (1,0 over 4,7).
 * An index past either list is -1: the ordinal names no card, never card 0. */
static int physical_card(int ordinal) {
    if (ordinal < 0) return -1;
    const char *visible = getenv("ASCEND_VISIBLE_DEVICES");
    const char *selected = getenv("ASCEND_RT_VISIBLE_DEVICES");
    int has_visible = nth_number(visible, 0) >= 0;
    int has_selected = nth_number(selected, 0) >= 0;
    if (has_visible) {
        int logical = has_selected ? nth_number(selected, ordinal) : ordinal;
        if (logical < 0) return -1;
        return nth_number(visible, logical);
    }
    if (has_selected) return nth_number(selected, ordinal);
    return ordinal;
}

/* The uuid of the card a runtime ordinal names: ascend-{physical} when the mapping
 * names a card, else ascend-unknown-{ordinal}. wp_open reports it and the engine's
 * Python DeviceIdentity.uuid spells it the same, byte for byte. */
void wp_card_uuid(int ordinal, char *uuid) {
    int card = physical_card(ordinal);
    if (card >= 0) snprintf(uuid, 33, "ascend-%d", card);
    else snprintf(uuid, 33, "ascend-unknown-%d", ordinal);
}

const char *wp_error(void) { return g_err; }

int wp_open(int *ordinal, char *uuid, char *bus) {
    WP_BEGIN();
    if (g_opened) { note(1, "the device is already open"); return g_rc; }
    g_lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_GLOBAL);
    if (!g_lib) {
        note(1, "dlopen libascendcl.so: %s", dlerror());
        return g_rc;
    }
    BIND(aclInit); BIND(aclrtSetDevice); BIND(aclrtGetDevice);
    BIND(aclrtSynchronizeDevice); BIND(aclrtMalloc); BIND(aclrtFree);
    BIND(aclrtMemset); BIND(aclrtMemcpy);
    /* The host launcher may already have initialized the runtime; repeat-init
     * (100002) is fine. */
    int init_rc = p_aclInit(NULL);
    if (init_rc != 0 && init_rc != 100002) {
        note(init_rc, "aclInit returned %d", init_rc);
        return g_rc;
    }
    /* Keep the device the target already chose. Setting device 0 unconditionally
     * would move a run that selected another card onto card 0, and two processes
     * sharing the runtime would fight over the same context. Only when no device is
     * set yet does this core take the first one the runtime can see; aclrtSetDevice
     * then establishes the default context the host launcher shares. */
    int32_t dev = 0;
    int rc = p_aclrtGetDevice(&dev);
    if (rc != 0 || dev < 0) {
        rc = p_aclrtSetDevice(0);
        if (rc != 0) { note(rc, "aclrtSetDevice returned %d", rc); return g_rc; }
        rc = p_aclrtGetDevice(&dev);
        if (rc != 0) { note(rc, "aclrtGetDevice returned %d", rc); return g_rc; }
    }
    *ordinal = (int)dev;
    /* The card's physical identity, never the per-process ordinal: two runs on
     * different cards both call their first card 0. */
    wp_card_uuid((int)dev, uuid);
    bus[0] = 0;
    g_owner = getpid();
    g_opened = 1;
    return 0;
}

int wp_sync(void) {
    WP_BEGIN();
    WP_OPENED();
    CALL(aclrtSynchronizeDevice);
    return 0;
}

uint64_t wp_base(void) {
    if (!g_mapped || (g_owner != 0 && getpid() != g_owner)) return 0;
    return (uint64_t)(uintptr_t)g_buf;
}

int wp_map(uint64_t bytes) {
    WP_BEGIN();
    WP_OPENED();
    if (g_mapped) { note(1, "the record buffer is already mapped"); return g_rc; }
    if (bytes == 0) { note(1, "the record buffer size must be positive"); return g_rc; }
    void *raw = NULL;
    int rc = p_aclrtMalloc(&raw, (size_t)bytes + WP_LINE, 0 /* HUGE_FIRST */);
    if (rc != 0) { note(rc, "aclrtMalloc returned %d", rc); return g_rc; }
    uintptr_t aligned = ((uintptr_t)raw + (WP_LINE - 1u)) & ~(uintptr_t)(WP_LINE - 1u);
    rc = p_aclrtMemset((void *)aligned, (size_t)bytes, 0, (size_t)bytes);
    if (rc != 0) {
        note(rc, "aclrtMemset returned %d", rc);
        /* Reverse order: the allocation is the only thing acquired so far. */
        int free_rc = p_aclrtFree(raw);
        if (free_rc != 0) note(free_rc, "aclrtFree returned %d in cleanup", free_rc);
        return g_rc;
    }
    g_raw = raw;
    g_buf = (void *)aligned;
    g_bytes = bytes;
    g_mapped = 1;
    return 0;
}

int wp_zero(void) {
    WP_BEGIN();
    WP_MAPPED();
    CALL(aclrtMemset, g_buf, (size_t)g_bytes, 0, (size_t)g_bytes);
    return 0;
}

int wp_read(void *host, uint64_t offset, uint64_t nbytes) {
    WP_BEGIN();
    WP_MAPPED();
    if (offset > g_bytes || nbytes > g_bytes - offset) {
        note(1, "read outside the record buffer");
        return g_rc;
    }
    CALL(aclrtMemcpy, host, (size_t)nbytes, (char *)g_buf + offset, (size_t)nbytes,
         1 /* DEVICE_TO_HOST */);
    return 0;
}

int wp_copy(void *host, uint64_t pointer, uint64_t nbytes) {
    WP_BEGIN();
    WP_OPENED();
    CALL(aclrtMemcpy, host, (size_t)nbytes, (void *)(uintptr_t)pointer, (size_t)nbytes,
         1 /* DEVICE_TO_HOST */);
    return 0;
}

/* The collector follows the whole application; there is no start/stop API to gate
 * here, so the marker handshake is a no-op that always succeeds. The engine bounds
 * the traced range with its own mark files. */
int wp_mark(int start) {
    WP_BEGIN();
    WP_OPENED();
    (void)start;
    return 0;
}

int wp_unmap(void) {
    WP_BEGIN();
    if (!g_mapped) return 0;
    void *raw = g_raw;
    g_raw = NULL;
    g_buf = NULL;
    g_bytes = 0;
    g_mapped = 0;
    CALL(aclrtFree, raw);
    return 0;
}

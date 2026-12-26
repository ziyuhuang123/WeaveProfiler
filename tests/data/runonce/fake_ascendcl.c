/* A stand-in device runtime for the ACL run-once core: every call succeeds unless
 * WP_FAKE_<CALL> names a return code, so a test can make one step fail and watch what
 * the core does about it. It says when memory is freed, so a test can see cleanup. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int rc_of(const char *name) {
    const char *value = getenv(name);
    return value ? atoi(value) : 0;
}

int aclInit(const char *config) { (void)config; return rc_of("WP_FAKE_INIT"); }
int aclrtSetDevice(int32_t device) {
    fprintf(stderr, "[fake runtime] set_device=%d\n", (int)device);
    return rc_of("WP_FAKE_SETDEVICE");
}
int aclrtGetDevice(int32_t *device) {
    static int calls;
    calls++;
    /* WP_FAKE_DEVICE is the device the target already chose (0 by default). */
    *device = (int32_t)rc_of("WP_FAKE_DEVICE");
    /* WP_FAKE_GETDEVICE_ONCE fails only the first call, so a test can watch the core
     * fall back to setting a device when none is chosen yet. */
    if (getenv("WP_FAKE_GETDEVICE_ONCE") && calls > 1) return 0;
    return rc_of("WP_FAKE_GETDEVICE");
}
int aclrtSynchronizeDevice(void) { return rc_of("WP_FAKE_SYNC"); }

int aclrtMalloc(void **pointer, size_t bytes, int policy) {
    (void)policy;
    *pointer = malloc(bytes);
    return rc_of("WP_FAKE_MALLOC");
}

int aclrtFree(void *pointer) {
    free(pointer);
    fprintf(stderr, "[fake runtime] free\n");
    return rc_of("WP_FAKE_FREE");
}

int aclrtMemset(void *pointer, size_t dest_max, int32_t value, size_t count) {
    (void)dest_max;
    memset(pointer, (int)value, count);
    return rc_of("WP_FAKE_MEMSET");
}

int aclrtMemcpy(void *dst, size_t dest_max, const void *src, size_t count, int kind) {
    (void)dest_max;
    if (kind != 2) return 99; /* ACL_MEMCPY_DEVICE_TO_HOST == 2 */
    memcpy(dst, src, count);
    return rc_of("WP_FAKE_MEMCPY");
}

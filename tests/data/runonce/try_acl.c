/* Exercises the ACL run-once core against the stand-in runtime: who owns a mapping,
 * what a failed step unwinds, and which error survives the unwind.
 *
 * Every call is sequenced into a local before printing: printf's argument evaluation
 * order is unspecified, so reading `ordinal` or wp_base() in the same call that mutates
 * them would capture pre-call state on compilers that evaluate right to left. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int wp_open(int *ordinal, char *uuid, char *bus);
int wp_map(uint64_t bytes);
int wp_zero(void);
int wp_read(void *host, uint64_t offset, uint64_t nbytes);
int wp_unmap(void);
uint64_t wp_base(void);
const char *wp_error(void);

int main(void) {
    int ordinal = -1;
    char uuid[33] = {0};
    char bus[32] = {0};
    int open_rc = wp_open(&ordinal, uuid, bus);
    printf("open=%d ordinal=%d uuid=%s\n", open_rc, ordinal, uuid);

    /* A step that fails after the allocation must free it and keep the FIRST error,
     * even when the free itself fails too. */
    setenv("WP_FAKE_MEMSET", "5", 1);
    setenv("WP_FAKE_FREE", "9", 1);
    int map_rc = wp_map(4096);
    printf("map_fail=%d msg=%s\n", map_rc, wp_error());
    unsetenv("WP_FAKE_MEMSET");
    unsetenv("WP_FAKE_FREE");
    int retry_rc = wp_map(4096);
    printf("map_retry=%d base_nonzero=%d\n", retry_rc, wp_base() != 0);
    fflush(stdout);

    /* A forked child inherits the mapping but must not clear, read or free it. */
    pid_t kid = fork();
    if (kid == 0) {
        int zero_rc = wp_zero();
        printf("child_zero=%d msg=%s\n", zero_rc, wp_error());
        char buf[16];
        printf("child_read=%d\n", wp_read(buf, 0, 16));
        printf("child_unmap=%d\n", wp_unmap());
        printf("child_base_zero=%d\n", wp_base() == 0);
        fflush(stdout);
        _exit(0);
    }
    int status = 0;
    waitpid(kid, &status, 0);

    /* The parent's mapping is untouched, and a read past its end is refused. */
    char buf[16];
    int parent_zero_rc = wp_zero();
    printf("parent_zero=%d base_nonzero=%d\n", parent_zero_rc, wp_base() != 0);
    int oob_rc = wp_read(buf, 4090, 32);
    printf("read_oob=%d msg=%s\n", oob_rc, wp_error());
    int unmap_rc = wp_unmap();
    printf("unmap=%d base_zero=%d\n", unmap_rc, wp_base() == 0);
    return 0;
}

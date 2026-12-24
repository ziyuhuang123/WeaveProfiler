/* Prints the physical-card uuid the ACL run-once core assigns one runtime ordinal,
 * so the engine's Python device identity and the compiled C mapping can be compared
 * byte for byte under the same environment. No device runtime is touched. */
#include <stdio.h>
#include <stdlib.h>

void wp_card_uuid(int ordinal, char *uuid);

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    char uuid[33] = {0};
    wp_card_uuid(atoi(argv[1]), uuid);
    printf("%s\n", uuid);
    return 0;
}

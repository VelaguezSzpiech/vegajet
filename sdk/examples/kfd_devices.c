/* SPDX-License-Identifier: AGPL-3.0-only */
/* Links only libvegajet-kfd; enumeration does not open device nodes. */
#include "vegajet/kfd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    vj_kfd_context *ctx = NULL;
    uint32_t count = 0;
    long expected = -1;
    if (argc == 3 && strcmp(argv[1], "--expect") == 0) {
        char *end = NULL;
        expected = strtol(argv[2], &end, 10);
        if (!end || *end || expected < 0 || (unsigned long)expected > UINT32_MAX) return 2;
    } else if (argc != 1) return 2;
    if (vj_kfd_init(&ctx) != VJ_KFD_OK || vj_kfd_devices(ctx, NULL, 0, &count) != VJ_KFD_OK) {
        fprintf(stderr, "KFD enumeration: %s\n", vj_kfd_last_error());
        if (ctx) (void)vj_kfd_shutdown(ctx);
        return 1;
    }
    vj_kfd_device_info *infos = count ? calloc(count, sizeof(*infos)) : NULL;
    if (count && !infos) { (void)vj_kfd_shutdown(ctx); return 1; }
    for (uint32_t i = 0; i < count; ++i) infos[i].struct_size = sizeof(*infos);
    if (vj_kfd_devices(ctx, infos, count, &count) != VJ_KFD_OK) {
        fprintf(stderr, "KFD info: %s\n", vj_kfd_last_error());
        free(infos); (void)vj_kfd_shutdown(ctx); return 1;
    }
    printf("KFD devices: %u\n", count);
    for (uint32_t i = 0; i < count; ++i)
        printf("device=%u simds=%u vram_bytes=%llu\n", infos[i].device_index,
               infos[i].simd_count, (unsigned long long)infos[i].vram_bytes);
    free(infos);
    if (vj_kfd_shutdown(ctx) != VJ_KFD_OK) return 1;
    if (expected >= 0 && count != (uint32_t)expected) return 1;
    puts("PASS standalone KFD C consumer");
    return 0;
}

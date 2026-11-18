/*
 * sweep_workload.c
 * Sweeps reuse distance / interval delays between AMX operations
 * to characterize the 5 power-gating performance stages.
 */

#include <stdio.h>
#include <stdlib.h>
#include "../common/amx_gem5.h"

int main(int argc, char *argv[]) {
    uint64_t wait_cycles = 1000;
    int defense_mode = 0;

    if (argc >= 2) {
        wait_cycles = strtoull(argv[1], NULL, 10);
    }
    if (argc >= 3) {
        defense_mode = atoi(argv[2]);
    }

    amx_init((amx_defense_mode_t)defense_mode);

    // Initial warm-up AMX invocation
    amx_execute_matmul();

    // Idle for the specified interval delay
    uint64_t start_idle = amx_rdtsc();
    uint64_t target_idle = start_idle + wait_cycles;
    while (amx_rdtsc() < target_idle) {
        __asm__ __volatile__("pause");
    }

    // Measure the subsequent AMX invocation
    amx_fence();
    uint64_t t_start = amx_rdtsc();
    amx_fence();

    uint64_t latency = amx_execute_matmul();

    amx_mfence();
    uint64_t t_end = amx_rdtsc();
    uint64_t measured_total = t_end - t_start;

    // Output: wait_cycles, reported_latency, measured_total_cycles, defense_mode
    printf("%lu,%lu,%lu,%d\n", wait_cycles, latency, measured_total, defense_mode);

    return 0;
}

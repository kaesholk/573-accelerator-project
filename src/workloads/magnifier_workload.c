/*
 * magnifier_workload.c
 * Demonstrates GateBleed as a microarchitectural magnifier:
 * A subtle 200-cycle timing difference (e.g. cache hit vs cache miss)
 * aligns with the AMX power-gate boundary (~1000 cycles).
 * If a cache miss occurs, the execution spills over the boundary,
 * tipping the AMX accelerator into Cold State 1 (600 cycles) or Cold State 2 (6,000 cycles),
 * magnifying a 200-cycle delay into a multi-thousand cycle delay!
 */

#include <stdio.h>
#include <stdlib.h>
#include "../common/amx_gem5.h"

int main(int argc, char *argv[]) {
    int cache_miss = 1;     // 1 = simulate cache miss (~200 cyc delay), 0 = cache hit (~10 cyc delay)
    int defense_mode = 0;

    if (argc >= 2) cache_miss = atoi(argv[1]);
    if (argc >= 3) defense_mode = atoi(argv[2]);

    amx_init((amx_defense_mode_t)defense_mode);

    // Initial warm AMX execution
    amx_execute_matmul();

    // Baseline delay tuned just below the 1000-cycle power-gating threshold
    // e.g. 900 cycles idle
    uint64_t base_idle = 900ULL;
    uint64_t microarch_delay = cache_miss ? 200ULL : 10ULL;
    uint64_t total_idle = base_idle + microarch_delay;

    uint64_t s = amx_rdtsc();
    while (amx_rdtsc() < s + total_idle) {
        __asm__ __volatile__("pause");
    }

    // Now execute subsequent AMX operation
    amx_fence();
    uint64_t t_start = amx_rdtsc();
    amx_fence();

    uint64_t latency = amx_execute_matmul();

    amx_mfence();
    uint64_t t_end = amx_rdtsc();
    uint64_t measured_total = t_end - t_start;

    // Output: cache_miss, microarch_delay, latency, measured_total, defense_mode
    printf("%d,%lu,%lu,%lu,%d\n", cache_miss, microarch_delay, latency, measured_total, defense_mode);

    return 0;
}

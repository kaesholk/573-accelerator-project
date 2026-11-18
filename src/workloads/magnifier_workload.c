/*
 * magnifier_workload.c
 * Demonstrates GateBleed as a microarchitectural magnifier:
 * A subtle 200-cycle timing difference (e.g. cache hit vs cache miss)
 * aligns with an AMX power-gate boundary (here PG3 -> PG4 at 10^8 idle cycles).
 * If a cache miss occurs, the idle time spills over the boundary,
 * tipping the AMX accelerator from Cold State 3 (9,000 cycles) into Cold State 4 (20,000 cycles),
 * magnifying a 200-cycle delay into an 11,000-cycle difference!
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

    // Baseline delay tuned just below the PG3 -> PG4 boundary (10^8 idle cycles), where the
    // model's largest single jump lives (9,000 -> 20,000 cyc = 11,000 cycle difference).
    // The previous 900-cycle base only crossed the Warm -> PG1 boundary (50 -> 600 cyc).
    // 150 cycles of margin is sized for a quiet machine; real TSC/pause jitter may exceed it.
    uint64_t base_idle = 100000000ULL - 150ULL;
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

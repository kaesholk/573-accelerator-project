/*
 * early_exit_workload.c
 * Simulates an early-exit neural network (e.g. BranchyNet / MSDNet).
 * Members (training set) have high confidence and exit early.
 * Non-members have lower confidence and execute the full path.
 * Immediately after the model executes, an AMX probe instruction is timed.
 */

#include <stdio.h>
#include <stdlib.h>
#include "../common/amx_gem5.h"

int main(int argc, char *argv[]) {
    int is_member = 1;        // 1 = member (early exit), 0 = non-member (full path)
    int skipped_layers = 4;   // 1, 2, 3, or 4 layers skipped
    int defense_mode = 0;

    if (argc >= 2) is_member = atoi(argv[1]);
    if (argc >= 3) skipped_layers = atoi(argv[2]);
    if (argc >= 4) defense_mode = atoi(argv[3]);

    amx_init((amx_defense_mode_t)defense_mode);

    // Initial warm AMX usage at early layer
    amx_execute_matmul();

    if (is_member) {
        // High confidence: exit early!
        // AMX is left idle during the skipped layer window.
        // The rest of the inference window completes on CPU.
        uint64_t idle_window = (uint64_t)skipped_layers * 3000ULL;
        uint64_t start_idle = amx_rdtsc();
        while (amx_rdtsc() < start_idle + idle_window) {
            __asm__ __volatile__("pause");
        }
    } else {
        // Low confidence: full path taken!
        // AMX is executed regularly across all remaining layers.
        for (int l = 0; l < skipped_layers; l++) {
            uint64_t gap = 3000ULL;
            uint64_t s = amx_rdtsc();
            while (amx_rdtsc() < s + gap) {
                __asm__ __volatile__("pause");
            }
            amx_execute_matmul();
        }
    }

    // Now, attacker / subsequent process executes an AMX probe
    amx_fence();
    uint64_t t_start = amx_rdtsc();
    amx_fence();

    uint64_t probe_latency = amx_execute_matmul();

    amx_mfence();
    uint64_t t_end = amx_rdtsc();
    uint64_t probe_measured = t_end - t_start;

    // Output: is_member, skipped_layers, defense_mode, probe_latency, probe_measured
    printf("%d,%d,%d,%lu,%lu\n", is_member, skipped_layers, defense_mode, probe_latency, probe_measured);

    return 0;
}

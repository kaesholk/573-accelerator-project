/*
 * moe_workload.c
 * Simulates conditional expert execution in a heterogeneous Mixture of Experts (MoE)
 * model (e.g. Mixtral HF / DeepSpeed MoE).
 * Measures timing differences between activating Expert 1 (high capacity) vs Expert 2 (low capacity).
 */

#include <stdio.h>
#include <stdlib.h>
#include "../common/amx_gem5.h"

void execute_expert(int expert_id, int layer_gap, int defense_mode) {
    int expert1_layers = 24;
    int expert2_layers = 24 - layer_gap;
    int layers = (expert_id == 1) ? expert1_layers : expert2_layers;

    for (int l = 0; l < layers; l++) {
        amx_execute_matmul();
        // Simulate intra-layer computation
        for (volatile int i = 0; i < 50; i++) {}
    }

    if (defense_mode == DEFENSE_COMPILER_PADDING) { // Compiler Dummy Padding (was mode 5, which collided with DEFENSE_RESET_ON_SWITCH)
        // Pad the remaining layers for expert 2 with dummy AMX ops
        if (expert_id == 2) {
            for (int l = 0; l < layer_gap; l++) {
                amx_execute_matmul();
                for (volatile int i = 0; i < 50; i++) {}
            }
        }
    }
}

int main(int argc, char *argv[]) {
    int expert_id = 1;     // 1 = High capacity, 2 = Low capacity
    int layer_gap = 8;     // Difference in layers (2 to 14)
    int defense_mode = 0;  // 0 = none, 1 = always warm, 7 = compiler padding (see amx_defense_mode_t)

    if (argc >= 2) expert_id = atoi(argv[1]);
    if (argc >= 3) layer_gap = atoi(argv[2]);
    if (argc >= 4) defense_mode = atoi(argv[3]);

    amx_init((amx_defense_mode_t)defense_mode);

    // Initial warm state before dispatch
    amx_execute_matmul();

    amx_fence();
    uint64_t t_start = amx_rdtsc();
    amx_fence();

    execute_expert(expert_id, layer_gap, defense_mode);

    amx_mfence();
    uint64_t t_end = amx_rdtsc();
    uint64_t total_cycles = t_end - t_start;

    // Output: expert_id, layer_gap, defense_mode, total_cycles
    printf("%d,%d,%d,%lu\n", expert_id, layer_gap, defense_mode, total_cycles);

    return 0;
}

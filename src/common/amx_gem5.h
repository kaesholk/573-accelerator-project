#ifndef AMX_GEM5_H
#define AMX_GEM5_H

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <x86intrin.h>

#ifdef USE_GEM5_M5OPS
#include <gem5/m5ops.h>
#endif

/*
 * AMX Power Gating Constants (Calibrated to Intel Xeon Gold 5420+ Sapphire Rapids)
 * As characterized in GATEBLEED (arXiv:2507.17033)
 */
#define AMX_LATENCY_WARM        50ULL     // Warm state (0 - 1,000 cycles idle)
#define AMX_LATENCY_PG1         600ULL    // Cold State 1 (1,000 - 10,000 cycles idle)
#define AMX_LATENCY_PG2         6000ULL   // Cold State 2 (10,000 - 1,000,000 cycles idle)
#define AMX_LATENCY_PG3         9000ULL   // Cold State 3 (1,000,000 - 100,000,000 cycles idle)
#define AMX_LATENCY_PG4         20000ULL  // Cold State 4 (> 100,000,000 cycles idle)

#define AMX_THRESH_PG1          1000ULL
#define AMX_THRESH_PG2          10000ULL
#define AMX_THRESH_PG3          1000000ULL
#define AMX_THRESH_PG4          100000000ULL

/*
 * Defense Modes
 */
typedef enum {
    DEFENSE_NONE = 0,               // Standard staged power gating (Vulnerable)
    DEFENSE_ALWAYS_WARM = 1,        // Always warm (lock stage 0, 12% power penalty)
    DEFENSE_ALWAYS_COLD = 2,        // Always cold (lock stage 4, 35% latency penalty)
    DEFENSE_STAGE_LOCK_PG1 = 3,     // Lock stage 1 (600 cycle delay, 8.1% power penalty)
    DEFENSE_STAGE_LOCK_PG2 = 4,     // Lock stage 2 (6000 cycle delay, 5.0% power penalty)
    DEFENSE_RESET_ON_SWITCH = 5,    // Reset to PG4 on context switch (OS-level mitigation)
    DEFENSE_MICROCODE_FIXED = 6,    // Fixed padded latency for every TMUL
    DEFENSE_COMPILER_PADDING = 7    // Software-only: workload pads non-selected paths with dummy AMX ops.
                                    // The hardware latency model treats this as unmitigated (see amx_compute_latency).
} amx_defense_mode_t;

typedef struct {
    uint64_t last_amx_cycle;
    amx_defense_mode_t defense;
    uint32_t current_stage;
    uint64_t total_invocations;
    uint64_t stage_counts[5];
    uint64_t total_penalty_cycles;
    bool initialized;
} amx_state_tracker_t;

static inline uint64_t amx_rdtsc(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

static inline void amx_fence(void) {
    __asm__ __volatile__("lfence" ::: "memory");
}

static inline void amx_mfence(void) {
    __asm__ __volatile__("mfence" ::: "memory");
}

/*
 * Compute the AMX execution latency based on idle interval and active defense
 */
static inline uint64_t amx_compute_latency(uint64_t idle_cycles, amx_defense_mode_t defense, uint32_t *stage_out) {
    uint32_t stage = 0;
    uint64_t latency = AMX_LATENCY_WARM;

    if (defense == DEFENSE_ALWAYS_WARM) {
        if (stage_out) *stage_out = 0;
        return AMX_LATENCY_WARM;
    }
    if (defense == DEFENSE_ALWAYS_COLD) {
        if (stage_out) *stage_out = 4;
        return AMX_LATENCY_PG4;
    }
    if (defense == DEFENSE_STAGE_LOCK_PG1) {
        if (stage_out) *stage_out = 1;
        return AMX_LATENCY_PG1;
    }
    if (defense == DEFENSE_STAGE_LOCK_PG2) {
        if (stage_out) *stage_out = 2;
        return AMX_LATENCY_PG2;
    }
    if (defense == DEFENSE_MICROCODE_FIXED) {
        if (stage_out) *stage_out = 0;
        return 1000ULL; // Standardized fixed TMUL latency
    }

    // Standard unmitigated staged power gating
    if (idle_cycles >= AMX_THRESH_PG4) {
        stage = 4;
        latency = AMX_LATENCY_PG4;
    } else if (idle_cycles >= AMX_THRESH_PG3) {
        stage = 3;
        latency = AMX_LATENCY_PG3;
    } else if (idle_cycles >= AMX_THRESH_PG2) {
        stage = 2;
        latency = AMX_LATENCY_PG2;
    } else if (idle_cycles >= AMX_THRESH_PG1) {
        stage = 1;
        latency = AMX_LATENCY_PG1;
    } else {
        stage = 0;
        latency = AMX_LATENCY_WARM;
    }

    if (stage_out) *stage_out = stage;
    return latency;
}

/*
 * Global tracker instance for simulation workloads
 */
static amx_state_tracker_t g_amx_tracker = {
    .last_amx_cycle = 0,
    .defense = DEFENSE_NONE,
    .current_stage = 4, // Initial cold boot
    .total_invocations = 0,
    .stage_counts = {0, 0, 0, 0, 0},
    .total_penalty_cycles = 0,
    .initialized = true
};

static inline void amx_init(amx_defense_mode_t defense) {
    g_amx_tracker.last_amx_cycle = 0;
    g_amx_tracker.defense = defense;
    g_amx_tracker.current_stage = 4;
    g_amx_tracker.total_invocations = 0;
    for (int i = 0; i < 5; i++) g_amx_tracker.stage_counts[i] = 0;
    g_amx_tracker.total_penalty_cycles = 0;
    g_amx_tracker.initialized = true;
}

static inline void amx_context_switch_event(void) {
    if (g_amx_tracker.defense == DEFENSE_RESET_ON_SWITCH) {
        // OS resets AMX accelerator state to cold state 4
        g_amx_tracker.last_amx_cycle = 0;
        g_amx_tracker.current_stage = 4;
    }
}

/*
 * Execute an AMX Matrix Multiply (TDPBSSD) with cycle-accurate latency injection
 */
static inline uint64_t amx_execute_matmul(void) {
    uint64_t now = amx_rdtsc();
    uint64_t idle_cycles = 0;
    
    if (g_amx_tracker.last_amx_cycle != 0 && now > g_amx_tracker.last_amx_cycle) {
        idle_cycles = now - g_amx_tracker.last_amx_cycle;
    } else if (g_amx_tracker.last_amx_cycle == 0) {
        idle_cycles = AMX_THRESH_PG4 + 1; // Initial cold state
    }

    uint32_t stage = 0;
    uint64_t latency = amx_compute_latency(idle_cycles, g_amx_tracker.defense, &stage);

    g_amx_tracker.total_invocations++;
    g_amx_tracker.stage_counts[stage]++;
    g_amx_tracker.total_penalty_cycles += (latency - AMX_LATENCY_WARM);
    g_amx_tracker.current_stage = 0; // State transitions to warm after execution

#ifdef USE_GEM5_M5OPS
    // In gem5, stall the CPU pipeline for the exact latency cycles using m5_quiesce_cycle
    if (latency > 0) {
        m5_quiesce_cycle(latency);
    }
#else
    // In standalone emulation, perform busy loop or assembly delay calibrated to latency
    uint64_t target = amx_rdtsc() + latency;
    while (amx_rdtsc() < target) {
        __asm__ __volatile__("pause");
    }
#endif

    g_amx_tracker.last_amx_cycle = amx_rdtsc();
    return latency;
}

#endif // AMX_GEM5_H

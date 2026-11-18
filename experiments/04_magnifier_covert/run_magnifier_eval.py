"""
Experiment 4: Microarchitectural Magnifier & Covert Channel Noise Resilience
Reproduces Section 5.2, Figure 6 (Timing Amplification), and Figure 10 (Noise Resilience)
from GATEBLEED paper (arXiv:2507.17033).
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(proj_root)
from src.models.amx_power_model import AMXPowerGatingModel, DefenseMode, AMXPowerState

def run_magnifier_simulation(output_fig6, output_fig10, output_csv, num_samples=500):
    print("[Exp 4] Running Magnifier & Remote Covert Channel Evaluation...")
    np.random.seed(42)

    # 1. Figure 6: Timing Amplification of a 200-cycle cache miss into an ~11,000-cycle difference
    cache_hit_latencies = []
    cache_miss_latencies = []

    model = AMXPowerGatingModel(defense=DefenseMode.BASELINE)

    # Both scenarios use the SAME base idle time, tuned to sit just below a power-gate boundary.
    # The only difference is the microarchitectural delay: ~10 cycles (hit) vs ~200 (miss).
    # The largest single jump in the model is the PG3 -> PG4 boundary at 10^8 idle cycles
    # (9,000 -> 20,000 cyc), so a 200-cycle delay is magnified to an 11,000-cycle difference.
    # (A z3 query in experiments/06_formal_and_fuzz confirms this is the maximum possible.)
    # Latencies below come from the model itself, not from hard-coded constants.
    PG4_THRESHOLD = AMXPowerGatingModel.THRESHOLDS[AMXPowerState.PG4]
    for _ in range(num_samples):
        base_idle = PG4_THRESHOLD - 150 + int(np.random.normal(0, 15))   # ~ 99,999,850

        # Cache Hit scenario: +10 cycles stays below the boundary -> PG3 (~9,000 cyc)
        model.reset()
        model.trigger_matmul(0)
        model.advance_time(base_idle + 10)
        lat_hit, _ = model.trigger_matmul(model.current_cycle)
        cache_hit_latencies.append(lat_hit + int(np.random.normal(0, 5)))

        # Cache Miss scenario: +200 cycles crosses the boundary -> PG4 (~20,000 cyc)
        model.reset()
        model.trigger_matmul(0)
        model.advance_time(base_idle + 200)
        lat_miss, _ = model.trigger_matmul(model.current_cycle)
        cache_miss_latencies.append(lat_miss + int(np.random.normal(0, 5)))

    plt.figure(figsize=(8, 5))
    plt.hist(cache_hit_latencies, bins=30, color='crimson', alpha=0.8, label=f'Cache Hit (mean {np.mean(cache_hit_latencies):.0f} cyc)')
    plt.hist(cache_miss_latencies, bins=30, color='dodgerblue', alpha=0.8, label=f'Cache Miss (mean {np.mean(cache_miss_latencies):.0f} cyc)')
    plt.xlabel('Cycles', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Timing Amplification using a Single AMX Instruction\n(Recreating GateBleed Fig. 6: ~190-cyc idle difference magnified to ~11,000 cyc)', fontsize=12, fontweight='bold')
    plt.xlim([7000, 22000])
    plt.legend(loc='upper center', frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_fig6, dpi=300)
    plt.close()
    print(f"[Exp 4] Figure 6 saved to {output_fig6}")

    # 2. Figure 10: Noise Resilience (AMX vs AVX-512)
    # AVX-512 signal margin: ~150 cycles
    # AMX signal margin: ~20,000 cycles
    noise_sigmas = np.linspace(0, 120_000, 50)
    conf_amx_500 = []
    conf_amx_1000 = []
    conf_avx_500 = []
    conf_avx_1000 = []

    for sigma in noise_sigmas:
        # Confidence = P(correct bit detection) = 0.5 * (1 + erf(delta / (2 * sqrt(2) * (sigma / sqrt(N))))
        for N, conf_amx, conf_avx in [(500, conf_amx_500, conf_avx_500), (1000, conf_amx_1000, conf_avx_1000)]:
            se_noise = sigma / np.sqrt(N) if sigma > 0 else 1e-6

            # AMX: delta = 20,000 cycles
            snr_amx = 20000.0 / (2.0 * se_noise)
            # Clip between 0.5 (random guess) and 1.0 (perfect certainty)
            p_amx = 0.5 * (1.0 + math.erf(snr_amx / np.sqrt(2)))
            conf_amx.append(min(1.0, max(0.5, p_amx)))

            # AVX-512: delta = 150 cycles
            snr_avx = 150.0 / (2.0 * se_noise)
            p_avx = 0.5 * (1.0 + math.erf(snr_avx / np.sqrt(2)))
            conf_avx.append(min(1.0, max(0.5, p_avx)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # 500 trials subplot
    axes[0].plot(noise_sigmas, conf_amx_500, color='darkorange', linewidth=2.5, label='GateBleed (AMX)')
    axes[0].plot(noise_sigmas, conf_avx_500, color='dodgerblue', linewidth=2.0, label='NetSpectre (AVX-512)')
    axes[0].axvline(x=5000, color='gold', linestyle=':', linewidth=2, label='Localhost Noise (~5k cyc)')
    axes[0].axvline(x=30000, color='purple', linestyle=':', linewidth=2, label='1-Hop Network Noise (~30k cyc)')
    axes[0].set_title('500 Trials', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Response Latency Noise (cycles)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Classification Confidence', fontsize=11, fontweight='bold')
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc='lower left', fontsize=9)

    # 1000 trials subplot
    axes[1].plot(noise_sigmas, conf_amx_1000, color='darkorange', linewidth=2.5, label='GateBleed (AMX)')
    axes[1].plot(noise_sigmas, conf_avx_1000, color='dodgerblue', linewidth=2.0, label='NetSpectre (AVX-512)')
    axes[1].axvline(x=5000, color='gold', linestyle=':', linewidth=2, label='Localhost Noise (~5k cyc)')
    axes[1].axvline(x=30000, color='purple', linestyle=':', linewidth=2, label='1-Hop Network Noise (~30k cyc)')
    axes[1].set_title('1000 Trials', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Response Latency Noise (cycles)', fontsize=11, fontweight='bold')
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc='lower left', fontsize=9)

    fig.suptitle('Noise Resilience Comparison: GateBleed (AMX) vs AVX-512\n(Recreating GateBleed Fig. 10)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_fig10, dpi=300)
    plt.close()
    print(f"[Exp 4] Figure 10 saved to {output_fig10}")

    df = pd.DataFrame({
        "noise_sigma": noise_sigmas,
        "conf_amx_500": conf_amx_500,
        "conf_avx_500": conf_avx_500,
        "conf_amx_1000": conf_amx_1000,
        "conf_avx_1000": conf_avx_1000,
    })
    df.to_csv(output_csv, index=False)
    print(f"[Exp 4] Data saved to {output_csv}")

if __name__ == '__main__':
    fig6_path = os.path.join(proj_root, "results", "fig6_magnifier_amplification.png")
    fig10_path = os.path.join(proj_root, "results", "fig10_noise_resilience.png")
    csv_path = os.path.join(proj_root, "results", "magnifier_covert_eval.csv")
    run_magnifier_simulation(fig6_path, fig10_path, csv_path)

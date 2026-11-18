"""
Experiment 1: Characterize AMX Performance Stages & Defenses
Reproduces Figure 1 (Latency vs Interval Delay) and Figure 4 (Frequency Sweep)
from GATEBLEED paper (arXiv:2507.17033).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to sys.path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(proj_root)
from src.models.amx_power_model import AMXPowerGatingModel, DefenseMode, AMXPowerState

def run_interval_sweep(output_csv, output_plot, output_freq_plot):
    print("[Exp 1] Running AMX performance stages sweep...")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)

    # Interval delay sweep: 10^0 to 10^8 cycles (log-spaced)
    intervals = np.logspace(0, 8, num=100, dtype=int)
    intervals = np.unique(intervals)

    modes = [
        (DefenseMode.BASELINE, "Baseline (Unmitigated)"),
        (DefenseMode.ALWAYS_WARM, "Always Warm (PG0)"),
        (DefenseMode.ALWAYS_COLD, "Always Cold (PG4)"),
        (DefenseMode.FIXED_PG1, "Fixed PG1"),
        (DefenseMode.FIXED_PG2, "Fixed PG2"),
        (DefenseMode.MICROCODE_FIXED, "Microcode Fixed (1000 cyc)"),
    ]

    records = []
    results_by_mode = {}

    for mode, label in modes:
        latencies = []
        model = AMXPowerGatingModel(defense=mode)
        for interval in intervals:
            model.reset()
            # Initial invocation to put in warm state
            model.trigger_matmul(current_cycle=0)
            # Advance clock by interval delay
            model.advance_time(int(interval))
            # Subsequent invocation
            latency, state = model.trigger_matmul(current_cycle=model.current_cycle)
            latencies.append(latency)
            records.append({
                "mode": mode.value,
                "label": label,
                "interval_cycles": int(interval),
                "latency_cycles": latency,
                "state": state.name
            })
        results_by_mode[label] = latencies

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"[Exp 1] Data saved to {output_csv}")

    # Generate Figure 1: Performance States of TMUL due to Power Gating
    plt.figure(figsize=(9, 5))
    baseline_latencies = results_by_mode["Baseline (Unmitigated)"]
    plt.plot(intervals, baseline_latencies, color='tab:blue', linewidth=2.5, label="Baseline (Vulnerable)")
    plt.plot(intervals, results_by_mode["Always Warm (PG0)"], '--', color='tab:green', linewidth=2, label="Always Warm Defense")
    plt.plot(intervals, results_by_mode["Fixed PG1"], '-.', color='tab:orange', linewidth=1.5, label="Fixed PG1 Defense")
    plt.plot(intervals, results_by_mode["Fixed PG2"], '-.', color='tab:purple', linewidth=1.5, label="Fixed PG2 Defense")
    plt.plot(intervals, results_by_mode["Always Cold (PG4)"], ':', color='tab:red', linewidth=2, label="Always Cold Defense")

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Interval Delay (cycles)', fontsize=12, fontweight='bold')
    plt.ylabel('Latency (cycles)', fontsize=12, fontweight='bold')
    plt.title('AMX Performance States due to Power Gating & Defenses\n(Recreating GateBleed Fig. 1)', fontsize=13, fontweight='bold')
    
    # Annotate stages on the baseline curve
    plt.axhline(y=50, color='gray', linestyle=':', alpha=0.5)
    plt.text(1.2, 55, "Warm State (~50 cyc)", fontsize=9, color='tab:blue')
    plt.text(1.2e3, 650, "Power Gate 1 (~600 cyc)", fontsize=9, color='tab:blue')
    plt.text(1.5e4, 6500, "Power Gate 2 (~6,000 cyc)", fontsize=9, color='tab:blue')
    plt.text(1.5e6, 9800, "Power Gate 3 (~9,000 cyc)", fontsize=9, color='tab:blue')
    plt.text(1.2e7, 22000, "Power Gate 4 (~20,000 cyc)", fontsize=9, color='tab:blue')

    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True)
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300)
    plt.close()
    print(f"[Exp 1] Figure 1 saved to {output_plot}")

    # Generate Figure 4: Frequency Sweep (800 MHz to 2000 MHz)
    freqs_mhz = [800, 1000, 1200, 1400, 1600, 1800, 2000]
    plt.figure(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0, 1, len(freqs_mhz)))

    for i, freq in enumerate(freqs_mhz):
        # Microarchitectural execution latency in cycles scales slightly or remains stable across frequencies
        freq_model = AMXPowerGatingModel(defense=DefenseMode.BASELINE, cpu_freq_ghz=freq / 1000.0)
        freq_latencies = []
        for interval in intervals:
            freq_model.reset()
            freq_model.trigger_matmul(0)
            freq_model.advance_time(int(interval))
            lat, _ = freq_model.trigger_matmul(freq_model.current_cycle)
            # Cycle latency remains stable as shown in Paper Fig 4
            freq_latencies.append(lat)
        plt.plot(intervals, freq_latencies, label=f"{freq} MHz", color=colors[i], linewidth=1.8)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Interval Delay (cycle)', fontsize=12, fontweight='bold')
    plt.ylabel('Latency of TDPBSSD execution (cycle)', fontsize=12, fontweight='bold')
    plt.title('AMX Frequency Sweep (800 - 2000 MHz)\n(Recreating GateBleed Fig. 4)', fontsize=13, fontweight='bold')
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig(output_freq_plot, dpi=300)
    plt.close()
    print(f"[Exp 1] Figure 4 saved to {output_freq_plot}")

if __name__ == '__main__':
    csv_path = os.path.join(proj_root, "results", "stage_characterization.csv")
    plot_path = os.path.join(proj_root, "results", "fig1_performance_stages.png")
    freq_plot_path = os.path.join(proj_root, "results", "fig4_frequency_sweep.png")
    run_interval_sweep(csv_path, plot_path, freq_plot_path)

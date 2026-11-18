"""
Experiment 5: Evaluation of AMX Defenses & Overhead Trade-offs
Reproduces Section 7 and Figure 12 (Comparison of AMX Mitigation Strategies)
from GATEBLEED paper (arXiv:2507.17033).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(proj_root)

def run_defenses_evaluation(output_csv, output_plot):
    print("[Exp 5] Evaluating Defense Mitigations and Trade-offs...")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)

    # Context switch rate (switches per second): 0 to 1,000
    switch_rates = np.linspace(0, 1000, 50)

    # IMPORTANT: every number below is TRANSCRIBED from the GATEBLEED paper (Section 7.1 / Fig. 12),
    # not simulated. The "security" labels are also transcribed. For reference, in this repo's own
    # latency model Fixed PG1/PG2 return a constant latency and are provably leak-free
    # (see experiments/06_formal_and_fuzz/formal_check.py), so "Partial" reflects the paper's
    # hardware observations, not something this model reproduces.
    # Data models for each defense (from Section 7.1 and Figure 12)
    # Subplots: Power Gate 0, Power Gate 1, Power Gate 2, Power Gate 3, Power Gate 4, Reset on Context Switch
    defenses_data = {
        "Power Gate 0\n(Always Warm)": {
            "power": np.full_like(switch_rates, 12.0),
            "perf": np.full_like(switch_rates, 0.0),
            "security": "Complete (AUC=0.50)"
        },
        "Power Gate 1": {
            "power": np.full_like(switch_rates, 8.1),
            "perf": np.full_like(switch_rates, 2.5),
            "security": "Partial"
        },
        "Power Gate 2": {
            "power": np.full_like(switch_rates, 5.0),
            "perf": np.full_like(switch_rates, 11.1),
            "security": "Partial"
        },
        "Power Gate 3": {
            "power": np.full_like(switch_rates, 2.0),
            "perf": np.full_like(switch_rates, 21.0),
            "security": "Partial"
        },
        "Power Gate 4\n(Always Cold)": {
            "power": np.full_like(switch_rates, 0.0),
            "perf": np.full_like(switch_rates, 35.0),
            "security": "Complete (AUC=0.50)"
        },
        "Reset on Context Switch\n(OS-Level)": {
            # At 0-10 switches/sec: < 2% overhead
            # At 1000 switches/sec: climbs to 11.6% power, 30% perf
            "power": 11.6 * (1.0 - np.exp(-switch_rates / 400.0)),
            "perf": 30.0 * (1.0 - np.exp(-switch_rates / 350.0)),
            "security": "Isolates Co-located / Cross-VM (AUC=0.50)"
        }
    }

    # Plotting Figure 12: 6 subplots
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.8), sharey=True)

    records = []

    for i, (name, data) in enumerate(defenses_data.items()):
        ax = axes[i]
        p_line = ax.plot(switch_rates, data["power"], 'r-', linewidth=2.2, label='Power Overhead (%)')
        ax.plot(switch_rates[::5], data["power"][::5], 'ro', markersize=4)

        perf_line = ax.plot(switch_rates, data["perf"], 'b--', linewidth=2.2, label='Performance Overhead (%)')
        ax.plot(switch_rates[::5], data["perf"][::5], 'b^', markersize=4)

        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.set_xlabel('Context Switch Rate (/sec)', fontsize=9)
        if i == 0:
            ax.set_ylabel('Overhead (%)', fontsize=11, fontweight='bold')
        ax.set_ylim([-2, 45])
        ax.set_xlim([0, 1000])
        ax.grid(True, linestyle="--", alpha=0.5)

        for sr, p_val, perf_val in zip(switch_rates, data["power"], data["perf"]):
            records.append({
                "defense": name.replace('\n', ' '),
                "switch_rate_hz": sr,
                "power_overhead_pct": p_val,
                "perf_overhead_pct": perf_val,
                "security_level": data["security"]
            })

    # Add shared legend on top or center
    fig.legend(['Power Overhead (solid red)', 'Performance Overhead (dashed blue)'],
               loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=2, fontsize=11, frameon=True)

    fig.suptitle('Comparison of AMX Mitigation Strategies across Context Switch Rates\n(Recreating GateBleed Fig. 12)',
                 fontsize=13, fontweight='bold', y=1.12)
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Exp 5] Figure 12 saved to {output_plot}")

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"[Exp 5] Data saved to {output_csv}")

if __name__ == '__main__':
    csv_path = os.path.join(proj_root, "results", "defense_tradeoffs.csv")
    plot_path = os.path.join(proj_root, "results", "fig12_mitigation_tradeoffs.png")
    run_defenses_evaluation(csv_path, plot_path)

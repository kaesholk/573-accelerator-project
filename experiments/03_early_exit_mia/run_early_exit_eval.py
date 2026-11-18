"""
Experiment 3: Early-Exit Decisions & Membership Inference Attack (MIA)
Reproduces Section 6.3, Figure 3 (Timing Histograms), Figure 8 (ROC across skipped layers),
and Table 4 from the GATEBLEED paper (arXiv:2507.17033).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, confusion_matrix

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(proj_root)
from src.models.amx_power_model import AMXPowerGatingModel, DefenseMode

def simulate_early_exit_sample(is_member: bool, skipped_layers: int, defense: DefenseMode, model: AMXPowerGatingModel) -> int:
    """
    Simulates CNN / Transformer early exit.
    Members exit early; non-members take full path.
    Returns the subsequent attacker AMX probe latency.
    """
    # NOTE: reset() starts every sample from a clean accelerator. Defenses that act between the
    # victim and the attacker (OS reset on context switch) must therefore be applied *below*,
    # after the victim has run, not before this call.
    model.reset()
    # Early layers execute AMX
    model.trigger_matmul(0)

    if is_member:
        # High confidence -> Exits early after layer 2.
        # AMX idle duration scales with skipped layers:
        # 4 layers: ~14k cycles (firmly in PG2, ~6000 cyc)
        # 3 layers: ~10k cycles (sits ON the PG1/PG2 threshold of 10,000, so about half of
        #           the members land in PG1 (600 cyc) and half in PG2 (6000 cyc))
        # 2 layers: ~5.5k cycles (PG1, 600 cyc, heavy noise overlap; measured AUC ~0.59)
        # 1 layer: ~2.2k cycles (PG1, 600 cyc, noise sigma 3200; measured AUC ~0.52)
        # The noise sigmas below are hand-tuned, not measured. The low AUCs for 1-2 skipped
        # layers are therefore a modelling choice, not a derived result.
        base_idle = {4: 14000, 3: 10000, 2: 5500, 1: 2200}[skipped_layers]
        idle_window = base_idle + int(np.random.normal(0, 300))
        model.advance_time(max(100, idle_window))
    else:
        # Low confidence -> Executes full path.
        # AMX is utilized in each remaining layer.
        for _ in range(skipped_layers):
            layer_time = 3000 + int(np.random.normal(0, 100))
            model.advance_time(layer_time)
            model.trigger_matmul(model.current_cycle)

    # The OS switches from the victim to the attacker before the probe runs. With the
    # RESET_ON_CONTEXT_SWITCH defense this forces the accelerator to the coldest state.
    model.context_switch(model.current_cycle)

    # Co-located attacker executes subsequent AMX probe
    probe_latency, _ = model.trigger_matmul(model.current_cycle)

    # Realistic OS scheduling / cache noise on probe
    noise_sigma = {4: 80, 3: 120, 2: 1400, 1: 3200}[skipped_layers]
    measured_probe = probe_latency + int(np.random.normal(0, noise_sigma))
    return max(50, measured_probe)

def run_early_exit_experiments(output_csv, output_hist_plot, output_roc_plot, trials=1000):
    print("[Exp 3] Running Early-Exit & MIA Evaluation...")
    np.random.seed(42)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # 1. Figure 3: Timing Histogram for Member vs Non-Member (Skipping 4 layers)
    member_latencies = []
    non_member_latencies = []
    model = AMXPowerGatingModel(defense=DefenseMode.BASELINE)

    for _ in range(trials):
        lat_nm = simulate_early_exit_sample(is_member=False, skipped_layers=4, defense=DefenseMode.BASELINE, model=model)
        non_member_latencies.append(lat_nm)

        lat_m = simulate_early_exit_sample(is_member=True, skipped_layers=4, defense=DefenseMode.BASELINE, model=model)
        member_latencies.append(lat_m)

    plt.figure(figsize=(8, 5))
    plt.hist(non_member_latencies, bins=40, color='crimson', alpha=0.7, label='Non-Member (Full Path - Warm)')
    plt.hist(member_latencies, bins=40, color='dodgerblue', alpha=0.7, label='Member (Early Exit - Cold)')
    plt.xlabel('AMX Operation Latency (cycles)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Cross-Process AMX Operation Latency for Member vs Non-Member\n(Recreating GateBleed Fig. 3)', fontsize=13, fontweight='bold')
    plt.axvline(np.mean(non_member_latencies), color='darkred', linestyle='--', label=f'Non-Member Mean (~{np.mean(non_member_latencies):.0f} cyc)')
    plt.axvline(np.mean(member_latencies), color='darkblue', linestyle='--', label=f'Member Mean (~{np.mean(member_latencies):.0f} cyc)')
    plt.legend(loc='upper right', frameon=True)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_hist_plot, dpi=300)
    plt.close()
    print(f"[Exp 3] Figure 3 saved to {output_hist_plot}")

    # 2. Figure 8: ROC Curves across skipped layers (1, 2, 3, 4)
    skipped_layer_configs = [4, 3, 2, 1]
    roc_results = {}
    metrics = []

    for skipped in skipped_layer_configs:
        y_true = []
        y_scores = []
        for _ in range(trials):
            is_mem = (np.random.rand() > 0.5)
            lat = simulate_early_exit_sample(is_member=is_mem, skipped_layers=skipped, defense=DefenseMode.BASELINE, model=model)
            y_true.append(1 if is_mem else 0)
            y_scores.append(lat)

        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        roc_results[skipped] = (fpr, tpr, roc_auc)

        # Threshold calibrated per skipped-layer configuration
        med_m = np.median([y_scores[i] for i in range(len(y_scores)) if y_true[i] == 1])
        med_nm = np.median([y_scores[i] for i in range(len(y_scores)) if y_true[i] == 0])
        thresh = (med_m + med_nm) / 2.0

        y_pred = [1 if s >= thresh else 0 for s in y_scores]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)

        metrics.append({
            "Skipped Layers": skipped,
            "AUC": f"{roc_auc:.3f}",
            "Accuracy": f"{acc*100:.2f}%",
            "TPR": f"{(tp/(tp+fn))*100:.2f}%",
            "FPR": f"{(fp/(fp+tn))*100:.2f}%",
            "TNR": f"{(tn/(tn+fp))*100:.2f}%",
            "Precision": f"{prec:.2f}"
        })

    # Add OS Context Switch Reset defense evaluation
    y_true_def = []
    y_scores_def = []
    model_cs = AMXPowerGatingModel(defense=DefenseMode.RESET_ON_CONTEXT_SWITCH)
    for _ in range(trials):
        is_mem = (np.random.rand() > 0.5)
        # The context switch between victim and attacker happens inside the sample function.
        lat = simulate_early_exit_sample(is_member=is_mem, skipped_layers=4, defense=DefenseMode.RESET_ON_CONTEXT_SWITCH, model=model_cs)
        y_true_def.append(1 if is_mem else 0)
        y_scores_def.append(lat)
    fpr_def, tpr_def, _ = roc_curve(y_true_def, y_scores_def)
    roc_auc_def = auc(fpr_def, tpr_def)

    # Measured (not hard-coded) metrics, using the same median-midpoint threshold as above
    med_m = np.median([s for s, t in zip(y_scores_def, y_true_def) if t == 1])
    med_nm = np.median([s for s, t in zip(y_scores_def, y_true_def) if t == 0])
    thresh_def = (med_m + med_nm) / 2.0
    y_pred_def = [1 if s >= thresh_def else 0 for s in y_scores_def]
    tn, fp, fn, tp = confusion_matrix(y_true_def, y_pred_def).ravel()
    metrics.append({
        "Skipped Layers": "4 (OS Reset on Context Switch)",
        "AUC": f"{roc_auc_def:.3f}",
        "Accuracy": f"{accuracy_score(y_true_def, y_pred_def)*100:.2f}%",
        "TPR": f"{(tp/(tp+fn))*100:.2f}%",
        "FPR": f"{(fp/(fp+tn))*100:.2f}%",
        "TNR": f"{(tn/(tn+fp))*100:.2f}%",
        "Precision": f"{precision_score(y_true_def, y_pred_def, zero_division=0):.2f}"
    })

    df = pd.DataFrame(metrics)
    df.to_csv(output_csv, index=False)
    print(f"[Exp 3] Metrics saved to {output_csv}")

    # Plot Figure 8: ROC Curves for Early-Exit CNN
    plt.figure(figsize=(8, 7))
    palette = {4: 'green', 3: 'orange', 2: 'purple', 1: 'red'}
    for skipped in skipped_layer_configs:
        fpr, tpr, roc_auc = roc_results[skipped]
        plt.plot(fpr, tpr, color=palette[skipped], label=f"Skipping {skipped} layer(s) (AUC={roc_auc:.2f})", linewidth=2.2)

    # Plot defense curve
    plt.plot(fpr_def, tpr_def, 'k:', linewidth=2, label=f"With Context Switch Reset (AUC={roc_auc_def:.2f})")
    plt.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5)

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curves for Early-Exit CNN Path Detection\n(Recreating GateBleed Fig. 8)', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10, frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_roc_plot, dpi=300)
    plt.close()
    print(f"[Exp 3] Figure 8 saved to {output_roc_plot}")

if __name__ == '__main__':
    csv_path = os.path.join(proj_root, "results", "early_exit_eval.csv")
    hist_plot_path = os.path.join(proj_root, "results", "fig3_early_exit_histogram.png")
    roc_plot_path = os.path.join(proj_root, "results", "fig8_early_exit_roc.png")
    run_early_exit_experiments(csv_path, hist_plot_path, roc_plot_path)

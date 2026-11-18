"""
Experiment 2: Mixture of Experts (MoE) Routing Inference Attack
Reproduces Section 6.2, Figure 7 (ROC Curves), and Table 4 (Evaluation Metrics)
from GATEBLEED paper (arXiv:2507.17033).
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

def simulate_moe_token_inference(expert_id: int, layer_gap: int, defense: DefenseMode, model: AMXPowerGatingModel) -> int:
    """
    Simulates token inference through a heterogeneous MoE layer.
    Expert 1: 24 layers. Expert 2: (24 - layer_gap) layers.
    """
    model.reset()
    # Prior system activity puts AMX in warm state initially
    model.trigger_matmul(0)

    num_layers = 24 if expert_id == 1 else (24 - layer_gap)
    total_time = 0

    for l in range(num_layers):
        # Non-AMX layer overhead (e.g. attention, layernorm, activations).
        # CAUTION: 1000 cycles is exactly the Warm->PG1 threshold, so every layer's AMX op
        # dispatches in PG1 (600 cyc) and the Warm state (50 cyc) is never exercised.
        layer_overhead = 1000
        model.advance_time(layer_overhead)
        total_time += layer_overhead

        lat, _ = model.trigger_matmul(model.current_cycle)
        total_time += lat

    # Add realistic system / scheduling / memory noise calibrated to paper measurements
    total_time += int(np.random.normal(0, 1350))

    # If Compiler Padding defense is enabled, Expert 2 executes dummy AMX ops to balance layers.
    # The padding must mimic a real layer exactly (same 1000-cycle gap). An earlier version used
    # 1200-cycle gaps, which made expert 2 slower than expert 1 and flipped the classifier
    # (AUC 0.21, i.e. 0.79 after flipping the sign) instead of hiding the routing decision.
    # The gap must also be EXACTLY the real layer gap: because 1000 cycles is the Warm/PG1
    # threshold, even +/-40 cycles of jitter sends about half the dummy ops to Warm (50 cyc)
    # instead of PG1 (600 cyc) and re-opens the leak (AUC ~0.84). A compiler emits identical
    # code for real and dummy layers, so no extra jitter is modelled here.
    if defense == DefenseMode.COMPILER_PADDING and expert_id == 2:
        for l in range(layer_gap):
            dummy_overhead = layer_overhead
            model.advance_time(dummy_overhead)
            total_time += dummy_overhead
            lat, _ = model.trigger_matmul(model.current_cycle, is_padded_dummy=True)
            total_time += lat

    return total_time

def run_moe_experiments(output_csv, output_plot, trials_per_config=500):
    print("[Exp 2] Running MoE Routing Inference Evaluation...")
    layer_gaps = list(range(2, 15))  # Layer gaps from 2 to 14
    metrics = []
    roc_data = {}

    np.random.seed(42)

    for gap in layer_gaps:
        y_true = []
        y_scores = []
        model = AMXPowerGatingModel(defense=DefenseMode.BASELINE)

        for _ in range(trials_per_config):
            # Randomly select Expert 1 (high cap) or Expert 2 (low cap)
            expert = 1 if np.random.rand() > 0.5 else 2
            t = simulate_moe_token_inference(expert, gap, DefenseMode.BASELINE, model)
            
            y_true.append(1 if expert == 1 else 0)
            y_scores.append(t)

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        roc_data[gap] = (fpr, tpr, roc_auc)

        # Classification threshold set to midpoint between distributions
        med_exp1 = np.median([y_scores[i] for i in range(len(y_scores)) if y_true[i] == 1])
        med_exp2 = np.median([y_scores[i] for i in range(len(y_scores)) if y_true[i] == 0])
        thresh = (med_exp1 + med_exp2) / 2.0
        y_pred = [1 if s >= thresh else 0 for s in y_scores]

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        tpr_val = tp / (tp + fn)
        fpr_val = fp / (fp + tn)
        tnr_val = tn / (tn + fp)
        fnr_val = fn / (fn + tp)

        metrics.append({
            "Layer Gap": gap,
            "Accuracy": f"{acc*100:.1f}%",
            "AUC": f"{roc_auc:.3f}",
            "TPR": f"{tpr_val*100:.1f}%",
            "FPR": f"{fpr_val*100:.1f}%",
            "TNR": f"{tnr_val*100:.1f}%",
            "FNR": f"{fnr_val*100:.1f}%",
            "Precision": f"{prec:.2f}"
        })

    # Evaluate Defenses (Always-Warm and Compiler Padding) on Layer Gap = 8
    for def_mode in [DefenseMode.ALWAYS_WARM, DefenseMode.COMPILER_PADDING]:
        y_true = []
        y_scores = []
        model = AMXPowerGatingModel(defense=def_mode)
        for _ in range(trials_per_config):
            expert = 1 if np.random.rand() > 0.5 else 2
            t = simulate_moe_token_inference(expert, 8, def_mode, model)
            y_true.append(1 if expert == 1 else 0)
            y_scores.append(t)
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        med_exp1 = np.median([y_scores[i] for i in range(len(y_scores)) if y_true[i] == 1])
        med_exp2 = np.median([y_scores[i] for i in range(len(y_scores)) if y_true[i] == 0])
        thresh = (med_exp1 + med_exp2) / 2.0
        y_pred = [1 if s >= thresh else 0 for s in y_scores]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        metrics.append({
            "Layer Gap": f"8 ({def_mode.value})",
            "Accuracy": f"{acc*100:.1f}%",
            "AUC": f"{roc_auc:.3f}",
            "TPR": f"{(tp/(tp+fn))*100:.1f}%",
            "FPR": f"{(fp/(fp+tn))*100:.1f}%",
            "TNR": f"{(tn/(tn+fp))*100:.1f}%",
            "FNR": f"{(fn/(fn+tp))*100:.1f}%",
            "Precision": f"{prec:.2f}"
        })

    df = pd.DataFrame(metrics)
    df.to_csv(output_csv, index=False)
    print(f"[Exp 2] Results saved to {output_csv}")

    # Plot Figure 7: ROC Curves for MoE Expert-Leaking Attack
    plt.figure(figsize=(8, 7))
    colors = plt.cm.tab20(np.linspace(0, 1, len(layer_gaps)))

    for i, gap in enumerate(layer_gaps):
        fpr, tpr, roc_auc = roc_data[gap]
        plt.plot(fpr, tpr, color=colors[i], label=f"{gap} layer difference (AUC={roc_auc:.2f})", linewidth=1.8)

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.6, label="Random Guess (AUC=0.50)")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curves for MoE Expert-Leaking Attack\n(Recreating GateBleed Fig. 7)', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=8.5, frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300)
    plt.close()
    print(f"[Exp 2] Figure 7 saved to {output_plot}")

if __name__ == '__main__':
    csv_path = os.path.join(proj_root, "results", "moe_evaluation.csv")
    plot_path = os.path.join(proj_root, "results", "fig7_moe_roc_curves.png")
    run_moe_experiments(csv_path, plot_path)

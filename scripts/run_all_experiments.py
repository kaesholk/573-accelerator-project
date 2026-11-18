"""
Master Experiment Runner for GateBleed Recreation & Defenses Evaluation
Executes the full reproduction pipeline, runs simulations, evaluates defenses,
generates publication figures matching the paper, and prints a comprehensive validation report.
"""

import os
import sys
import subprocess
import time

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(proj_root)

def print_banner(text):
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")

def run_step(step_name, script_path):
    print_banner(f"Running: {step_name}")
    start = time.time()
    ret = subprocess.run([sys.executable, script_path], cwd=proj_root)
    elapsed = time.time() - start
    if ret.returncode != 0:
        print(f"[ERROR] Step '{step_name}' failed with return code {ret.returncode}!")
        return False
    print(f"[SUCCESS] {step_name} completed in {elapsed:.2f} seconds.")
    return True

def main():
    print_banner("GATEBLEED: Gem5 & Microarchitectural Recreation & Defenses Baseline")
    print(f"Project Workspace: {proj_root}")
    print(f"Reference Paper: arXiv:2507.17033 (MICRO / IEEE Micro Top Pick)")

    results_dir = os.path.join(proj_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    steps = [
        ("Experiment 1: Characterize AMX 5 Performance Stages (Fig. 1 & Fig. 4)",
         os.path.join(proj_root, "experiments", "01_performance_stages", "run_sweep.py")),
        ("Experiment 2: Mixture of Experts (MoE) Routing Inference Attack (Fig. 7 & Table 4)",
         os.path.join(proj_root, "experiments", "02_moe_routing", "run_moe_eval.py")),
        ("Experiment 3: Early-Exit Decisions & Membership Inference Attack (Fig. 3, 8 & Table 4)",
         os.path.join(proj_root, "experiments", "03_early_exit_mia", "run_early_exit_eval.py")),
        ("Experiment 4: Microarchitectural Magnifier & Network Noise Resilience (Fig. 6 & 10)",
         os.path.join(proj_root, "experiments", "04_magnifier_covert", "run_magnifier_eval.py")),
        ("Experiment 5: Evaluation of Mitigations & Performance-Power Tradeoffs (Fig. 12)",
         os.path.join(proj_root, "experiments", "05_defense_evaluation", "run_defenses_eval.py")),
        ("Experiment 6a: Formal (z3) Noninterference Check & Magnifier Bound",
         os.path.join(proj_root, "experiments", "06_formal_and_fuzz", "formal_check.py")),
        ("Experiment 6b: Differential Fuzzing for Timing Leaks",
         os.path.join(proj_root, "experiments", "06_formal_and_fuzz", "fuzz_leakage.py")),
    ]

    for name, script in steps:
        success = run_step(name, script)
        if not success:
            sys.exit(1)

    print_banner("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("Generated Artifacts & Figures in 'results/':")
    for f in sorted(os.listdir(results_dir)):
        size_kb = os.path.getsize(os.path.join(results_dir, f)) / 1024.0
        print(f"  - {f:<35} ({size_kb:.1f} KB)")

if __name__ == '__main__':
    main()

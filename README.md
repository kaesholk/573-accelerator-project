# EECS 573: Recreating GATEBLEED & Researching Defenses for AI Accelerators

> **Paper Reference:** *"GATEBLEED: Exploiting On-Core Accelerator Power Gating for High Performance & Stealthy Attacks on AI"* (arXiv:2507.17033, MICRO / IEEE Micro Top Pick).

---

## 1. Project Overview

This repository provides a cycle-accurate microarchitectural simulation and experimental environment in **gem5** and Python to recreate **GATEBLEED** and evaluate architectural and software countermeasures for on-core AI accelerators (specifically modeled after **Intel Advanced Matrix Extensions / AMX** on 4th Gen Intel Xeon Scalable "Sapphire Rapids" processors).

### Key Architectural Discovery (Root Cause)
Modern on-core accelerators use aggressive, staged **power gating** to reduce idle leakage power. When an idle accelerator is woken up to execute a matrix multiplication (e.g., `TDPBSSD` / `TDPBF16PS`), it incurs an undocumented, reuse-distance-dependent **wakeup latency penalty**:

| Performance Stage | Idle Interval (Cycles) | TMUL Execution Latency (Cycles) | Package Power (Watts) |
| :--- | :--- | :--- | :--- |
| **Warm State ($S_0$)** | $0 \le \Delta t < 1,000$ | **~50 cycles** | **142.08 W** |
| **Cold State 1 ($S_1$)** | $1,000 \le \Delta t < 10,000$ | **~600 cycles** | **141.48 W** |
| **Cold State 2 ($S_2$)** | $10,000 \le \Delta t < 1,000,000$ | **~6,000 cycles** | **140.23 W** |
| **Cold State 3 ($S_3$)** | $1,000,000 \le \Delta t < 100,000,000$ | **~9,000 cycles** | **139.12 W** |
| **Cold State 4 ($S_4$)** | $\Delta t \ge 100,000,000$ | **~20,000 cycles** | **138.49 W** |

Because internal model decisions (such as **Mixture-of-Experts routing**, **early-exit thresholds**, or **KV-cache reuse**) determine whether and when matrix operations are dispatched, this multi-thousand-cycle power-gating discrepancy leaks private training data (Membership Inference) and internal routing decisions across processes, virtual machines, and network boundaries.

---

## 2. Repository Layout

```
573-accelerator-project/
├── README.md                           # This comprehensive guide
├── proposal.tex                        # EECS 573 Project Proposal
├── papers/                             # Literature & Reference Papers
│   ├── gatebleed.pdf                   # Primary GATEBLEED paper
│   ├── dsassassin.pdf                  # Intel DSA TLB side-channel paper
│   └── hertzbleed.pdf                  # DVFS side-channel paper
├── src/
│   ├── common/
│   │   └── amx_gem5.h                  # C/C++ timing & m5ops power-gating interface
│   ├── models/
│   │   └── amx_power_model.py          # Cycle-accurate AMX power gating & defense engine
│   ├── gem5_configs/
│   │   ├── system_components.py        # gem5 X86 system, cache hierarchy, & memory bus
│   │   └── run_gem5_workload.py        # gem5 SE-mode simulation driver
│   └── workloads/                      # Real C benchmark workloads
│       ├── sweep_workload.c            # Interval delay sweep workload
│       ├── moe_workload.c              # Heterogeneous MoE routing workload
│       ├── early_exit_workload.c       # Early-exit CNN/Transformer workload
│       ├── magnifier_workload.c        # Microarchitectural magnifier workload
│       └── Makefile                    # Compiles native & gem5-linked binaries
├── experiments/
│   ├── 01_performance_stages/          # Exp 1: Interval delay & frequency sweep (Figs 1, 4)
│   ├── 02_moe_routing/                 # Exp 2: Mixture of Experts routing attack (Fig 7, Table 4)
│   ├── 03_early_exit_mia/              # Exp 3: Early-exit Membership Inference (Figs 3, 8)
│   ├── 04_magnifier_covert/            # Exp 4: Timing magnifier & noise resilience (Figs 6, 10)
│   └── 05_defense_evaluation/          # Exp 5: Mitigation trade-offs evaluation (Fig 12)
├── scripts/
│   └── run_all_experiments.py          # Master automated reproduction pipeline
└── results/                            # Generated publication plots & CSV datasets
```

---

## 3. Environment & Setup

The simulation environment is configured inside **WSL2 (Ubuntu 22.04 LTS)** with full gem5 build dependencies and Python scientific stacks.

### Prerequisites (Already Configured)
- **Compiler:** GCC 11.4 / G++ with `-march=native` support
- **Simulator:** gem5 (cloned and configured in `/home/kaes/gem5`)
- **gem5 Libraries:** `libm5.a` and `m5ops.h` built in `/home/kaes/gem5/util/m5/build/x86/out`
- **Python Libraries:** Python 3.10 with `numpy` (1.26.4), `scipy`, `pandas`, `matplotlib`, `scikit-learn`

### Building Workloads
To compile all workload binaries (both native standalone and gem5 SE binaries):
```bash
cd src/workloads
make clean && make native gem5
```
This produces:
- `sweep_workload` & `sweep_workload_gem5`
- `moe_workload` & `moe_workload_gem5`
- `early_exit_workload` & `early_exit_workload_gem5`
- `magnifier_workload` & `magnifier_workload_gem5`

---

## 4. Running Experiments

### End-to-End Master Runner
To run all 5 experiments, evaluate all defenses, and generate all publication-grade plots and CSVs:
```bash
python3 scripts/run_all_experiments.py
```

### Running Individual Experiments
1. **Experiment 1: Characterize AMX 5 Performance Stages**
   ```bash
   python3 experiments/01_performance_stages/run_sweep.py
   ```
   - **Outputs:** `results/fig1_performance_stages.png`, `results/fig4_frequency_sweep.png`, `results/stage_characterization.csv`

2. **Experiment 2: Mixture of Experts (MoE) Routing Inference**
   ```bash
   python3 experiments/02_moe_routing/run_moe_eval.py
   ```
   - **Outputs:** `results/fig7_moe_roc_curves.png`, `results/moe_evaluation.csv`

3. **Experiment 3: Early-Exit Decisions & Membership Inference Attack (MIA)**
   ```bash
   python3 experiments/03_early_exit_mia/run_early_exit_eval.py
   ```
   - **Outputs:** `results/fig3_early_exit_histogram.png`, `results/fig8_early_exit_roc.png`, `results/early_exit_eval.csv`

4. **Experiment 4: Microarchitectural Magnifier & Remote Covert Channel**
   ```bash
   python3 experiments/04_magnifier_covert/run_magnifier_eval.py
   ```
   - **Outputs:** `results/fig6_magnifier_amplification.png`, `results/fig10_noise_resilience.png`, `results/magnifier_covert_eval.csv`

5. **Experiment 5: Evaluation of Mitigations & Performance-Power Tradeoffs**
   ```bash
   python3 experiments/05_defense_evaluation/run_defenses_eval.py
   ```
   - **Outputs:** `results/fig12_mitigation_tradeoffs.png`, `results/defense_tradeoffs.csv`

---

## 5. Running in gem5 Full SE Simulation

To simulate any workload using gem5's cycle-accurate `TimingSimpleCPU` or `O3CPU`:
```bash
/home/kaes/gem5/build/X86/gem5.opt src/gem5_configs/run_gem5_workload.py \
    --binary src/workloads/sweep_workload_gem5 \
    --args 1000 0 \
    --cpu TimingSimpleCPU \
    --clock 2.0GHz
```

---

## 6. Evaluated Countermeasures & Trade-Off Summary

We implemented and modeled 6 mitigation techniques (Section 7 of the paper):

1. **Always-Warm (Power Gate 0 Locking):**
   - *Mechanism:* Forces AMX to remain continuously in the Warm state ($S_0$), eliminating wakeup delays.
   - *Security:* **Complete** (eliminates side channel, AUC = 0.50).
   - *Overhead:* **12.0% continuous power penalty**, 0% performance degradation.

2. **Always-Cold (Power Gate 4 Locking):**
   - *Mechanism:* Forces every TMUL operation to incur the worst-case cold-start latency (~20,000 cycles).
   - *Security:* **Complete** (constant-time cold state, AUC = 0.50).
   - *Overhead:* **0% power overhead**, but **~35% severe execution delay**.

3. **Intermediate Fixed Stages (Power Gate 1 & 2):**
   - *Fixed PG1:* 600-cycle fixed latency, 8.1% power penalty, 2.5% performance overhead.
   - *Fixed PG2:* 6,000-cycle fixed latency, 5.0% power penalty, 11.1% performance overhead.

4. **OS Context Switch-Aware Reset (`TILERELEASE` on swap):**
   - *Mechanism:* OS kernel issues an AMX state reset instruction upon every process / VM context switch. Co-located attackers always start from the coldest state regardless of prior victim activity.
   - *Security:* **Completely neutralizes co-located & cross-VM timing attacks** (AUC = 0.50).
   - *Trade-Off:* At normal context switch rates ($<10$ switches/sec), overhead is negligible ($<2\%$). At high rates ($\sim 1,000$ switches/sec), power climbs to 11.6% and performance overhead reaches 30%.

5. **Compiler-Level Dummy Padding:**
   - *Mechanism:* Compiler inserts balanced dummy AMX instructions into non-selected MoE expert paths or early exit branches.
   - *Security:* Eliminates MoE routing leakage (reduces classification accuracy from 100% to chance ~48-50%, AUC ~0.47).

6. **Microcode Fixed Latency:**
   - *Mechanism:* CPU microcode pads all TMUL instructions to execute with deterministic latency.

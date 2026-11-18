"""
Experiment 6b: Differential fuzzing of the AMX power-gating model for timing leaks.

GSI step 2: "see if you can fuzz it".

Input  : a pair of victim traces (A, B) = sequences of idle gaps between AMX ops. B is constructed so
         that it executes the same number of ops and has the same elapsed time before the attacker's
         probe as A (A's prefix gaps, reordered; the probe gap is free).
Oracle : the attacker's probe latency differs between A and B  => a secret-dependent timing leak
         that survives "constant-time-looking" victim behaviour.
Modes  : purely random inputs vs. coverage-guided (mutate inputs that reach new power-state traces,
         including boundary-value mutations around the gating thresholds).

Caveat: the model has a single state variable, so the leak is found on the very first execution and
guidance adds nothing. The fuzzer is a harness for richer models (shared queues, SMT, multi-core),
and it independently cross-checks the formal results in formal_check.py.
"""

import os
import sys
import random
import statistics

import pandas as pd

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(proj_root)
from src.models.amx_power_model import AMXPowerGatingModel as Model, DefenseMode, AMXPowerState

TH = [Model.THRESHOLDS[s] for s in (AMXPowerState.PG1, AMXPowerState.PG2, AMXPowerState.PG3, AMXPowerState.PG4)]
BUDGET = 4000
SEEDS = 15

DEFENSES = [
    (DefenseMode.BASELINE, False),
    (DefenseMode.ALWAYS_WARM, False),
    (DefenseMode.ALWAYS_COLD, False),
    (DefenseMode.FIXED_PG1, False),
    (DefenseMode.FIXED_PG2, False),
    (DefenseMode.MICROCODE_FIXED, False),
    (DefenseMode.RESET_ON_CONTEXT_SWITCH, False),
    (DefenseMode.RESET_ON_CONTEXT_SWITCH, True),
]


def run(defense, gaps, cs):
    """Returns (elapsed_before_probe_gap, probe_latency, state_trace)."""
    m = Model(defense=defense)
    m.reset()
    m.trigger_matmul(0)
    states = []
    elapsed = None
    lat = None
    for i, g in enumerate(gaps):
        if i == len(gaps) - 1:
            elapsed = m.current_cycle
            if cs:
                m.context_switch(m.current_cycle)
        m.advance_time(g)
        lat, st = m.trigger_matmul(m.current_cycle)
        states.append(st.value)
    return elapsed, lat, tuple(states)


def rand_gap(rng):
    return int(10 ** rng.uniform(0, 8.3))


def fuzz_once(defense, cs, guided, seed):
    rng = random.Random(seed)
    corpus, coverage = [], set()
    first_leak, valid = None, 0
    for it in range(1, BUDGET + 1):
        if guided and corpus and rng.random() < 0.8:
            A, B = [list(x) for x in rng.choice(corpus)]
            for _ in range(rng.randint(1, 3)):
                L = rng.choice([A, B])
                j = rng.randrange(len(L))
                r = rng.random()
                if r < 0.4:
                    L[j] = max(0, L[j] + rng.choice([-1, 1]) * int(10 ** rng.uniform(0, 4)))
                elif r < 0.8:
                    L[j] = rand_gap(rng)
                else:
                    L[j] = max(0, rng.choice(TH) + rng.choice([-1, 0, 1]))   # boundary-value mutation
        else:
            k = rng.randint(2, 6)
            A = [rand_gap(rng) for _ in range(k)]
            B = [rand_gap(rng) for _ in range(k)]
        if len(A) != len(B):
            continue
        if rng.random() < 0.7:
            B[:-1] = rng.sample(A[:-1], len(A) - 1)       # same ops, same prefix duration
        ea, la, sa = run(defense, A, cs)
        eb, lb, sb = run(defense, B, cs)
        if ea != eb:
            continue                                      # unbalanced pair: not a valid input
        valid += 1
        if (sa, sb) not in coverage:
            coverage.add((sa, sb))
            corpus.append((A, B))
        if la != lb and first_leak is None:
            first_leak = it
    return first_leak, valid, len(coverage)


def main():
    out_dir = os.path.join(proj_root, "results")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Exp 6b] Differential fuzzing: budget {BUDGET} execs x {SEEDS} seeds per configuration")
    rows = []
    for d, cs in DEFENSES:
        row = {"defense": d.value + ("+context_switch_before_probe" if cs else "")}
        for guided in (False, True):
            firsts, covs = [], []
            for seed in range(SEEDS):
                f, _, c = fuzz_once(d, cs, guided, seed)
                firsts.append(f)
                covs.append(c)
            found = [x for x in firsts if x]
            tag = "guided" if guided else "random"
            row[f"{tag}_seeds_finding_leak"] = f"{len(found)}/{SEEDS}"
            row[f"{tag}_median_exec_to_first_leak"] = statistics.median(found) if found else ""
            row[f"{tag}_mean_distinct_state_traces"] = round(statistics.mean(covs), 1)
        rows.append(row)
        print(f"[Exp 6b]   {row['defense']:36s} random: {row['random_seeds_finding_leak']} leaks found, "
              f"guided: {row['guided_seeds_finding_leak']} leaks found")
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "fuzz_leakage.csv"), index=False)
    print("[Exp 6b] Saved results/fuzz_leakage.csv")


if __name__ == "__main__":
    main()

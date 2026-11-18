"""
Experiment 6a: Formal (SMT) analysis of the AMX power-gating timing channel.

GSI step 3: "see if we can use formal models to discover the attack".

We encode the staged power-gating state machine from src/models/amx_power_model.py in z3 and
ask three questions:

  1. Fidelity   - does the z3 encoding agree with the Python model class on random traces?
  2. Leakage    - for each defense, do two victim traces with the SAME number of AMX ops and the
                  SAME elapsed time before the attacker's probe always yield the SAME probe
                  latency (noninterference)?  If not, z3 returns a concrete counterexample.
  3. Magnifier  - for an idle-time difference of d cycles, what is the largest latency
                  difference an attacker can observe?  (formalises GATEBLEED's "magnifier")

Scope/caveat: the guarantees hold for this MODEL of the state machine, bounded to traces of up to
K_MAX ops with idle gaps up to MAX_GAP cycles. They say nothing about real silicon.
"""

import os
import sys
import random

import pandas as pd
import z3

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(proj_root)
from src.models.amx_power_model import AMXPowerGatingModel as Model, DefenseMode, AMXPowerState

TH = [Model.THRESHOLDS[s] for s in (AMXPowerState.PG1, AMXPowerState.PG2, AMXPowerState.PG3, AMXPowerState.PG4)]
LAT = [Model.LATENCIES[s] for s in (AMXPowerState.WARM, AMXPowerState.PG1, AMXPowerState.PG2, AMXPowerState.PG3, AMXPowerState.PG4)]
MAX_GAP = 300_000_000
K_VALUES = (2, 3, 4)

DEFENSES = [
    (DefenseMode.BASELINE, False),
    (DefenseMode.ALWAYS_WARM, False),
    (DefenseMode.ALWAYS_COLD, False),
    (DefenseMode.FIXED_PG1, False),
    (DefenseMode.FIXED_PG2, False),
    (DefenseMode.MICROCODE_FIXED, False),
    (DefenseMode.RESET_ON_CONTEXT_SWITCH, False),   # no context switch between victim and probe
    (DefenseMode.RESET_ON_CONTEXT_SWITCH, True),    # context switch happens before the probe
]


def label(defense, cs):
    return defense.value + ("+context_switch_before_probe" if cs else "")


# ----------------------------------------------------------------------------- concrete model
def run_trace(defense, gaps, cs_before_probe=False):
    """Real model: cold-boot op at t=0, then (idle gap, op) for each gap. Last op is the probe."""
    m = Model(defense=defense)
    m.reset()
    m.trigger_matmul(0)
    lat = None
    for i, g in enumerate(gaps):
        if i == len(gaps) - 1 and cs_before_probe:
            m.context_switch(m.current_cycle)
        m.advance_time(g)
        lat, _ = m.trigger_matmul(m.current_cycle)
    return lat


# ----------------------------------------------------------------------------- z3 encoding
def lat_expr(idle, defense, first=False):
    if defense == DefenseMode.ALWAYS_WARM:
        return z3.IntVal(LAT[0])
    if defense == DefenseMode.ALWAYS_COLD:
        return z3.IntVal(LAT[4])
    if defense == DefenseMode.FIXED_PG1:
        return z3.IntVal(LAT[1])
    if defense == DefenseMode.FIXED_PG2:
        return z3.IntVal(LAT[2])
    if defense == DefenseMode.MICROCODE_FIXED:
        return z3.IntVal(1000)
    if first:                                   # cold boot: last_amx_cycle == 0 -> PG4
        return z3.IntVal(LAT[4])
    return z3.If(idle >= TH[3], LAT[4],
           z3.If(idle >= TH[2], LAT[3],
           z3.If(idle >= TH[1], LAT[2],
           z3.If(idle >= TH[0], LAT[1], LAT[0]))))


def encode(defense, gaps, cs_before_probe=False):
    """Returns (probe_latency_expr, elapsed_cycles_before_probe_gap_expr)."""
    t = lat_expr(None, defense, first=True)
    for i, g in enumerate(gaps):
        last = (i == len(gaps) - 1)
        if last:
            elapsed = t
            if cs_before_probe and defense == DefenseMode.RESET_ON_CONTEXT_SWITCH:
                # OS reset forgets all history -> next op behaves like a cold boot
                return lat_expr(z3.IntVal(10 ** 9), defense), elapsed
        l = lat_expr(g, defense)
        if last:
            return l, elapsed
        t = t + g + l


def cross_validate(n=3000, seed=7):
    rng = random.Random(seed)
    mismatches = 0
    for _ in range(n):
        d, _cs = rng.choice(DEFENSES)
        cs = rng.random() < 0.5
        k = rng.randint(1, 5)
        gaps = [int(10 ** rng.uniform(0, 8.3)) for _ in range(k)]
        real = run_trace(d, gaps, cs)
        sym, _ = encode(d, [z3.IntVal(g) for g in gaps], cs)
        mismatches += (real != z3.simplify(sym).as_long())
    return mismatches


def noninterference(defense, k, cs=False):
    A = [z3.Int(f"a{i}") for i in range(k)]
    B = [z3.Int(f"b{i}") for i in range(k)]
    s = z3.Solver()
    for v in A + B:
        s.add(v >= 0, v <= MAX_GAP)
    la, ea = encode(defense, A, cs)
    lb, eb = encode(defense, B, cs)
    s.add(ea == eb, la != lb)
    if s.check() == z3.sat:
        m = s.model()
        a = [m[v].as_long() for v in A]
        b = [m[v].as_long() for v in B]
        # Re-check the counterexample on the REAL model class
        real_a, real_b = run_trace(defense, a, cs), run_trace(defense, b, cs)
        return "LEAK", a, b, real_a, real_b
    return "NONINTERFERENT", None, None, None, None


def magnifier(delta):
    a, b, gain = z3.Int("a"), z3.Int("b"), z3.Int("gain")
    o = z3.Optimize()
    o.add(a >= 0, a <= MAX_GAP, b == a + delta,
          gain == lat_expr(b, DefenseMode.BASELINE) - lat_expr(a, DefenseMode.BASELINE))
    o.maximize(gain)
    assert o.check() == z3.sat
    m = o.model()
    return m[a].as_long(), m[b].as_long(), m[gain].as_long()


def main():
    out_dir = os.path.join(proj_root, "results")
    os.makedirs(out_dir, exist_ok=True)

    print("[Exp 6a] Cross-validating z3 encoding against the Python model (3000 random traces)...")
    mism = cross_validate()
    print(f"[Exp 6a]   mismatches: {mism}")
    if mism:
        sys.exit("z3 encoding disagrees with the model; results would be meaningless")

    print("[Exp 6a] Noninterference check (same #ops, same elapsed time before probe => same probe latency?)")
    rows = []
    for d, cs in DEFENSES:
        verdicts = []
        example = None
        for k in K_VALUES:
            verdict, a, b, ra, rb = noninterference(d, k, cs)
            verdicts.append(verdict)
            if verdict == "LEAK" and example is None:
                example = (k, a, b, ra, rb)
        row = {"defense": label(d, cs), "verdict_k2_k3_k4": "/".join(verdicts)}
        if example:
            row.update({"counterexample_gaps_A": str(example[1]), "counterexample_gaps_B": str(example[2]),
                        "probe_latency_A": example[3], "probe_latency_B": example[4]})
        rows.append(row)
        print(f"[Exp 6a]   {label(d, cs):36s} {row['verdict_k2_k3_k4']}"
              + (f"   A={example[1]} -> {example[3]} cyc, B={example[2]} -> {example[4]} cyc" if example else ""))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "formal_noninterference.csv"), index=False)

    print("[Exp 6a] Magnifier: max latency difference for a given idle-time difference (baseline model)")
    mrows = []
    for d in (1, 10, 200, 1_000, 10_000, 1_000_000):
        a, b, gain = magnifier(d)
        mrows.append({"idle_delta_cycles": d, "idle_low": a, "idle_high": b,
                      "max_latency_gain_cycles": gain, "amplification": gain / d})
        print(f"[Exp 6a]   delta_idle={d:>9}: max latency gain {gain} cycles (idle {a} -> {b}), x{gain / d:,.1f}")
    pd.DataFrame(mrows).to_csv(os.path.join(out_dir, "formal_magnifier.csv"), index=False)
    print(f"[Exp 6a] Saved results/formal_noninterference.csv and results/formal_magnifier.csv")


if __name__ == "__main__":
    main()

# What does the AMX power-gating channel reveal about an LLM's prompt?

EECS 573 project. We combine GATEBLEED (an Intel AMX power-gating timing
side channel) with the question asked by Weiss et al., "What Was Your Prompt?" (USENIX Security '24): can a co-located attacker infer
semantic information about an LLM's prompt from AMX activity?

**Everything is simulated.** Victim timelines come from real models running on a CPU, but the channel is this repo's power-gating state
machine (calibrated to the GATEBLEED paper). No real AMX hardware or gem5 run was used.

## Main result

| Victim | What a co-located AMX attacker learns (simulated) |
|---|---|
| **Dense LLM** (GPT-2) | **Lengths only.** Response length to ~1 token, prompt length roughly. Token length and topic are at chance: every decode step does identical compute. |
| **Mixture-of-experts LLM** (Granite 3.1 1B-A400M, eager dispatch) | **Topic.** 50% on 8 topics vs 12.5% chance (~4x), robust to probe rate, CPU speed, prompt length and profiler artifacts. Largely defeated by realistic noise. |

The MoE leak comes from **how many tokens each expert receives**: that sets each expert matmul's size, which shows up in the AMX activity of
each layer. Hiding *which* or *how many* experts run does not help; fixed-capacity dispatch, an always-warm AMX unit, and fused
(`grouped_mm`) expert kernels all remove it.

The Weiss chain "AMX -> token lengths -> text reconstruction" does not compose (AMX never sees token lengths), so the two attacks are
alternative channels for different adversaries: a network eavesdropper (Weiss) vs a co-located process (this work).

## Repo layout
```
llm_attack/
  sim_pipeline.py            AMX probe simulator (shared) + GPT-2 attack evaluation
  collect_traces.py          GPT-2 generation timelines (torch.profiler)
  token_length_leak_test.py  direct check: does decode compute/timing depend on token length?
  prompts_v2.py              8 topics x 12 seed sentences for the MoE study
  granite_v2_collect.py      Granite prefill timelines + routing (oracle) + no-profiler wall time
  granite_v2_eval.py         MoE topic attack: oracle ceilings, victim-side, AMX probe attackers, permutation nulls
  granite_v2_synth.py        profiler-free check: rebuild timelines from routing + measured op costs; serving defenses
src/models/amx_power_model.py  power-gating state machine (WARM/PG1-PG4)
formal/                    z3 noninterference check and fuzzer for the power-gating model
results/                   every number in this README (txt = printed tables, json = full results)
papers/                    GATEBLEED, Weiss et al., Hertzbleed, DSAssassin
docs/proposal.tex          original course proposal (a broader accelerator study; superseded)
```

## Channel and attacker model
- **Power-gating model:** the AMX unit steps down WARM -> PG1 -> PG2 -> PG3 -> PG4 after 1k / 10k / 1M / 100M idle cycles; waking costs
  50 / 600 / 6,000 / 9,000 / 20,000 cycles. Idle time is time since the last AMX op by *anyone* on the core.
- **Attacker:** a co-located process waits `P` cycles, issues one AMX op, and thresholds its latency into active / idle. Victim activity
  keeps the unit warm, so probes are fast while the victim computes. Probe noise: low (sigma 30 cycles) or high (sigma 300 + 5% outlier probes);
  the attacker may median-filter its decisions. Speedup x8 divides the victim timeline by 8 to emulate a faster CPU.
- **Defenses modelled:** always-warm and fixed-PG1 (no state-dependent latency); serving-side ones in the MoE study.

## Study 1: dense LLM (GPT-2)
160 real GPT-2 generations (prompt 17-192 tokens, response 20-100 tokens, 4 topics), matmul timelines through the probe simulator.
Sweep: speedup {x1, x8} x probe period {1,500, 15,000} x noise {low, high}.

| Target | Result |
|---|---|
| Response length | R2 0.98-0.998, error ~1-2.5 tokens, every config |
| Prompt length | R2 0.58-0.88 on clean probes (MAE 14-19 tokens vs ~43 for guessing the mean); under high noise 0.18-0.86, except -1.82 for the unfiltered x1 / P=1,500 attacker (the median filter recovers 0.57) |
| Topic (4 classes) | 21-31%, chance (expected: a dense model does the same compute for any topic) |
| Per-step token length (what Weiss needs) | AUC 0.49-0.54, chance; below a position-only baseline (0.58) |
| Positive control: long vs short KV cache | AUC 0.66-0.86, so the pipeline detects leaks that exist |
| always-warm / fixed-PG1 | nothing recoverable (R2 ~0, control at chance) |

Direct check (`token_length_leak_test.py`): FLOPs per decode step are identical for every output-token length (249,460,224 for lengths 1-14),
and wall time does not depend on token length (position-controlled Spearman rho = 0.000, p = 0.99). A channel coarser than exact timing
cannot recover token length from a dense model.

Results: `results/sim_table_{nofilter,median5}.txt`, `results/sim_results_*.json`, `results/token_len_results.json`.

## Study 2: mixture-of-experts LLM (Granite 3.1 1B-A400M: 24 layers, 32 experts, top-8)
**Setup.** Eager expert dispatch (one matmul pair per selected expert), CPU, 1 thread. 8 topics (cooking, finance, law, medicine, nutrition,
programming, sports, travel) x 12 hand-written seed sentences x 5 GPT-2-sampled continuations: 457 prefills at a fixed 64 tokens and 450 at a
random 32-128 tokens. Two close pairs (medicine/nutrition, law/finance). Chance = 12.5%. Every split holds out whole **seed sentences**
(StratifiedGroupKFold, 6 folds); accuracy is mean +- sd over 5 split seeds; permutation nulls shuffle topics between seeds
(40 permutations, so the smallest possible p is 0.024).

| What the attacker sees (fixed 64-token prompts unless noted) | Topic accuracy |
|---|---|
| Oracle: which experts each layer picked (not observable) | 94.6% |
| Ceiling: per-layer expert loads with identity removed (most a perfect timing observer could learn) | 84.4% |
| Ceiling: number of distinct experts per layer | 45.3% |
| Victim side: duration of every matmul, order discarded | 36.2% |
| Victim side: prefill wall time (with or without known length) | ~12%, chance |
| **AMX attacker, x1, P=1,500, low noise, windowed** | **49.8% +- 1.2** (null 12.3% +- 2.6, p = 0.024) |
| same, basic attacker (run/gap histograms only) | 27.5% |
| same, 10x coarser probing / x8 faster CPU | 47.8% / 48.7% |
| same, **variable 32-128-token prompts** | **46.1% +- 0.9** (null 12.2% +- 1.9, p = 0.024) |
| same, high noise + median filter | 16.9% (p = 0.049); variable length: 10.5%, chance |
| always-warm | 13.1%, chance |

The *windowed* attacker splits the active burst into 24 equal slices (about one per transformer layer) and counts active runs and gaps in
each; the *basic* attacker uses only global histograms.

**Profiler-free check** (`granite_v2_synth.py`). The timelines above come from `torch.profiler`, which inflates gaps between ops. Here each
prefill's timeline is rebuilt from its recorded routing and per-op costs measured with `perf_counter` on the real weights (rebuilt prefills
average 1.71 s vs 1.93 s measured).

| Rebuilt timeline, windowed attacker | Topic accuracy |
|---|---|
| eager dispatch, x1, low noise | **47.7% +- 1.1** (null 12.4% +- 2.4, p = 0.024) |
| eager, x8 faster CPU | 47.5% |
| eager, high noise + median filter | 24.5% |
| defense: run all 32 experts every layer (unhit ones on 1 token) | 47.9%, no effect |
| defense: fixed expert capacity (every expert runs ceil(1.25 n k / E) tokens) | 13.1%, chance |

**Per topic** (AMX, x1, low noise): programming 97%, cooking 71%, finance 55%, nutrition 47%, sports 45%, law 39%, travel 34%, medicine 19%
(mostly confused with nutrition). Close pairs, binary AUC: law vs finance 0.61-0.77; medicine vs nutrition 0.44-0.58 (about chance).

**Mechanism checks.** Total prefill time carries no topic signal, and no-profiler wall time does not track the number of distinct experts hit
(Spearman +0.02, p = 0.6). The signal is in the per-layer pattern of expert matmul sizes.

Results: `results/granite_v2_eval.{txt,json}`, `results/granite_v2_synth.{txt,json}`, prompts in `results/prompts_v2_C5.json`.

## Formal checks of the power-gating model (`formal/`)
`formal_check.py` encodes the state machine in z3. Noninterference holds for always-warm, fixed-PG1 and reset-on-context-switch-before-probe,
and fails for the baseline; the largest latency difference from a 1-cycle idle difference is 11,000 cycles (PG3 -> PG4 boundary).
`fuzz_leakage.py` cross-checks by random and guided search and finds nothing beyond the z3 results. These are statements about the model,
not about real hardware. Results: `results/formal_*.csv`, `results/fuzz_leakage.csv`.

## Reproducing
```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd llm_attack
# Study 1 (GPT-2, ~10 min collection)
N_RUNS=80 SEED=1 OUT=traces/traces_a.pkl ../.venv/bin/python collect_traces.py
N_RUNS=80 SEED=2 OUT=traces/traces_b.pkl ../.venv/bin/python collect_traces.py
FILT=0 OUT_JSON=../results/sim_results_nofilter.json ../.venv/bin/python sim_pipeline.py
FILT=5 OUT_JSON=../results/sim_results_median5.json  ../.venv/bin/python sim_pipeline.py
CORPUS=<any English text file> ../.venv/bin/python token_length_leak_test.py
# Study 2 (Granite, ~2.5 GB download, ~2 h collection on a laptop CPU)
../.venv/bin/hf download ibm-granite/granite-3.1-1b-a400m-instruct --local-dir granite_model
../.venv/bin/python granite_v2_collect.py granite_model 5 traces/granite_v2.pkl
../.venv/bin/python granite_v2_eval.py  traces/granite_v2.pkl ../results/granite_v2_eval
../.venv/bin/python granite_v2_synth.py granite_model traces/granite_v2.pkl ../results/granite_v2_synth
# Formal checks
cd .. && .venv/bin/python formal/formal_check.py && .venv/bin/python formal/fuzz_leakage.py
```
`.venv/`, `llm_attack/granite_model/` and `llm_attack/traces/` are git-ignored. `granite_v2_collect.py` reuses `traces/prompts_v2_C5.json` if
present (copy it from `results/` to reuse the exact prompts; regenerating samples new continuations).

## Limitations
1. **Simulated channel.** Results show what the calibrated state machine leaks, not what Sapphire Rapids silicon does. This is the biggest gap.
2. **Op costs come from a Mac without AMX.** Here a bf16 expert matmul costs ~64 us per token, so matmul sizes dominate the timeline. On real
   AMX the matmuls are much faster while Python dispatch gaps are not, which could dilute the MoE size signal; the x8 setting scales gaps too,
   so it does not fully model this.
3. **Serving setup.** The MoE leak needs eager (per-expert) dispatch; transformers' default fused `grouped_mm` issues the same 48 calls for
   every prompt. One MoE model, one machine, single-threaded CPU inference.
4. **Noise.** 5% outlier probes reduce the MoE attack to ~1.4-2x chance or less; we model noise statistically, not with real co-tenants.
5. **Prompts.** GPT-2 continuations of hand-written seed sentences; topics are coarse. Close topics (medicine vs nutrition) are not separated.
6. **Attackers are simple** (hand-built features + logistic regression / gradient boosting); a stronger attacker could do better.
7. **Dense study:** profiler overhead inflates gaps; GPT-2 greedy decoding repeats itself; two simulation artifacts (window length leaking
   run length, oracle step windows leaking context length) were found and fixed, and the numbers above are after the fix.
8. `token_length_leak_test.py` originally used the Weiss paper text as its corpus; pass any English text via `CORPUS`.

## History
- Two earlier MoE pilots (4 topics, 32 prompts; then 4 topics, 243 prefills) gave 17-23% and 43-47% vs 25% chance. They were superseded by
  Study 2; their scripts are in commit `7c0b418`.
- The original GATEBLEED replication experiments (performance stages, MoE ROC, early exit, magnifier, defense table, gem5 workloads), with
  validity fixes, are on branch `fix/model-validity-and-formal-checks`.

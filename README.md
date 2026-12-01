# Can an AMX power-gating attacker infer anything about an LLM's prompt?

EECS 573 project. Builds on GATEBLEED (Intel AMX power-gating timing channel) and Weiss et al. (USENIX Sec '24 token-length attack). **Everything is simulated: no real AMX hardware was used.**

## Repo layout
- `llm_attack/` the pipeline: victim traces -> AMX probe model -> inference (scripts below)
- `formal/` z3 noninterference check and fuzzer for the power-gating model
- `src/models/amx_power_model.py` the AMX power-gating state machine (thresholds/latencies calibrated to the GATEBLEED paper)
- `results/` outputs of all of the above; `papers/`, `proposal.tex` background
- Earlier broad experiments (performance stages, MoE ROC, early-exit, magnifier, defense table, gem5 workloads) were removed from this branch; they live on branch `fix/model-validity-and-formal-checks`.


Status: **prototype / exploratory.** Everything here is model-based. No real AMX hardware and no gem5 were used.
The channel is this repo's calibrated power-gating state machine (`src/models/amx_power_model.py`); victim timelines are real.

## Question (from the team meeting)
Can semantic information (topic, token lengths) about an LLM's prompt/response be inferred from the AMX power-gating side channel,
in the spirit of Weiss et al., "What Was Your Prompt?" (USENIX Sec '24)?  A clear yes or no is an acceptable result.

## Setup
- **Victim:** GPT-2 small (124M), CPU, single thread, KV-cache greedy decoding. Real matmul start/end times via `torch.profiler`.
- **Channel model:** a co-located attacker waits `P` cycles then issues one AMX op and records latency. Idle time = time since the last AMX op
  by anyone, so victim activity makes probes fast. Latencies/thresholds come from the repo model.
- **Attacker:** hand-built features from thresholded probe latencies (burst length, gap structure, per-step window features), ridge regression /
  gradient boosting, cross-validated. Sweeps: speedup {x1, x8} x probe period {1500, 15000} x noise {low, high w/ 5% outliers}, optional median filter.
- **Controls:** always-warm and fixed-PG1 defenses; a positive control (long vs short KV cache) to show the method can detect a leak when one exists.

## Findings
| Target | Result (GPT-2, simulated) |
|---|---|
| Response length | recovered to ~1-2.5 tokens (R2 0.98-0.998) in every baseline config |
| Prompt length | R2 0.18-0.88 depending on config (clean probes: 0.58-0.88, MAE 14-19 tokens vs ~43 guessing the mean) |
| Topic (4 classes) | 21-31% accuracy = chance (null by construction for a dense model) |
| Per-step token length (what Weiss needs) | AUC 0.49-0.54 = chance, below a position-only baseline of 0.58 |
| Positive control (KV length) | AUC 0.66-0.86, so the pipeline can detect real leaks |
| always-warm / fixed-PG1 | everything closed (R2 ~ 0, control at chance) |

Direct check (`token_length_leak_test.py`, real GPT-2): FLOPs per decode step are identical for every output-token length (249,460,224 for lengths 1-14);
wall time shows no dependence on token length (position-controlled Spearman rho = 0.000, p = 0.99). So a power-gating channel, which sees far less than
exact timing, cannot recover token length from a dense model.

**Implication:** the chain "AMX signal -> token lengths -> Weiss reconstruction -> topic" does not compose. AMX leaks lengths (response, prompt) and phase,
not token lengths. The two attacks are better framed as alternative channels for different adversaries (network eavesdropper vs co-located process).

### MoE check (Granite 3.1 1B-A400M, 32 experts, top-8)
- Default `transformers` 5.x serving uses a fused `grouped_mm`: 48 calls per prefill for every prompt, so **no** call-count routing leak.
- With `experts_implementation="eager"`, prefill matmul count varies with the prompt (~1500-1620): routing-dependent.
- Topic from call count: 65% with naive CV was **prompt memorization**; with held-out prompts 17-23% (chance 25%).
- **Inconclusive at that size** (8 sentences per topic), so I scaled it up (below).

### Scaled MoE test (`granite_scale.py`, `granite_scale_eval.py`, `granite_amx_sim.py`)
243 Granite prefills (64 tokens): 4 topics x 8 seed sentences x ~8 GPT-2-sampled continuations. Cross-validation holds out whole seed sentences.
| What the attacker sees | Topic accuracy (chance 0.25) |
|---|---|
| ORACLE: which experts each layer picked (not observable; upper bound) | **0.98** |
| Distinct experts hit per layer | 0.57 |
| mm call count / total prefill time | 0.23 / 0.32 |
| Histogram of every matmul's duration (observable by a very fine attacker) | 0.46-0.51 |
| Through the AMX probe model, x1, P=1500, low noise | 0.43 (logreg) / 0.47 (boosting); permutation null 0.26 +- 0.07 |
| Same, P=15000 / x8 speedup | 0.39-0.42 |
| Same, high noise (5% outliers) | 0.15-0.32, not distinguishable from the null |
| always-warm defense | no signal (the 0.03 below-chance value is a grouped-CV artifact on constant features) |

Reading: expert routing carries strong topic information (0.98), and a modest part of it (about 1.7x chance) survives the simulated AMX probe on eager-served MoE
when noise is low. It disappears under noise and under always-warm. Grouped-CV null values have large variance (sd 0.07-0.12), so treat 0.43-0.47 as
"above chance, moderate effect", not as a precise number.
Caveats: only four lexically distinct topics, GPT-2-generated prompts, fixed 64-token prompts, eager (non-fused) expert dispatch, profiler-inflated gaps
between ops (the probe features may partly reflect profiler/Python overhead rather than hardware timing), and the channel is still the simulated model.

### v2 MoE topic study: 8 topics, profiler-free check, defenses (`granite_v2_*.py`, `prompts_v2.py`)
**Setup.** Granite 3.1 1B-A400M, eager expert dispatch, CPU, 1 thread. 8 topics (cooking, finance, law, medicine, nutrition, programming, sports,
travel) x 12 hand-written seed sentences x 5 GPT-2-sampled continuations; 457 prefills at a fixed 64 tokens and 450 at a random 32-128 tokens.
Two topic pairs are deliberately close (medicine/nutrition, law/finance). Chance = 0.125. Every split holds out whole **seed sentences**
(StratifiedGroupKFold, 6 folds); accuracy is the mean +- sd over 5 split seeds; permutation nulls shuffle topics between seeds (40 perms, so p >= 0.024).

| What the attacker sees (fixed 64-token prompts unless noted) | Topic acc (8 classes) |
|---|---|
| ORACLE which experts each layer picked (not observable) | 0.946 |
| CEILING per-layer expert loads with identity removed (most a perfect timing observer could learn) | 0.844 |
| CEILING number of distinct experts per layer | 0.453 |
| Victim: histogram of every matmul's duration (perfect op resolution, order discarded) | 0.362 |
| Victim: prefill wall time without profiler (alone, or + known length) | 0.12 (chance) |
| **AMX probe model, x1, P=1500, low noise, windowed attacker** | **0.498 +- 0.012** (null 0.123 +- 0.026, p = 0.024) |
| same, basic attacker (run/gap histograms only) | 0.275 |
| same, P=15000 (10x coarser probing) / x8 faster CPU | 0.478 / 0.487 |
| same, **variable 32-128-token prompts** | **0.461 +- 0.009** (null 0.122 +- 0.019, p = 0.024) |
| same, high noise (sigma 300 cycles + 5% outlier probes), with 5-wide median filter | 0.169 (null 0.122, p = 0.049); variable length: 0.105 (p = 0.98) |
| always-warm defense | 0.131 (chance) |

**Profiler-free check** (`granite_v2_synth.py`). The timelines above come from `torch.profiler`, which inflates gaps. Here each prefill's AMX timeline is
rebuilt from its recorded routing plus per-op costs measured with `perf_counter` (no profiler) on the real weights. Rebuilt prefills average 1.71 s vs 1.93 s
measured wall time.
| Rebuilt timeline, windowed attacker | Topic acc |
|---|---|
| eager dispatch, x1, P=1500, low noise | **0.477 +- 0.011** (null 0.124 +- 0.024, p = 0.024) |
| eager, x8 faster CPU | 0.475 |
| eager, high noise + median filter | 0.245 |
| **defense: run all 32 experts every layer** (unhit ones on 1 token) | 0.479, does not help |
| **defense: fixed expert capacity** (every expert runs ceil(1.25 n k / E) tokens) | 0.131 (chance), closes it |

**Per-topic (AMX, x1, low noise).** programming 0.97, cooking 0.71, finance 0.55, nutrition 0.47, sports 0.45, law 0.39, travel 0.34, medicine 0.19
(medicine is mostly confused with nutrition). Close pairs, binary AUC: law vs finance 0.61-0.77; medicine vs nutrition 0.44-0.58 (about chance).

**Reading.**
1. MoE routing carries strong topic information (0.95 with expert identity; 0.84 with identity removed), so the leak is in the model, not the attacker.
2. A simulated co-located AMX attacker on a quiet core recovers topic at about **4x chance** on 8 topics, robust to probe rate, CPU speed and prompt length,
   and it does **not** depend on profiler artifacts.
3. The information is in **how many tokens each expert gets** (matmul sizes, ordered by layer), not in how many experts run: padding the expert count
   does nothing, while fixed-capacity dispatch, always-warm, and fused `grouped_mm` kernels all remove it.
4. It separates distant topics well and close ones poorly (medicine vs nutrition is about chance).
5. Realistic interference (5% outlier probes) cuts it to 1.4-2x chance or less, so a noisy core largely defeats this attacker.

**Caveats specific to v2.** On this Mac (no AMX) a bf16 expert matmul costs about 64 us per token, so matmul sizes dominate the timeline. On real AMX
hardware the matmuls are much faster while Python dispatch gaps are not, which could dilute the size signal; the x8 setting scales gaps too, so it does not
fully model this. Prompts are GPT-2 continuations of hand-written seeds. Single model (Granite), single machine. Total prefill time does NOT carry the
signal (wall time vs distinct-expert count: Spearman +0.02), so an attacker needs the fine-grained per-layer pattern.

## Reproducing
```bash
pip install torch transformers scikit-learn scipy numpy      # plus requirements.txt
cd llm_attack
N_RUNS=80 SEED=1 OUT=traces/traces_a.pkl python collect_traces.py     # ~5 min each
N_RUNS=80 SEED=2 OUT=traces/traces_b.pkl python collect_traces.py
FILT=0 OUT_JSON=../results/sim_results_nofilter.json python sim_pipeline.py
FILT=5 OUT_JSON=../results/sim_results_median5.json  python sim_pipeline.py
CORPUS=<any english text file> python token_length_leak_test.py
# Granite (downloads ~2.7 GB):  huggingface-cli download ibm-granite/granite-3.1-1b-a400m-instruct --local-dir granite_model
python granite_topic.py granite_model collect_traces.py 48 240 traces/granite_traces.pkl && python granite_eval.py
# v2 (~2 h collection on a laptop CPU):
python granite_v2_collect.py granite_model 5 traces/granite_v2.pkl
python granite_v2_eval.py  traces/granite_v2.pkl ../results/granite_v2_eval
python granite_v2_synth.py granite_model traces/granite_v2.pkl ../results/granite_v2_synth
```
Raw traces (`traces/`) are git-ignored; the v2 prompts are saved in `results/prompts_v2_C5.json`; regenerate them with the commands above. Results are in `results/`.
`FILT=5` is the median-filter window used for the "median5" results.

## Power-gating model and formal checks (`src/models`, `formal/`)
The channel is a calibrated model, not silicon (WARM/PG1-PG4 with idle thresholds 1k/10k/1M/100M cycles, latencies 50/600/6000/9000/20000).
`formal/formal_check.py` encodes it in z3: noninterference holds for always_warm, fixed_pg1 and reset-on-context-switch-before-probe, fails for baseline;
the "magnifier" bound is at most 11,000 cycles at the PG3->PG4 boundary. `formal/fuzz_leakage.py` cross-checks (it finds nothing extra on this single-state model).
These are proofs about the model, not about real hardware. Run: `pip install -r requirements.txt; python formal/formal_check.py; python formal/fuzz_leakage.py`.

## Caveats (read before citing any number)
1. **Model, not hardware.** Results show what the repo's state machine would leak, not what real Sapphire Rapids silicon does. Biggest gap.
2. **Profiler overhead** inflates inter-op gaps; traces come from one Mac (arm64) with GPT-2 greedy decoding, which loops and repeats.
3. **Topic test is a null by design** for a dense model (identical compute for any topic).
4. **Naive attacker.** Hand-built features, little tuning; prompt-length estimates (especially x8, coarse probes) could improve.
5. Victim ops are not slowed by their own wake-up latency (simplification); probe period is fixed.
6. Two simulation artifacts were found and fixed during development (window length leaking run length; oracle step windows leaking context length); the numbers above are post-fix.
7. `token_length_leak_test.py` originally used the Weiss paper text as its corpus; the paper is not redistributed here, pass any English text via `CORPUS`.
8. The `FILT=0` high-noise x1/P=1500 row (n_p R2 -1.82) shows a naive attacker failing under outliers; the median filter recovers it.
9. In the fixed_pg1 row token-length is NaN because no activity is detectable, i.e. nothing to attack.

## Open next steps
- Run a real-AMX measurement (e.g. an AWS m7i/c7i instance) to replace the model channel.
- Second MoE model (e.g. Qwen3-MoE or OLMoE) to check the leak is not Granite-specific.
- Model real-AMX op costs (fast matmuls, unchanged dispatch gaps) in the rebuilt timelines.
- Harder topic sets (e.g. subtopics within medicine) and a sequence model on the raw probe stream.
- Fuller attacker (sequence model on raw probe stream) before concluding "no".

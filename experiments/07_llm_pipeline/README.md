# Experiment 7: Can an AMX power-gating attacker infer anything about an LLM's prompt? (SIMULATED)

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
- **Inconclusive:** only 8 sentences per topic; across-prompt spread (sd 5-17) exceeds topic mean gaps (~10). These traces were not run through the AMX model.

## Reproducing
```bash
pip install torch transformers scikit-learn scipy numpy      # plus requirements.txt
cd experiments/07_llm_pipeline
N_RUNS=80 SEED=1 OUT=traces/traces_a.pkl python collect_traces.py     # ~5 min each
N_RUNS=80 SEED=2 OUT=traces/traces_b.pkl python collect_traces.py
FILT=0 OUT_JSON=../../results/llm_pipeline/sim_results_nofilter.json python sim_pipeline.py
FILT=5 OUT_JSON=../../results/llm_pipeline/sim_results_median5.json  python sim_pipeline.py
CORPUS=<any english text file> python token_length_leak_test.py
# Granite (downloads ~2.7 GB):  huggingface-cli download ibm-granite/granite-3.1-1b-a400m-instruct --local-dir granite_model
python granite_topic.py granite_model collect_traces.py 48 240 traces/granite_traces.pkl && python granite_eval.py
```
Raw traces (`traces/`) are git-ignored (13 MB each); regenerate them with the commands above. Results are in `results/llm_pipeline/`.
`FILT=5` is the median-filter window used for the "median5" results.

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
- Scale up the Granite test (many diverse prompts) and push its prefill timelines through the AMX model.
- Fuller attacker (sequence model on raw probe stream) before concluding "no".

"""
Profiler-free robustness check for the MoE topic leak.

The profiled op timelines are inflated by torch.profiler overhead, so part of the signal could be a profiler artifact.
Here we REBUILD each prefill's AMX timeline from (a) the recorded routing (tokens per expert per layer) and
(b) per-op costs measured WITHOUT the profiler (perf_counter microbenchmarks on the real Granite weights, bf16, 1 thread).

Timeline per layer (mirrors transformers' eager GraniteMoeExperts loop):
  attention: q/k/v/o matmuls on n tokens (AMX) + flash attention (AMX), small non-AMX gaps
  router   : [n,1024]x[1024,32] (AMX) + top-k (non-AMX)
  for each hit expert e (ascending index):  where+gather (gap) -> gate_up mm(n_e) -> act*up (gap) -> down mm(n_e) -> mul+index_add (gap)
  norms/residual between layers (gap)
Then the same AMX probe model + attacker as granite_v2_eval.py. Also evaluates two serving-side defenses:
  pad_count : run all 32 experts every layer (unhit ones on 1 dummy token)  -> hides WHICH/HOW MANY experts, not their sizes
  capacity  : run all 32 experts every layer on a fixed capacity of ceil(n*k/E*1.25) tokens -> hides sizes too
Usage: python granite_v2_synth.py <granite_dir> <traces.pkl> <out_prefix>
"""
import os, sys, json, time, pickle, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
gdir, tr, OUTP = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_num_threads(1)

# ------------------------------------------------------------------ 1. calibrate per-op costs without the profiler
m = AutoModelForCausalLM.from_pretrained(gdir, dtype=torch.bfloat16, experts_implementation="eager").eval()
ex = m.model.layers[0].block_sparse_moe.experts
H, I, E = 1024, ex.intermediate_dim, ex.num_experts
def bench(fn, reps):
    for _ in range(3): fn()
    a = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - a) / reps * 1e6          # microseconds
grid = np.array([1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256])
cost = {k: [] for k in ("mm_gu", "mm_dn", "gap_pre", "gap_mid", "gap_post", "mm_attn", "mm_router")}
with torch.no_grad():
    Wgu, Wdn = ex.gate_up_proj[0], ex.down_proj[0]
    Wq = m.model.layers[0].self_attn.q_proj.weight; Wr = m.model.layers[0].block_sparse_moe.router.weight
    for n in grid:
        x = torch.randn(int(n), H, dtype=torch.bfloat16); hbig = torch.randn(512, H, dtype=torch.bfloat16)
        mask = torch.zeros(8, 512, dtype=torch.bool); mask[0, :int(n)] = True
        r = max(20, int(4000 / n))
        cost["mm_gu"].append(bench(lambda: F.linear(x, Wgu), r))
        g = F.linear(x, Wgu); gt, up = g.chunk(2, -1); h = ex.act_fn(gt) * up
        cost["mm_dn"].append(bench(lambda: F.linear(h, Wdn), r))
        cost["gap_pre"].append(bench(lambda: hbig[torch.where(mask)[1]], r))
        cost["gap_mid"].append(bench(lambda: ex.act_fn(g.chunk(2, -1)[0]) * g.chunk(2, -1)[1], r))
        out = torch.zeros(512, H, dtype=torch.bfloat16); idx = torch.arange(int(n)); w = torch.rand(int(n), 1, dtype=torch.bfloat16)
        y = F.linear(h, Wdn)
        cost["gap_post"].append(bench(lambda: out.index_add_(0, idx, y * w), r))
        cost["mm_attn"].append(bench(lambda: F.linear(x, Wq), r))
        cost["mm_router"].append(bench(lambda: F.linear(x, Wr), r))
interp = {k: (lambda v: (lambda n: np.interp(n, grid, v)))(np.array(v)) for k, v in cost.items()}
print("calibrated costs (us) at n = 1 / 16 / 64 / 256:")
for k, v in cost.items(): print(f"  {k:10s}", " / ".join(f"{interp[k](n):7.1f}" for n in (1, 16, 64, 256)))
LOOP_US = 6.0           # per-iteration Python overhead of `for expert_idx in expert_hit` + `== num_experts` check (conservative)
LAYER_GAP_US = 25.0     # norms + residual + rotary between AMX phases (conservative; topic-independent)

# ------------------------------------------------------------------ 2. synthesise timelines from routing
def synth(r, mode="eager"):
    n, hits = r["n_p"], r["hits"]; t = 0.0; ops = []
    def amx(d):
        nonlocal t; ops.append((t, t + d)); t += d
    def gap(d):
        nonlocal t; t += d
    cap = int(np.ceil(n * 8 / E * 1.25))
    for layer in hits:
        for _ in range(4): amx(interp["mm_attn"](n)); gap(2.0)          # q, k, v, o projections (k/v slightly smaller; ignored)
        amx(interp["mm_attn"](n) * 0.5)                                  # flash attention, topic-independent
        gap(LAYER_GAP_US)
        amx(interp["mm_router"](n)); gap(10.0)                           # router + top-k
        for e in range(E):
            ne = int(layer[e])
            if mode == "eager" and ne == 0: continue
            if mode == "pad_count": ne = max(ne, 1)
            if mode == "capacity": ne = cap
            gap(LOOP_US + interp["gap_pre"](ne)); amx(interp["mm_gu"](ne)); gap(interp["gap_mid"](ne))
            amx(interp["mm_dn"](ne)); gap(interp["gap_post"](ne))
        gap(LAYER_GAP_US)
    return ops

R = pickle.load(open(tr, "rb"))
rows = [r for r in R if r["cond"] == "fixed"]
syn = [synth(r) for r in rows]
tot = np.array([o[-1][1] for o in syn]); wall = np.array([r["wall"] * 1e6 for r in rows])
from scipy import stats
rho = stats.spearmanr(tot, wall)
print(f"\nvalidation: synthetic prefill {tot.mean()/1e3:.1f} ms vs measured no-profiler wall {wall.mean()/1e3:.1f} ms; Spearman across prompts {rho[0]:+.3f} (p={rho[1]:.1e})")

# ------------------------------------------------------------------ 3. same attacker as granite_v2_eval
import granite_v2_eval as ev
from sim_pipeline import D as DM
out = {"calib_us": {k: list(map(float, v)) for k, v in cost.items()}, "grid": grid.tolist(),
       "synthetic_ms": float(tot.mean() / 1e3), "wall_ms": float(wall.mean() / 1e3), "spearman_synth_vs_wall": [float(rho[0]), float(rho[1])]}
for mode in ("eager", "pad_count", "capacity"):
    rr = [dict(r, ops=synth(r, mode)) for r in rows] if mode != "eager" else [dict(r, ops=o) for r, o in zip(rows, syn)]
    for name, s, P, sg, po, d, flt in (("x1 P=1500 low", 1, 1500, 30, 0.0, DM.BASELINE, 0),
                                       ("x1 P=1500 high noise+median5", 1, 1500, 300, 0.05, DM.BASELINE, 5),
                                       ("x8 P=1500 low", 8, 1500, 30, 0.0, DM.BASELINE, 0)):
        if mode != "eager" and name != "x1 P=1500 low": continue
        B, W = ev.amx_matrix(rr, s, P, sg, po, d, flt)
        res = ev.evaluate(np.c_[B, W], rr, n_perm=40 if (mode == "eager" and name == "x1 P=1500 low") else 0)
        out[f"synthetic {mode}|{name}"] = res
        extra = f" | null {res['null_mean']:.3f}+-{res['null_sd']:.3f} p={res['perm_p']:.3f}" if "perm_p" in res else ""
        print(f"  SYNTH {mode:9s} {name:30s} acc {res['acc']:.3f} +- {res['acc_sd']:.3f} | AUC med/nutr {res['AUC_medicine_vs_nutrition']:.2f}  law/fin {res['AUC_law_vs_finance']:.2f}{extra}", flush=True)
json.dump(out, open(OUTP + ".json", "w"), indent=1)

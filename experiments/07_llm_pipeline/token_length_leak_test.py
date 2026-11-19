"""
Does LLM decode-step compute/timing carry information about the OUTPUT TOKEN'S CHARACTER LENGTH?
(The quantity the Weiss et al. attack needs.)  Real GPT-2 small, CPU, single thread, KV-cache decoding.

Why this answers the GATEBLEED question: AMX activity is a function of the matmul work the victim performs
and when it performs it. If even exact per-step wall time (far finer than GATEBLEED's 5 idle buckets)
shows no dependence on token length, the coarser power-gating channel cannot either (data-processing inequality).
"""
import os, re, sys, time, json
import numpy as np, torch
from scipy import stats
from torch.utils.flop_counter import FlopCounterMode
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_regression

SP = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)
rng = np.random.default_rng(0); torch.manual_seed(0)
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()

def tlen(i): return len(tok.decode([i]))          # character length of a token's text (what the packet size reveals)

# ------------------------------------------------------------------ corpus: the Weiss paper text, cleaned
raw = open(os.environ.get("CORPUS", os.path.join(SP, "..", "..", "README.md")), encoding="utf8").read()
lines = [l.strip() for l in raw.splitlines()]
keep = [l for l in lines if len(l) > 45 and sum(c.isascii() and (c.isalpha() or c == " ") for c in l) / len(l) > 0.85]
text = " ".join(keep)
ids_all = tok(text)["input_ids"]
print(f"corpus: {len(text)} chars, {len(ids_all)} tokens")

@torch.no_grad()
def step(ids1, past):
    out = model(input_ids=ids1, past_key_values=past, use_cache=True)
    return out.past_key_values

# ------------------------------------------------------------------ PART 1: FLOPs per decode step vs token length
print("\n=== PART 1: FLOPs of ONE decode step vs. length of the token being processed (KV context fixed = 64 tokens)")
ctx = torch.tensor([ids_all[:64]])
with torch.no_grad():
    base_past = model(input_ids=ctx, use_cache=True).past_key_values
import copy
by_len = {}
vocab_ids = list(range(tok.vocab_size))
cand = {}
for i in rng.permutation(vocab_ids)[:20000]:
    L = tlen(int(i))
    if 1 <= L <= 14 and L not in cand: cand[L] = int(i)
flops = {}
for L, i in sorted(cand.items()):
    past = copy.deepcopy(base_past)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(input_ids=torch.tensor([[i]]), past_key_values=past, use_cache=True)
    flops[L] = fc.get_total_flops()
print("  token length (chars) -> FLOPs:", {L: f"{v:,}" for L, v in flops.items()})
print("  distinct FLOP values across all lengths:", len(set(flops.values())))
fl_ctx = {}
for n in (16, 64, 256, 512):
    c = torch.tensor([ids_all[:n]])
    with torch.no_grad(): p = model(input_ids=c, use_cache=True).past_key_values
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(input_ids=torch.tensor([[ids_all[n]]]), past_key_values=p, use_cache=True)
    fl_ctx[n] = fc.get_total_flops()
print("  control - FLOPs vs KV-cache length:", {n: f"{v:,}" for n, v in fl_ctx.items()})

# ------------------------------------------------------------------ PART 2: wall time per decode step
W, NW, R = int(os.environ.get("W", 160)), int(os.environ.get("NW", 14)), int(os.environ.get("R", 5))
print(f"\n=== PART 2: per-step wall time, {NW} windows x {W} tokens, median of {R} repeats, 1 thread")
pos, t_in, t_out, tm = [], [], [], []
starts = np.linspace(0, len(ids_all) - W - 2, NW).astype(int)
with torch.no_grad():                                         # warm-up
    p = None
    for i in range(10): p = step(torch.tensor([[ids_all[i]]]), p)
t0_all = time.time()
for w, s in enumerate(starts):
    w_ids = ids_all[s:s + W + 1]
    times = np.zeros((R, W))
    for r in range(R):
        p = None
        for i in range(W):
            x = torch.tensor([[w_ids[i]]])
            a = time.perf_counter(); p = step(x, p); b = time.perf_counter()
            times[r, i] = b - a
    med = np.median(times, axis=0)
    for i in range(W):
        pos.append(i); tm.append(med[i]); t_in.append(tlen(w_ids[i])); t_out.append(tlen(w_ids[i + 1]))
    print(f"  window {w+1}/{NW} done  ({time.time()-t0_all:.0f}s)", flush=True)
pos, tm, t_in, t_out = map(np.array, (pos, tm, t_in, t_out))
print(f"  n steps = {len(tm)};  mean step time {tm.mean()*1e3:.2f} ms, std {tm.std()*1e3:.3f} ms")

def resid_on_position(y, x):
    X = np.vander(x / x.max(), 4)                              # cubic in position (KV length)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ beta, 1 - np.var(y - X @ beta) / np.var(y)
res, r2_pos = resid_on_position(tm, pos)
print(f"  position (KV length) explains R^2 = {r2_pos:.3f} of step-time variance")

def perm_p(a, b, n=5000):
    obs = abs(stats.spearmanr(a, b)[0]); cnt = 0
    for _ in range(n):
        cnt += abs(stats.spearmanr(a, rng.permutation(b))[0]) >= obs
    return (cnt + 1) / (n + 1)

print("  Spearman rho between step time and token length (after removing position effect):")
for name, L in (("input token (token being processed)", t_in), ("output token (token whose length the packet reveals)", t_out)):
    rho_raw = stats.spearmanr(tm, L)[0]; rho_res = stats.spearmanr(res, L)[0]
    print(f"    {name:55s} raw rho={rho_raw:+.3f}   position-controlled rho={rho_res:+.3f}  perm-p={perm_p(res, L, 2000):.3f}")

# ------------------------------------------------------------------ PART 2b: can a classifier recover token length from timing?
print("\n=== PART 2b: classifier predicting 'long' (>=7 chars) vs 'short' (<=3 chars) OUTPUT token from timing features (5-fold CV AUC)")
mask = (t_out <= 3) | (t_out >= 7)
y = (t_out[mask] >= 7).astype(int)
def feats(extra_neighbors):
    cols = [tm, res, pos]
    if extra_neighbors:
        for k in (-2, -1, 1, 2): cols.append(np.roll(res, k))
    return np.column_stack(cols)[mask]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, F in (("step time + position", feats(False)), ("+ neighbouring step times", feats(True)),
                ("position ONLY (no timing)", pos[mask].reshape(-1, 1).astype(float)),
                ("input-token length (CHEAT: not observable)", t_in[mask].reshape(-1, 1).astype(float))):
    pr = cross_val_predict(GradientBoostingClassifier(random_state=0), F, y, cv=cv, method="predict_proba")[:, 1]
    print(f"    {name:48s} AUC = {roc_auc_score(y, pr):.3f}   (class balance {y.mean():.2f})")
mi = mutual_info_regression(res.reshape(-1, 1), t_out.astype(float), random_state=0)[0]
mi_null = np.mean([mutual_info_regression(res.reshape(-1, 1), rng.permutation(t_out).astype(float), random_state=0)[0] for _ in range(20)])
print(f"  mutual information (timing residual ; token length) = {mi:.4f} nats   shuffled baseline = {mi_null:.4f} nats")

# ------------------------------------------------------------------ PART 3: positive controls - what DOES leak
print("\n=== PART 3: positive controls (leaks that DO exist)")
print("  3a. prefill time vs prompt length (median of 7):")
pl, pt = [], []
for n in (4, 8, 16, 32, 64, 128, 256, 512):
    c = torch.tensor([ids_all[:n]]); ts = []
    for _ in range(7):
        a = time.perf_counter()
        with torch.no_grad(): model(input_ids=c, use_cache=True)
        ts.append(time.perf_counter() - a)
    pl.append(n); pt.append(np.median(ts)); print(f"      prompt {n:4d} tokens -> {pt[-1]*1e3:8.1f} ms")
print(f"      Spearman(prompt length, prefill time) = {stats.spearmanr(pl, pt)[0]:.3f}")
print("  3b. total decode duration is simply (#tokens) x (per-step time): response length leaks from burst duration.")
print("  3c. detokenization/sampling cost vs token length (microseconds, per token):")
for L in (1, 4, 8, 14):
    if L in cand:
        a = time.perf_counter()
        for _ in range(20000): tok.decode([cand[L]])
        print(f"      len {L:2d}: {(time.perf_counter()-a)/20000*1e6:6.2f} us   (vs ~{tm.mean()*1e6:,.0f} us per decode step)")
json.dump({"flops_by_len": flops, "flops_by_ctx": fl_ctx, "r2_position": r2_pos}, open(os.path.join(SP, "..", "..", "results", "llm_pipeline", "token_len_results.json"), "w"))

"""
v2 MoE topic study, analysis. 8 topics (chance 0.125); every split holds out whole SEED SENTENCES (StratifiedGroupKFold).
Reports mean +- sd over 5 split seeds, a seed-level permutation null (p-value), and binary tests on the two close topic pairs.

Feature sets, from most to least privileged:
  ORACLE  expert identity  : tokens per (layer, expert)                       -> how much topic the routing itself carries
  CEILING routing shape    : per layer, SORTED tokens-per-expert (identity removed). Experts have identical shapes, so this is
                             the most a perfect timing observer could ever learn from expert matmuls.
  CEILING distinct experts : number of experts hit per layer
  VICTIM  op timeline      : every AMX op's duration + count (attacker with perfect op-level resolution)
  VICTIM  wall time        : prefill wall clock WITHOUT profiler (coarse; also used to validate the mechanism)
  AMX     probe model      : thresholded probe latencies from the repo's power-gating model; "basic" = run/gap histograms,
                             "windowed" = per-window counts over 24 equal slices of the burst (~ one per layer)
Usage: python granite_v2_eval.py <traces.pkl> <out_prefix>
"""
import os, sys, json, pickle, numpy as np, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sim_pipeline import probe_stream, GHZ_CYC_PER_US, D as DM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from scipy import stats

from prompts_v2 import TOPICS
NAMES = sorted(TOPICS); NT = len(NAMES)
PAIRS = [("medicine", "nutrition"), ("law", "finance")]

def lr(C=0.05): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=4000))

def cv_pred(X, y, g, seed, proba=False):
    cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    return cross_val_predict(lr(), X, y, cv=cv, groups=g, method="predict_proba" if proba else "predict")

def evaluate(X, rows, n_perm=0):
    y = np.array([NAMES.index(r["topic"]) for r in rows]); g = np.array([r["seed"] for r in rows])
    accs = [accuracy_score(y, cv_pred(X, y, g, s)) for s in range(5)]
    res = {"acc": float(np.mean(accs)), "acc_sd": float(np.std(accs)), "chance": 1 / NT, "n": len(rows)}
    pred = cv_pred(X, y, g, 0); res["confusion"] = confusion_matrix(y, pred).tolist()
    for a, b in PAIRS:
        msk = np.isin(y, [NAMES.index(a), NAMES.index(b)]); yb = (y[msk] == NAMES.index(b)).astype(int)
        cv = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=0)
        p = cross_val_predict(lr(), X[msk], yb, cv=cv, groups=g[msk], method="predict_proba")[:, 1]
        res[f"AUC_{a}_vs_{b}"] = float(roc_auc_score(yb, p))
    if n_perm:
        rng = np.random.default_rng(0); seeds = sorted(set(g)); null = []
        seed_topic = {s: y[g == s][0] for s in seeds}
        for _ in range(n_perm):           # shuffle topic labels between SEEDS (keeps the seed grouping intact)
            lab = rng.permutation([seed_topic[s] for s in seeds]); mp = dict(zip(seeds, lab))
            ys = np.array([mp[s] for s in g]); null.append(accuracy_score(ys, cv_pred(X, ys, g, 0)))
        res["null_mean"], res["null_sd"] = float(np.mean(null)), float(np.std(null))
        res["perm_p"] = float((1 + sum(n >= accs[0] for n in null)) / (1 + n_perm))
    return res

# ------------------------------------------------------------------ feature builders
def f_identity(r): return (r["hits"] / r["n_p"]).ravel()
def f_shape(r):    return (-np.sort(-r["hits"], axis=1) / r["n_p"]).ravel()
def f_distinct(r): return (r["hits"] > 0).sum(1).astype(float)
def f_optimeline(r):
    d = np.array([e - s for s, e, _ in r["ops"]], float)
    return np.r_[np.histogram(d, bins=np.logspace(0, 5, 26))[0], len(d), d.sum()].astype(float)
def f_wall(r): return np.array([r["wall"]])

def runs_of(b):
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0]))); return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)

def amx_feats(act, period, P, K=24):
    idx = np.flatnonzero(act)
    nb = 12
    if idx.size == 0: return np.zeros(2 * nb + 2), np.zeros(3 * K + 1)
    seg = act[idx[0]: idx[-1] + 1]
    A, G = runs_of(seg) * period, runs_of(~seg) * period
    bins = np.logspace(np.log10(2 * P), np.log10(2e8), nb + 1)
    basic = np.r_[np.histogram(A, bins=bins)[0], np.histogram(G, bins=bins)[0], len(A), len(G)].astype(float)
    win = []
    for w in np.array_split(seg, K):           # ~ one window per transformer layer
        win += [len(runs_of(w)), float(w.mean()), len(runs_of(~w))]
    return basic, np.array(win + [seg.size * period], float)

def amx_matrix(rows, s, P, sigma, p_out, defense, filt=0, seed=1):
    os.environ["FILT"] = str(filt); rng = np.random.default_rng(seed)
    T = max((r["ops"][-1][1] - r["ops"][0][0]) for r in rows) * GHZ_CYC_PER_US / s + 2e6
    B, W = [], []
    for r in rows:
        act, period, _, _ = probe_stream(r["ops"], r["ops"][0][0], s, P, sigma, p_out, defense, rng, T, lead=1e6)
        b, w = amx_feats(act, period, P); B.append(b); W.append(w)
    os.environ["FILT"] = "0"
    return np.array(B), np.array(W)

if __name__ == "__main__":
    R = pickle.load(open(sys.argv[1], "rb")); OUTP = sys.argv[2]
    out = {}
    for cond in ("fixed", "var"):
        rows = [r for r in R if r["cond"] == cond]
        print(f"\n===== condition: {cond}  ({len(rows)} prefills, {len({r['seed'] for r in rows})} seeds, chance {1/NT:.3f})", flush=True)
        sets = {"ORACLE expert identity": np.array([f_identity(r) for r in rows]),
                "CEILING routing shape (sorted loads)": np.array([f_shape(r) for r in rows]),
                "CEILING distinct experts/layer": np.array([f_distinct(r) for r in rows]),
                "VICTIM op-duration histogram": np.array([f_optimeline(r) for r in rows]),
                "VICTIM wall time, no profiler": np.array([f_wall(r) for r in rows])}
        if cond == "var":
            npv = np.array([[r["n_p"]] for r in rows], float)
            sets["VICTIM wall time + known length"] = np.c_[sets["VICTIM wall time, no profiler"], npv]
        for name, X in sets.items():
            res = evaluate(X, rows, n_perm=0); out[f"{cond}|{name}"] = res
            print(f"  {name:42s} acc {res['acc']:.3f} +- {res['acc_sd']:.3f} | AUC med/nutr {res['AUC_medicine_vs_nutrition']:.2f}  law/fin {res['AUC_law_vs_finance']:.2f}", flush=True)
        # mechanism check without the profiler: does wall time track how many experts the prompt hits?
        dx = np.array([f_distinct(r).sum() for r in rows]); wl = np.array([r["wall"] for r in rows])
        if cond == "fixed":
            rho = stats.spearmanr(dx, wl); out[f"{cond}|wall_vs_distinct_experts_spearman"] = [float(rho[0]), float(rho[1])]
            print(f"  [mechanism] no-profiler wall time vs total distinct experts: Spearman {rho[0]:+.3f} (p={rho[1]:.1e})")
        else:
            npl = np.array([r["n_p"] for r in rows], float)
            resid = lambda v: v - np.poly1d(np.polyfit(npl, v, 2))(npl)      # remove the prompt-length effect
            part = stats.spearmanr(resid(dx.astype(float)), resid(wl))
            out[f"{cond}|wall_vs_distinct_experts_partial_spearman"] = [float(part[0]), float(part[1])]
            print(f"  [mechanism] length-controlled wall time vs distinct experts: Spearman {part[0]:+.3f} (p={part[1]:.1e})")
        # AMX probe model
        cfgs = [("x1 P=1500 low", 1, 1500, 30, 0.0, DM.BASELINE, 0), ("x1 P=15000 low", 1, 15000, 30, 0.0, DM.BASELINE, 0),
                ("x8 P=1500 low", 8, 1500, 30, 0.0, DM.BASELINE, 0), ("x1 P=1500 high noise", 1, 1500, 300, 0.05, DM.BASELINE, 0),
                ("x1 P=1500 high noise+median5", 1, 1500, 300, 0.05, DM.BASELINE, 5), ("x1 P=1500 always_warm", 1, 1500, 30, 0.0, DM.ALWAYS_WARM, 0)]
        if cond == "var": cfgs = cfgs[:1] + cfgs[3:5]
        for name, s, P, sg, po, d, flt in cfgs:
            B, W = amx_matrix(rows, s, P, sg, po, d, flt)
            for fn, X in (("basic", B), ("windowed", np.c_[B, W])):
                main = (fn == "windowed" and name in ("x1 P=1500 low", "x1 P=1500 high noise+median5"))
                res = evaluate(X, rows, n_perm=40 if main else 0); out[f"{cond}|AMX {name}|{fn}"] = res
                extra = f" | null {res['null_mean']:.3f}+-{res['null_sd']:.3f} p={res['perm_p']:.3f}" if main else ""
                print(f"  AMX {name:30s} {fn:8s} acc {res['acc']:.3f} +- {res['acc_sd']:.3f} | AUC med/nutr {res['AUC_medicine_vs_nutrition']:.2f}  law/fin {res['AUC_law_vs_finance']:.2f}{extra}", flush=True)
    out["topics"] = NAMES
    json.dump(out, open(OUTP + ".json", "w"), indent=1)

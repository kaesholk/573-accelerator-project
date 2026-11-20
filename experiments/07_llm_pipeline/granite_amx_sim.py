"""Granite prefill timelines -> AMX probe model -> topic. Attacker sees only thresholded probe latencies (active vs not).
Features: histograms of active-run lengths and gap lengths (log bins) + run/gap counts. Group CV by seed sentence; permutation null."""
import os, sys, pickle, numpy as np, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sim_pipeline import probe_stream, GHZ_CYC_PER_US, D as DM
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import accuracy_score
TR = os.environ.get("TRACE_DIR", os.path.join(HERE, "traces"))
R = pickle.load(open(TR + "/granite_scale.pkl", "rb")); names = sorted({r["topic"] for r in R})
y = np.array([names.index(r["topic"]) for r in R]); g = np.array([r["seed"] for r in R])
def runs_of(b):
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0]))); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1); return e - s
def feats(act, period, bins):
    f = np.flatnonzero(act)
    if f.size == 0: return np.zeros(2 * (len(bins) - 1) + 2)
    seg = act[f[0]:f[-1] + 1]; A = runs_of(seg) * period; G = runs_of(~seg) * period
    return np.r_[np.histogram(A, bins=bins)[0], np.histogram(G, bins=bins)[0], len(A), len(G)].astype(float)
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
cv = GroupKFold(8); rng = np.random.default_rng(0)
print(f"{'speedup':>7}{'P':>7}{'noise':>6}{'defense':>12} | logreg  gboost | null(logreg) mean±sd (30 seed-level perms)")
T_total = max((r["ops"][-1][1] - r["ops"][0][0]) * GHZ_CYC_PER_US for r in R) + 6e6
for s, P, sg, po, d in ((1, 1500, 30, 0.0, DM.BASELINE), (1, 15000, 30, 0.0, DM.BASELINE), (1, 1500, 300, 0.05, DM.BASELINE), (8, 1500, 30, 0.0, DM.BASELINE), (1, 1500, 30, 0.0, DM.ALWAYS_WARM)):
    T = T_total / s; bins = np.logspace(np.log10(2 * P), np.log10(T), 12); rg = np.random.default_rng(1)
    X = []
    for r in R:
        act, period, _, _ = probe_stream(r["ops"], r["ops"][0][0], s, P, sg, po, d, rg, T, lead=3e6 / s)
        X.append(feats(act, period, bins))
    X = np.array(X)
    a1 = accuracy_score(y, cross_val_predict(lr(), X, y, cv=cv, groups=g))
    a2 = accuracy_score(y, cross_val_predict(GradientBoostingClassifier(n_estimators=60, random_state=0), X, y, cv=cv, groups=g))
    null = []
    for _ in range(30):
        perm = {k: int(rng.integers(4)) for k in set(g)}; ys = np.array([perm[k] for k in g]); null.append(accuracy_score(ys, cross_val_predict(lr(), X, ys, cv=cv, groups=g)))
    print(f"{'x'+str(s):>7}{P:>7}{'low' if po == 0 else 'high':>6}{d.value:>12} | {a1:6.3f} {a2:7.3f} | {np.mean(null):.3f} ± {np.std(null):.3f}", flush=True)

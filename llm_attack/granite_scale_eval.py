"""Evaluate topic leakage in scaled Granite traces. Group CV by SEED SENTENCE: test prompts descend from seed sentences never seen in training."""
import os, pickle, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import accuracy_score
SP = os.environ.get("TRACE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces"))
R = pickle.load(open(SP + "/granite_scale.pkl", "rb")); names = sorted({r["topic"] for r in R})
y = np.array([names.index(r["topic"]) for r in R]); g = np.array([r["seed"] for r in R]); print(len(R), "prefills,", len(set(g)), "seed groups")
H = np.array([r["hits"] / r["hits"].sum(1, keepdims=True) for r in R]).reshape(len(R), -1)           # oracle: per-layer expert load
cnt = np.array([len(r["ops"]) for r in R], float)[:, None]
dur = [np.array([e - s for s, e in r["ops"]]) for r in R]
bins = np.logspace(0, 5, 21)
DH = np.array([np.histogram(d, bins=bins)[0] for d in dur], float)                                      # observable: histogram of mm durations
tot = np.array([r["ops"][-1][1] - r["ops"][0][0] for r in R], float)[:, None]
# per-layer expert-hit count (number of distinct experts per layer) -- what call count aggregates
nh = np.array([(r["hits"] > 0).sum(1) for r in R], float)
gb = lambda: GradientBoostingClassifier(n_estimators=80, random_state=0)
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
cv = GroupKFold(8)
print(f"majority/chance = {1/len(names):.2f}")
for nm, F, mk in (("ORACLE expert load (768 feats), logreg", H, lr), ("ORACLE distinct-experts per layer, logreg", nh, lr),
                  ("observable: mm call count", cnt, gb), ("observable: total prefill time", tot, gb),
                  ("observable: mm-duration histogram + count", np.c_[DH, cnt], gb), ("observable: duration histogram, logreg", np.c_[DH, cnt], lr)):
    p = cross_val_predict(mk(), F, y, cv=cv, groups=g); print(f"{nm:46s} topic acc = {accuracy_score(y, p):.3f}")
# label-shuffle null for the strongest feature set
rng = np.random.default_rng(0); null = []
for _ in range(10):
    ys = y.copy(); 
    for s in set(g): pass
    perm = {s: names.index(rng.choice(names)) for s in set(g)}; ys = np.array([perm[s] for s in g])   # shuffle topic labels at seed level
    null.append(accuracy_score(ys, cross_val_predict(lr(), H, ys, cv=cv, groups=g)))
print(f"null (seed-level shuffled labels, oracle logreg): mean {np.mean(null):.3f} sd {np.std(null):.3f}")

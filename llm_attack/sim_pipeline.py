"""
SIMULATED end-to-end pipeline:  real GPT-2 matmul timeline  ->  shared AMX power-gating model  ->  attacker's probe latencies  ->  inference.

What is real:     the victim's matmul start/end times (torch profiler on real GPT-2 generation).
What is modelled: the AMX power-gating state machine (thresholds/latencies from the repo's amx_power_model.py, which
                  is calibrated to the GATEBLEED paper) and the attacker's probe loop. NO real AMX hardware is involved,
                  so results show what the MODEL's channel could reveal, not what real silicon does.

Attacker: a co-located process (same physical core) that repeatedly waits P cycles then issues one AMX op and records its latency.
          AMX idle time = time since the last AMX op of ANYONE, so a victim op that ended recently makes the probe faster.
Simplifications (documented): victim ops are not slowed by their own wake-up latency; probe period is fixed at P + steady-state
          latency; profiler overhead inflates the gaps between victim ops; the whole timeline is divided by `s` to emulate a faster AMX CPU.
"""
import os, sys, pickle, itertools, warnings
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, KFold, StratifiedKFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

SP = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SP, ".."))
TRACES = os.environ.get("TRACE_DIR", os.path.join(SP, "traces"))
OUT = os.environ.get("OUT_JSON", os.path.join(REPO, "results", "sim_results.json"))
sys.path.insert(0, REPO)
from src.models.amx_power_model import AMXPowerGatingModel as M, AMXPowerState as S, DefenseMode as D

TH = np.array([M.THRESHOLDS[s] for s in (S.PG1, S.PG2, S.PG3, S.PG4)], float)
LAT = np.array([M.LATENCIES[s] for s in (S.WARM, S.PG1, S.PG2, S.PG3, S.PG4)], float)
GHZ_CYC_PER_US = 2000.0                                   # 2 GHz

def lat_of_idle(idle, defense):
    if defense == D.ALWAYS_WARM: return np.full(idle.shape, LAT[0])
    if defense == D.FIXED_PG1:   return np.full(idle.shape, LAT[1])
    return LAT[np.searchsorted(TH, idle, side="right")]

# ------------------------------------------------------------------ probe simulation
def probe_stream(ops_us, t0_us, s, P, sigma, p_out, defense, rng, T_total, lead=3e6, filt=0):
    """filt > 1: the attacker median-filters its active/idle decisions with this window to remove isolated outlier probes."""
    a = (np.array([o[0] for o in ops_us]) - t0_us) * GHZ_CYC_PER_US / s + lead
    e = (np.array([o[1] for o in ops_us]) - t0_us) * GHZ_CYC_PER_US / s + lead
    lat0 = lat_of_idle(np.array([float(P)]), defense)[0]    # steady-state probe latency with no victim
    period = P + lat0
    t = np.arange(0.0, T_total, period)          # SAME window length for every run: the window must not leak the run length
    j = np.searchsorted(a, t, side="right") - 1
    jc = np.clip(j, 0, None)
    idle_v = np.where(j < 0, np.inf, np.where(e[jc] >= t, 0.0, t - e[jc]))
    idle = np.minimum(float(P), idle_v)                     # own previous probe ended P cycles ago
    lat = lat_of_idle(idle, defense) + rng.normal(0, sigma, t.shape)
    if p_out > 0:
        o = rng.random(t.shape) < p_out
        lat = lat + o * rng.uniform(1000, 8000, t.shape)    # OS / co-tenant interference
    theta = lat0 / 2.0 if defense == D.BASELINE else 300.0  # attacker calibrates on its own idle baseline
    act = lat < theta
    if filt > 1:
        from scipy.ndimage import median_filter
        act = median_filter(act.astype(np.uint8), size=filt).astype(bool)   # attacker de-noises isolated outlier probes
    return act, period, lead, s

# ------------------------------------------------------------------ attacker features
def zero_runs(act):
    """(start, length) of runs of False strictly inside the first..last True."""
    idx = np.flatnonzero(act)
    if idx.size == 0: return idx, np.array([], int), None, None
    f, l = idx[0], idx[-1]
    seg = act[f:l + 1]
    d = np.diff(np.concatenate(([1], seg.astype(np.int8), [1])))
    starts = np.flatnonzero(d == -1); ends = np.flatnonzero(d == 1)
    return starts, ends - starts, f, l

def run_features(act, period, s):
    G = np.maximum(np.array([2e4, 5e4, 1e5, 2e5, 4e5]) / s, 2 * period)
    starts, lens, f, l = zero_runs(act)
    nfeat = 2 + 4 * len(G) + 1
    if f is None: return np.zeros(nfeat)
    L = lens * period
    burst = (l - f + 1) * period
    feats = [burst, float(act[f:l + 1].mean())]
    for g in G:
        sel = np.flatnonzero(L >= g); c = sel.size              # gaps >= g: candidate inter-step gaps
        if c >= 2:
            tau = float(np.median(np.diff(starts[sel])) * period)   # observed decode-step period
            pre = burst - (c + 1) * tau                          # time NOT explained by c+1 regular decode steps ~ prefill
        else:
            tau, pre = 0.0, burst
        feats += [c, tau, pre, starts[sel[0]] * period if c else burst]
    feats.append(L.sum() if L.size else 0.0)
    return np.array(feats, float)

def step_features(act, period, lead, s, ph, W_cyc):
    """Observation-derived features of ONE decode step. The attacker is given the step START (oracle alignment, generous) but
    a FIXED-LENGTH window W_cyc (1.5x the typical step), so the step's duration must be read from the probe stream itself."""
    (_, ps, pe), t0 = ph
    k0 = int(np.ceil(((ps - t0) * GHZ_CYC_PER_US / s + lead) / period)); n = max(2, int(W_cyc / period))
    w = act[k0:k0 + n]
    if w.size < 2 or not w.any(): return None
    starts, lens, f, l = zero_runs(w)
    L = lens * period
    big = np.flatnonzero(L >= 2 * period)
    first_gap_at = starts[big[0]] * period if big.size else float(w.size * period)    # where the step visibly ends
    longest = float(L.max()) if L.size else 0.0
    return [first_gap_at, float(w.mean()), float(big.size), longest, (l - f + 1) * period]

# ------------------------------------------------------------------ evaluation helpers
def cv_reg(X, y, seed=0):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    p = cross_val_predict(m, X, y, cv=KFold(5, shuffle=True, random_state=seed))
    return r2_score(y, p), mean_absolute_error(y, p)

def evaluate(runs, s, P, sigma, p_out, defense, seed=0, filt=0):
    rng = np.random.default_rng(seed)
    lead, trail = 3e6, 3e6
    T_total = max((r['ops'][-1][1] - r['ops'][0][0]) * GHZ_CYC_PER_US / s for r in runs) + lead + trail
    X, n_p, n_g, topic, step_rows = [], [], [], [], []
    W_cyc = 1.5 * np.median([(p[2] - p[1]) * GHZ_CYC_PER_US / s for r in runs for p in r['phases'] if p[0].startswith('PHASE_step_')])
    for ri, r in enumerate(runs):
        t0 = r["ops"][0][0]
        act, period, lead, _ = probe_stream(r["ops"], t0, s, P, sigma, p_out, defense, rng, T_total, lead, filt=filt)
        X.append(run_features(act, period, s)); n_p.append(r["n_p"]); n_g.append(r["n_g"]); topic.append(r["topic"])
        steps = [ph for ph in r["phases"] if ph[0].startswith("PHASE_step_")]
        for g, ph in enumerate(steps):
            f = step_features(act, period, lead, s, (ph, t0), W_cyc)
            if f is None: continue
            out_len = r["out_tok_len"][g + 1]
            step_rows.append((ri, g, r["n_p"] + g, out_len, f))
    X = np.array(X); n_p = np.array(n_p, float); n_g = np.array(n_g, float)
    res = {}
    res["n_p_R2"], res["n_p_MAE"] = cv_reg(X, n_p)
    res["n_g_R2"], res["n_g_MAE"] = cv_reg(X, n_g)
    # topic (null control)
    yt = np.array([topic_names.index(t) for t in topic])
    pred = cross_val_predict(GradientBoostingClassifier(random_state=0), X, yt, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    res["topic_acc"] = accuracy_score(yt, pred)
    # per-step token length (what the Weiss attack needs) + positive control
    if step_rows:
        grp = np.array([x[0] for x in step_rows]); pos = np.array([x[1] for x in step_rows]); kv = np.array([x[2] for x in step_rows])
        olen = np.array([x[3] for x in step_rows]); F = np.array([x[4] for x in step_rows], float)
        m = (olen <= 3) | (olen >= 7); y = (olen[m] >= 7).astype(int)
        gk = GroupKFold(5)
        gb = lambda: GradientBoostingClassifier(n_estimators=60, random_state=0)
        p = cross_val_predict(gb(), F[m], y, cv=gk, groups=grp[m], method="predict_proba")[:, 1]
        res["tok_len_AUC_timing"] = roc_auc_score(y, p)
        p = cross_val_predict(gb(), np.column_stack([pos, kv])[m], y, cv=gk, groups=grp[m], method="predict_proba")[:, 1]
        res["tok_len_AUC_position_only"] = roc_auc_score(y, p)
        yk = (kv > np.median(kv)).astype(int)                        # positive control: is the KV cache long or short?
        p = cross_val_predict(gb(), F, yk, cv=gk, groups=grp, method="predict_proba")[:, 1]
        res["ctrl_kvlen_AUC"] = roc_auc_score(yk, p)
        res["n_step_samples"] = int(m.sum())
    return res

if __name__ == "__main__":
    runs = pickle.load(open(os.path.join(TRACES, "traces_a.pkl"), "rb")) + pickle.load(open(os.path.join(TRACES, "traces_b.pkl"), "rb"))
    topic_names = sorted({r["topic"] for r in runs})
    print(f"{len(runs)} real GPT-2 runs: n_p {min(r['n_p'] for r in runs)}-{max(r['n_p'] for r in runs)}, n_g {min(r['n_g'] for r in runs)}-{max(r['n_g'] for r in runs)}")
    quick = os.environ.get("QUICK")
    configs = []
    for s, P, (sg, po) in itertools.product((1, 8), (1500, 15000), ((30, 0.0), (300, 0.05))):
        configs.append((s, P, sg, po, D.BASELINE))
    configs += [(1, 1500, 30, 0.0, D.ALWAYS_WARM), (1, 1500, 30, 0.0, D.FIXED_PG1)]
    if quick: configs = configs[:1] + configs[-2:]
    rows = []
    hdr = f"{'speedup':>7}{'P':>7}{'noise':>11}{'defense':>12} | {'n_p R2':>7}{'MAE':>6} | {'n_g R2':>7}{'MAE':>6} | {'topic acc':>9} | {'tokLen AUC':>10}{'pos-only':>9} | {'ctrl KV AUC':>11}"
    print(hdr); print("-" * len(hdr))
    for s, P, sg, po, d in configs:
        r = evaluate(runs, s, P, sg, po, d, filt=int(os.environ.get("FILT", 0)))   # FILT: CLI switch for the median filter
        rows.append((s, P, sg, po, d.value, r))
        nz = "low" if po == 0 else "high"
        print(f"{'x'+str(s):>7}{P:>7}{nz:>11}{d.value:>12} | {r['n_p_R2']:7.3f}{r['n_p_MAE']:6.1f} | {r['n_g_R2']:7.3f}{r['n_g_MAE']:6.1f} | {r['topic_acc']:9.3f} | {r.get('tok_len_AUC_timing',float('nan')):10.3f}{r.get('tok_len_AUC_position_only',float('nan')):9.3f} | {r.get('ctrl_kvlen_AUC',float('nan')):11.3f}", flush=True)
    import json
    json.dump([{"speedup": s, "P": P, "sigma": sg, "p_out": po, "defense": d, **r} for s, P, sg, po, d, r in rows], open(OUT, "w"), indent=1)

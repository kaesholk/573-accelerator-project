import pickle, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import accuracy_score
import os
SP=os.environ.get("TRACE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces"))
R=pickle.load(open(SP+"/granite_traces.pkl","rb")); names=sorted({r["topic"] for r in R}); y=np.array([names.index(r["topic"]) for r in R])
g=np.array([r["k"] for r in R])  # starting sentence index: held-out groups = unseen prompts
cnt=np.array([len(r["ops"]) for r in R],float); dur=np.array([r["ops"][-1][1]-r["ops"][0][0] for r in R])
print("distinct (topic,k) prompts:", len({(r['topic'],r['k']) for r in R}))
print("mm calls by topic:", {n:(round(cnt[y==i].mean(),1),round(cnt[y==i].std(),1)) for i,n in enumerate(names)})
for nm,F in (("call count",cnt[:,None]),("duration",dur[:,None]),("count+dur",np.c_[cnt,dur])):
    p=cross_val_predict(GradientBoostingClassifier(random_state=0),F,y,cv=GroupKFold(4),groups=g); print(f"{nm:11s} topic acc (held-out prompts) {accuracy_score(y,p):.3f} (chance 0.25)")

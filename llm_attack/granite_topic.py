import sys, re, pickle, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.profiler import profile, ProfilerActivity
src = open(sys.argv[2]).read()
ns = {}; exec(re.search(r"TOPICS = \{.*?\n\}\n", src, re.S).group(0), ns); TOPICS = ns["TOPICS"]
tok=AutoTokenizer.from_pretrained(sys.argv[1]); m=AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, experts_implementation="eager").eval()
torch.set_num_threads(1)
rng=np.random.default_rng(0); NP=int(sys.argv[3]); N=int(sys.argv[4])
names=list(TOPICS); rows=[]
def prompt(t):
    global K0
    ids=[]; k=int(rng.integers(8)); K0=k; s=TOPICS[t]
    while len(ids)<NP: ids+=tok(" "+s[k%8])["input_ids"]; k+=1
    return ids[:NP]
with torch.no_grad():
    m(input_ids=torch.tensor([prompt("cooking")]))
    for r in range(N):
        t=names[r%4]; ids=torch.tensor([prompt(t)])
        with profile(activities=[ProfilerActivity.CPU]) as pr: m(input_ids=ids, use_cache=True)
        ops=sorted((e.time_range.start,e.time_range.end) for e in pr.events() if e.name=="aten::mm")
        sizes=None
        rows.append({"topic":t,"n_p":NP,"ops":ops,"k":K0})
        if r%20==0: print(r, t, len(ops), flush=True)
pickle.dump(rows, open(sys.argv[5],"wb"))

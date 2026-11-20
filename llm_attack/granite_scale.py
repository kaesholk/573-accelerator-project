"""
Scaled MoE topic test on Granite 3.1 1B-A400M (eager experts).
Per prefill we record BOTH
  (a) ORACLE routing: which experts each layer selected for the prompt (router hook; an attacker cannot see this), and
  (b) OBSERVABLE: start/end times of every aten::mm (what a co-located AMX attacker's victim timeline consists of).
Prompts: 4 topics x 8 seed sentences x S sampled GPT-2 continuations (distinct passages, truncated to NP Granite tokens).
Usage: python granite_scale.py <granite_dir> <collect_traces.py (for TOPICS)> <NP> <S> <out.pkl>
"""
import sys, re, pickle, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel, GPT2TokenizerFast
from torch.profiler import profile, ProfilerActivity

gdir, tsrc, NP, S, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ns = {}; exec(re.search(r"TOPICS = \{.*?\n\}\n", open(tsrc).read(), re.S).group(0), ns); TOPICS = ns["TOPICS"]
torch.set_num_threads(1); torch.manual_seed(0)

# ---- 1. diverse prompts (GPT-2 continuations of the seed sentences)
gt = GPT2TokenizerFast.from_pretrained("openai-community/gpt2"); gm = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
prompts = []
with torch.no_grad():
    for t, sents in TOPICS.items():
        for k, s in enumerate(sents):
            ids = gt(s, return_tensors="pt").input_ids.repeat(S, 1)
            o = gm.generate(ids, do_sample=True, top_k=50, temperature=0.9, max_new_tokens=NP, pad_token_id=gt.eos_token_id)
            for r in range(S): prompts.append({"topic": t, "seed": f"{t}{k}", "text": gt.decode(o[r], skip_special_tokens=True)})
print(len(prompts), "prompts; sample:", prompts[5]["text"][:100].replace("\n", " "), flush=True)
del gm

# ---- 2. Granite prefills with routing hooks + op timeline
tok = AutoTokenizer.from_pretrained(gdir)
m = AutoModelForCausalLM.from_pretrained(gdir, dtype=torch.bfloat16, experts_implementation="eager").eval()
routes = []
for li, layer in enumerate(m.model.layers):
    layer.block_sparse_moe.router.register_forward_hook(lambda mod, i, o, li=li: routes.append((li, o[2].detach().cpu().numpy().copy())))
rows = []
with torch.no_grad():
    m(input_ids=tok("warm up the model", return_tensors="pt").input_ids)
    for n, p in enumerate(prompts):
        ids = tok(p["text"], return_tensors="pt").input_ids[:, :NP]
        if ids.shape[1] < NP: continue
        routes.clear()
        with profile(activities=[ProfilerActivity.CPU]) as pr: m(input_ids=ids, use_cache=True)
        ops = sorted((e.time_range.start, e.time_range.end) for e in pr.events() if e.name == "aten::mm")
        hits = np.zeros((len(m.model.layers), m.config.num_local_experts))      # tokens routed to each expert, per layer
        for li, idx in routes:
            for e in idx.ravel(): hits[li, e] += 1
        rows.append({**{k: v for k, v in p.items() if k != "text"}, "n_p": NP, "ops": ops, "hits": hits})
        if n % 20 == 0: print(n, p["topic"], len(ops), flush=True)
pickle.dump(rows, open(out, "wb")); print("saved", len(rows))

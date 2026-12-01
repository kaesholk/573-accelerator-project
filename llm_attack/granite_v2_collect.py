"""
v2 MoE topic study, trace collection (Granite 3.1 1B-A400M, eager experts, CPU, 1 thread).
8 topics x 12 seeds x C GPT-2 continuations. Two conditions per prompt:
  fixed: prompt truncated to 64 Granite tokens
  var:   prompt truncated to a random length in [32, 128] (independent of topic) -> realistic, length is a nuisance
Per prefill we store:
  ops   : (start_us, end_us, name) of AMX-relevant ops (aten::mm + CPU flash attention) from torch.profiler
  hits  : [layers x experts] tokens routed to each expert (router hook; ORACLE, not observable by an attacker)
  wall  : median wall-clock prefill time WITHOUT the profiler (2 repeats) -> checks the leak is not a profiler artifact
Usage: python granite_v2_collect.py <granite_dir> <C> <out.pkl>
"""
import os, sys, time, pickle, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel, GPT2TokenizerFast
from torch.profiler import profile, ProfilerActivity
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts_v2 import TOPICS

gdir, C, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1); torch.manual_seed(0); rng = np.random.default_rng(0)
AMX_OPS = {"aten::mm", "aten::_scaled_dot_product_flash_attention_for_cpu"}

# ---- 1. prompts
gt = GPT2TokenizerFast.from_pretrained("openai-community/gpt2"); gm = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
import json
PJ = os.path.join(os.path.dirname(os.path.abspath(out)), f"prompts_v2_C{C}.json")
prompts = json.load(open(PJ)) if os.path.exists(PJ) else []
with torch.no_grad():
  if not prompts:
    for t, seeds in TOPICS.items():
        for k, s in enumerate(seeds):
            ids = gt(s, return_tensors="pt").input_ids.repeat(C, 1)
            o = gm.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, top_k=50, temperature=0.9,
                            max_new_tokens=150, pad_token_id=gt.eos_token_id)
            for r in range(C): prompts.append({"topic": t, "seed": f"{t}{k}", "text": gt.decode(o[r], skip_special_tokens=True)})
    json.dump(prompts, open(PJ, "w"))
del gm
print(len(prompts), "prompts", flush=True)

# ---- 2. Granite prefills
tok = AutoTokenizer.from_pretrained(gdir)
m = AutoModelForCausalLM.from_pretrained(gdir, dtype=torch.bfloat16, experts_implementation="eager").eval()
L, E = m.config.num_hidden_layers, m.config.num_local_experts
routes = []
for li, layer in enumerate(m.model.layers):
    layer.block_sparse_moe.router.register_forward_hook(lambda mod, i, o, li=li: routes.append((li, o[2].detach().cpu().numpy().copy())))
rows, t0 = [], time.time()
with torch.no_grad():
    for _ in range(3): m(input_ids=tok("warm up the model " * 10, return_tensors="pt").input_ids)
    order = rng.permutation(len(prompts))                    # interleave topics so slow drift cannot masquerade as topic
    for n, pi in enumerate(order):
        p = prompts[pi]; full = tok(p["text"], return_tensors="pt").input_ids
        for cond, NP in (("fixed", 64), ("var", int(rng.integers(32, 129)))):
            if full.shape[1] < NP: continue
            ids = full[:, :NP]
            ws = []
            for _ in range(2):
                a = time.perf_counter(); m(input_ids=ids, use_cache=True); ws.append(time.perf_counter() - a)
            routes.clear()
            with profile(activities=[ProfilerActivity.CPU]) as pr: m(input_ids=ids, use_cache=True)
            ops = sorted((e.time_range.start, e.time_range.end, e.name) for e in pr.events() if e.name in AMX_OPS)
            hits = np.zeros((L, E), np.int16)
            for li, idx in routes:
                np.add.at(hits[li], idx.ravel(), 1)
            rows.append({"topic": p["topic"], "seed": p["seed"], "cond": cond, "n_p": NP, "ops": ops, "hits": hits,
                         "wall": float(np.median(ws)), "text": p["text"]})
        if n % 40 == 0: print(f"{n}/{len(prompts)} {p['topic']:12s} rows={len(rows)} ({time.time()-t0:.0f}s)", flush=True)
pickle.dump(rows, open(out, "wb")); print("saved", len(rows))

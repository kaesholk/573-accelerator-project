"""
Collect REAL op-level timelines of the AMX-relevant matmuls from GPT-2 small generation.
Per run: random topic (4), prompt length n_p in [16,192], generated tokens n_g in [20,100] (greedy, EOS ignored).
Saves, for each run, the start/end (us) of every matmul-class op, the phase it belongs to, and the true output token lengths.
"""
import os, pickle, sys, time
import numpy as np, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from torch.profiler import profile, ProfilerActivity, record_function

SP = os.path.dirname(os.path.abspath(__file__))
N_RUNS = int(os.environ.get("N_RUNS", 80))
torch.set_num_threads(1)
rng = np.random.default_rng(int(os.environ.get("SEED", 1)))
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()

TOPICS = {
 "cooking": ["Preheat the oven to 350 degrees and grease a large baking dish with butter.", "Simmer the tomato sauce with garlic, basil and a pinch of salt for twenty minutes.", "Whisk the eggs and sugar until the mixture turns pale and fluffy.", "Knead the dough on a floured surface, then let it rise in a warm bowl.", "Season the chicken with paprika and cumin before roasting it with potatoes.", "Chop the onions finely and saute them in olive oil until golden brown.", "Fold the flour into the batter gently so the cake stays light and moist.", "Toast the spices in a dry pan and grind them for the curry paste."],
 "medicine": ["The patient presented with a persistent cough, fever and shortness of breath.", "Doctors recommend monitoring blood pressure and cholesterol to reduce the risk of heart disease.", "The clinical trial measured the effect of the antibiotic on bacterial infections.", "Symptoms of diabetes include increased thirst, fatigue and frequent urination.", "A rash that spreads quickly should be examined by a physician as soon as possible.", "The surgeon explained the risks of the operation and the expected recovery time.", "Vaccines train the immune system to recognize and fight dangerous viruses.", "Chronic pain is often treated with physical therapy and carefully dosed medication."],
 "law": ["The defendant filed a motion to dismiss the complaint for lack of jurisdiction.", "Under the contract, the tenant must give sixty days written notice before moving out.", "The court held that the statute violated the constitutional right to free speech.", "Both parties signed a settlement agreement to avoid a lengthy trial.", "The plaintiff alleges that the company breached its fiduciary duty to shareholders.", "A will must be witnessed by two adults to be considered valid in most states.", "The judge granted the injunction pending a full hearing on the evidence.", "Intellectual property law protects patents, trademarks and copyrighted works."],
 "sports": ["The striker scored twice in the second half to win the championship match.", "She trained every morning for months before the marathon in Boston.", "The coach changed the lineup after the team lost three games in a row.", "Fans packed the stadium to watch the playoff game under the bright lights.", "He served an ace on match point and raised his racket to the crowd.", "The quarterback threw for three hundred yards and two touchdowns on Sunday.", "Swimmers dove into the pool as the starting buzzer echoed across the arena.", "The league announced a new schedule for the upcoming basketball season."],
}
topic_names = list(TOPICS)
AMX_OPS = {"aten::addmm", "aten::mm", "aten::bmm", "aten::_scaled_dot_product_flash_attention_for_cpu"}

def make_prompt(topic, n_p):
    ids = []
    sents = TOPICS[topic]
    k = int(rng.integers(len(sents)))
    while len(ids) < n_p:
        ids += tok(" " + sents[k % len(sents)])["input_ids"]; k += 1
    return ids[:n_p]

runs = []
t0 = time.time()
# warm-up: the first profiled generations include one-time initialisation (observed: 1,004 ms prefill)
for _ in range(4):
    wi = torch.tensor([make_prompt("cooking", 64)])
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as _p:
        o = model(input_ids=wi, use_cache=True); pk = o.past_key_values; nx = o.logits[:, -1].argmax(-1, keepdim=True)
        for _g in range(15):
            o = model(input_ids=nx, past_key_values=pk, use_cache=True); pk = o.past_key_values; nx = o.logits[:, -1].argmax(-1, keepdim=True)
for r in range(N_RUNS):
    topic = topic_names[int(rng.integers(4))]
    n_p = int(rng.integers(16, 193)); n_g = int(rng.integers(20, 101))
    ids = torch.tensor([make_prompt(topic, n_p)])
    out_ids = []
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as prof:
        with record_function("PHASE_prefill"):
            out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True); out_ids.append(int(nxt))
        for g in range(n_g - 1):
            with record_function(f"PHASE_step_{g}"):
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True); out_ids.append(int(nxt))
    phases, ops = [], []
    for e in prof.events():
        if e.name.startswith("PHASE_"):
            phases.append((e.name, e.time_range.start, e.time_range.end))
        elif e.name in AMX_OPS:
            ops.append((e.time_range.start, e.time_range.end, e.name))
    phases.sort(key=lambda x: x[1]); ops.sort()
    runs.append({"topic": topic, "n_p": n_p, "n_g": n_g, "phases": phases, "ops": ops,
                 "out_tok_len": [len(tok.decode([i])) for i in out_ids], "out_text": tok.decode(out_ids)[:80]})
    if r % 10 == 0 or r == N_RUNS - 1:
        print(f"run {r+1}/{N_RUNS} topic={topic:8s} n_p={n_p:3d} n_g={n_g:3d} ops={len(ops)} ({time.time()-t0:.0f}s)  sample: {runs[-1]['out_text']!r}", flush=True)
pickle.dump(runs, open(os.path.join(SP, os.environ.get("OUT", "traces/gpt2_traces.pkl")), "wb"))
print("saved", len(runs), "runs")

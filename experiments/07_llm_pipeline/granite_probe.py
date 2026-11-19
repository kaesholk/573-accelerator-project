import sys, collections, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.profiler import profile, ProfilerActivity
P=sys.argv[1]
tok=AutoTokenizer.from_pretrained(P); m=AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, experts_implementation="eager").eval()
torch.set_num_threads(1)
print(m.config.model_type, m.config.num_local_experts, m.config.num_experts_per_tok, m.config.num_hidden_layers, getattr(m.config,'_experts_implementation',None))
for txt in ["Preheat the oven and whisk the eggs with sugar until fluffy, then fold in the flour.", "The defendant filed a motion to dismiss the complaint for lack of jurisdiction."]:
    ids=tok(txt,return_tensors='pt').input_ids
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as pr:
        o=m(input_ids=ids,use_cache=True)
    c=collections.Counter(e.name for e in pr.events() if e.name in("aten::addmm","aten::mm","aten::bmm","aten::linear","aten::_grouped_mm","aten::matmul","aten::_scaled_dot_product_flash_attention_for_cpu"))
    print(ids.shape[1], dict(c))

#!/usr/bin/env python3
"""生成 notebooks/bestof_colab.ipynb：DPO 模型 每题出 N 条，打分器挑一条，存全部候选（策略离线再比）。"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import dump_nb
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = open(os.path.join(ROOT, "scripts/reply_clean.py"), encoding="utf-8").read().split('"""', 2)[2].strip()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
md("""
# @@PERSON@@ · DPO 模型 出 8 条再挑

DPO 模型 每题出 8 条，打分器给每条打分，全部存下来（挑法在电脑上再比，不用重跑）。不改任何模型。
选 L4 或 A100，全部运行（粗估 30–40 分钟）。跑完回 Claude Code 说“跑完了”。
""")
code("""
!pip install -q -U bitsandbytes peft accelerate
from google.colab import drive
drive.mount('/content/drive')
import os, json, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
BASE = '/content/drive/MyDrive/Chatbot'
RR = f'{BASE}/rerank'
DPO_DIR = f'{BASE}/models/@@SLUG@@-Qwen3-14B-Base-dpo-lora'
CLF = f'{RR}/clf-lora/clf'
for p in (f'{DPO_DIR}/adapter_config.json', f'{DPO_DIR}/fixed_tokens.pt', f'{CLF}/adapter_config.json', f'{BASE}/judge/prompts_eval.jsonl'):
    assert os.path.exists(p), p
tok = AutoTokenizer.from_pretrained(DPO_DIR)
model = AutoModelForCausalLM.from_pretrained('unsloth/Qwen3-14B-Base-unsloth-bnb-4bit', device_map={'': 0}, torch_dtype=torch.bfloat16)
emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
with torch.no_grad():
    for i, (e, h) in torch.load(f'{DPO_DIR}/fixed_tokens.pt').items():
        emb[i] = e.to(emb.device, emb.dtype); head[i] = h.to(head.device, head.dtype)
model = PeftModel.from_pretrained(model, DPO_DIR, adapter_name='dpo')
model.load_adapter(CLF, adapter_name='clf')
model.eval(); lm = model.get_base_model()
PAD = tok.convert_tokens_to_ids('<|endoftext|>'); END = tok.convert_tokens_to_ids('<|im_end|>')
print('就绪', torch.cuda.get_device_name(0))
""")
code(CLEAN)
md("## 1. 每题出 8 条（温度和评测一样：0.9）")
code("""
SYSTEM = '@@SYSTEM@@'
rd = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
E = lambda s: tok(s, add_special_tokens=False).input_ids
def prompt(ctx):
    m = [('system', SYSTEM)] + [(x['role'], x['content']) for x in ctx]
    return E(''.join(f'<|im_start|>{r}\\n{c}<|im_end|>\\n' for r, c in m) + '<|im_start|>assistant\\n')
STOP_RE = re.compile(r'<\\|[^|>]+\\|>')
N = 8
@torch.no_grad()
def gen(ctxs):
    ids = [prompt(c) for c in ctxs]; n = max(map(len, ids))
    x = torch.full((len(ids), n), PAD, device='cuda'); a = torch.zeros_like(x)
    for k, s in enumerate(ids): x[k, n - len(s):] = torch.tensor(s); a[k, n - len(s):] = 1
    model.set_adapter('dpo')
    out = model.generate(input_ids=x, attention_mask=a, max_new_tokens=96, do_sample=True, temperature=0.9, top_p=0.9, top_k=50,
                         num_return_sequences=N, eos_token_id=[END, PAD], pad_token_id=PAD)
    txt = [cut_reply(STOP_RE.split(tok.decode(o[n:], skip_special_tokens=False))[0]) for o in out]
    return [txt[k * N:(k + 1) * N] for k in range(len(ids))]
""")
md("## 2. 打分")
code("""
def clf_ids(ctx, t):
    who = {'user': '朋友', 'assistant': 'TA'}
    s = '\\n'.join(f"{who[m['role']]}：{m['content']}" for m in ctx[-12:])
    return E(f"微信聊天：\\n{s}\\n\\nTA的候选回复：{t}\\n\\n这条回复接得上朋友刚说的话吗（不编事、不自相矛盾、不答非所问）？答：")[-1400:]
YES, NO = E('是')[0], E('否')[0]
@torch.no_grad()
def clf_score(ctx, texts):
    ids = [clf_ids(ctx, t) for t in texts]; n = max(map(len, ids))
    x = torch.full((len(ids), n), PAD, device='cuda'); a = torch.zeros_like(x)
    for k, s in enumerate(ids): x[k, :len(s)] = torch.tensor(s); a[k, :len(s)] = 1
    model.set_adapter('clf')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = lm.model(input_ids=x, attention_mask=a, use_cache=False).last_hidden_state
    last = torch.stack([h[k, len(s) - 1] for k, s in enumerate(ids)]).float()
    o = last @ lm.lm_head.weight[[YES, NO]].float().T
    return (o[:, 0] - o[:, 1]).tolist()
def run(items, path, bs=4):
    done = {x['id'] for x in rd(path)} if os.path.exists(path) else set()
    todo = [x for x in items if x['id'] not in done]
    t0 = time.time()
    for b in range(0, len(todo), bs):
        q = todo[b:b + bs]; torch.manual_seed(1000 + b)
        for x, c in zip(q, gen([x['context'] for x in q])):
            row = {'id': x['id'], 'cands': c, 'scores': clf_score(x['context'], c), 'loop': [is_loop(t) for t in c]}
            with open(path, 'a', encoding='utf-8') as f: f.write(json.dumps(row, ensure_ascii=False) + '\\n')
        if (b // bs) % 5 == 0: print(b + len(q), '/', len(todo), f'{(time.time() - t0) / 60:.0f}min')
run(rd(f'{BASE}/judge/prompts_eval.jsonl'), f'{RR}/bestof_eval.jsonl')
_h = f'{BASE}/rlaif/run1/heldout.jsonl'          # 多轮留出题，可选
if os.path.exists(_h): run(rd(_h), f'{RR}/bestof_held.jsonl')
print('完成。回 Claude Code 说“跑完了”')
""")
nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cells}
dump_nb(nb, os.path.join(ROOT, "notebooks/bestof_colab.ipynb"))

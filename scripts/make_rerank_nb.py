#!/usr/bin/env python3
"""生成 notebooks/rerank_colab.ipynb：验证“生成几条再挑”的打分器（不改聊天模型）。"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import dump_nb
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
md("""
# @@PERSON@@ · 挑选打分器验证

不改聊天模型。算两种分：① SFT 模型的似然（有上下文 vs 没上下文）；② 在同一个 14B 底模上训一个“接不接得上”的小 LoRA。
选 L4 或 A100，全部运行（L4 粗估 1–1.5 小时）。跑完回 Claude Code 说“跑完了”。结果存 Drive 的 `Chatbot/rerank/`。
""")
code("""
!pip install -q -U bitsandbytes peft accelerate
from google.colab import drive
drive.mount('/content/drive')
import os, json, math, random, time
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig
BASE = '/content/drive/MyDrive/Chatbot'
RR = f'{BASE}/rerank'
SFT_DIR = f'{BASE}/models/@@SLUG@@-Qwen3-14B-Base-lora'
assert os.path.exists(f'{RR}/items.jsonl') and os.path.exists(f'{SFT_DIR}/adapter_config.json')
items = [json.loads(l) for l in open(f'{RR}/items.jsonl', encoding='utf-8')]
print(len(items), '题', torch.cuda.get_device_name(0))
REPO = 'unsloth/Qwen3-14B-Base-unsloth-bnb-4bit'
tok = AutoTokenizer.from_pretrained(SFT_DIR)
model = AutoModelForCausalLM.from_pretrained(REPO, device_map={'': 0}, torch_dtype=torch.bfloat16)
fp = f'{SFT_DIR}/fixed_tokens.pt'
emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
with torch.no_grad():
    for i, (e, h) in torch.load(fp).items():
        emb[i] = e.to(emb.device, emb.dtype); head[i] = h.to(head.device, head.dtype)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
model = PeftModel.from_pretrained(model, SFT_DIR, adapter_name='sft', is_trainable=False)
model.add_adapter('clf', LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
lm = model.get_base_model()          # transformer + lm_head，LoRA 已经插在里面
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|endoftext|>')
def hidden(ids):                     # ids: list[list[int]]，右填充
    n = max(map(len, ids))
    x = torch.full((len(ids), n), PAD, dtype=torch.long, device='cuda'); a = torch.zeros_like(x)
    for k, s in enumerate(ids):
        x[k, :len(s)] = torch.tensor(s); a[k, :len(s)] = 1
    return lm.model(input_ids=x, attention_mask=a, use_cache=False).last_hidden_state
print('模型就绪')
""")
md("## 1. 似然打分（SFT 模型）")
code("""
SYSTEM = '@@SYSTEM@@'
E = lambda s: tok(s, add_special_tokens=False).input_ids
def prompt(ctx):
    m = [('system', SYSTEM)] + [(x['role'], x['content']) for x in ctx[-12:]]
    return E(''.join(f'<|im_start|>{r}\\n{c}<|im_end|>\\n' for r, c in m) + '<|im_start|>assistant\\n')
@torch.no_grad()
def loglik(pairs, bs=16):             # pairs: [(prompt_ids, reply_ids)] -> 每条的总 logp
    out = [0.0] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][0]) + len(pairs[k][1]))
    for b in range(0, len(order), bs):
        ks = order[b:b + bs]
        h = hidden([pairs[k][0] + pairs[k][1] for k in ks])
        for r, k in enumerate(ks):
            p, q = pairs[k]
            lo = lm.lm_head(h[r, len(p) - 1:len(p) + len(q) - 1]).float()
            out[k] = F.log_softmax(lo, -1).gather(1, torch.tensor(q, device='cuda')[:, None]).sum().item()
        if b // bs % 20 == 0: print(b, '/', len(order))
    return out
model.set_adapter('sft'); model.eval()
END = tok.convert_tokens_to_ids('<|im_end|>')
flat = [(i, j) for i, x in enumerate(items) for j in range(len(x['cands']))]
rep = {k: E(items[k[0]]['cands'][k[1]]['text']) + [END] for k in flat}
empty = prompt([])                    # 没有上下文
lc = loglik([(prompt(items[i]['context']), rep[(i, j)]) for i, j in flat])
lu = loglik([(empty, rep[k]) for k in flat])
scores = {f"{items[i]['set']}|{items[i]['id']}|{j}": {'lc': a, 'lu': b, 'n': len(rep[(i, j)])} for (i, j), a, b in zip(flat, lc, lu)}
json.dump(scores, open(f'{RR}/scores_lik.json', 'w'))
print('似然分存好了')
""")
md("## 2. 训练打分器（只用 real1 的 80% 的对话，其他当测试）")
code("""
def clf_ids(x, t):
    who = {'user': '朋友', 'assistant': 'TA'}
    s = '\\n'.join(f"{who[m['role']]}：{m['content']}" for m in x['context'][-12:])
    return E(f"微信聊天：\\n{s}\\n\\nTA的候选回复：{t}\\n\\n这条回复接得上朋友刚说的话吗（不编事、不自相矛盾、不答非所问）？答：")[-1400:]
YES, NO = E('是'), E('否')
assert len(YES) == len(NO) == 1
YES, NO = YES[0], NO[0]
def logit(ids):
    h = hidden(ids)
    last = torch.stack([h[r, len(s) - 1] for r, s in enumerate(ids)])
    w = lm.lm_head.weight[[YES, NO]].float()
    o = last.float() @ w.T
    return o[:, 0] - o[:, 1]
rng = random.Random(7)
real = [x for x in items if x['set'] == 'real1']
convs = sorted({x['conv'] for x in real}); rng.shuffle(convs)
test_c = set(convs[:len(convs) // 5])
tr = [(clf_ids(x, c['text']), float(c['y'])) for x in real if x['conv'] not in test_c for c in x['cands']]
print('训练', len(tr), '条；测试对话', len(test_c), '个')
model.set_adapter('clf'); model.train()
for n, p in model.named_parameters(): p.requires_grad = 'lora_' in n and '.clf.' in n
params = [p for p in model.parameters() if p.requires_grad]
print('可训练参数', sum(p.numel() for p in params))
EPOCHS, BS, ACC = 2, 8, 2
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
steps = EPOCHS * math.ceil(len(tr) / BS); t0 = time.time(); k = 0
for ep in range(EPOCHS):
    rng.shuffle(tr); run = []
    for b in range(0, len(tr), BS):
        batch = tr[b:b + BS]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = logit([a for a, _ in batch])
        loss = F.binary_cross_entropy_with_logits(z.float(), torch.tensor([y for _, y in batch], device='cuda')) / ACC
        loss.backward(); run.append(loss.item() * ACC); k += 1
        if (b // BS + 1) % ACC == 0 or b + BS >= len(tr):
            for g in opt.param_groups: g['lr'] = 1e-4 * min(1, k / 20) * max(0.05, 1 - k / steps)
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if k % 25 == 0: print(f'{k}/{steps} loss {sum(run[-25:]) / len(run[-25:]):.3f} {(time.time() - t0) / 60:.0f}min')
model.save_pretrained(f'{RR}/clf-lora', selected_adapters=['clf'])
""")
md("## 3. 给所有候选打分并存")
code("""
model.eval()
res = {}
@torch.no_grad()
def score_all():
    ks = [(i, j) for i, x in enumerate(items) for j in range(len(x['cands']))]
    ids = {k: clf_ids(items[k[0]], items[k[0]]['cands'][k[1]]['text']) for k in ks}
    ks.sort(key=lambda k: len(ids[k]))
    for b in range(0, len(ks), 24):
        q = ks[b:b + 24]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = logit([ids[k] for k in q])
        for k, v in zip(q, z.float().tolist()):
            x = items[k[0]]; res[f"{x['set']}|{x['id']}|{k[1]}"] = v
score_all()
json.dump({'clf': res, 'test_convs': sorted(test_c)}, open(f'{RR}/scores_clf.json', 'w'))
print('完成。回 Claude Code 说“跑完了”')
""")
nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cells}
dump_nb(nb, os.path.join(ROOT, "notebooks/rerank_colab.ipynb"))

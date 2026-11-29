#!/usr/bin/env python3
"""生成 notebooks/rlaif_colab.ipynb（多轮 RLAIF：生成服务 + 训练）。先跑 make_judge_nb.py，本脚本复用它的代码。
用法: python3 scripts/make_rlaif_nb.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import dump_nb
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = json.load(open(os.path.join(ROOT, "notebooks/judge_dpo_colab.ipynb"), encoding="utf-8"))["cells"]
src = ["".join(c["source"]) for c in J if c["cell_type"] == "code"]
setup = next(s for s in src if s.startswith("POLICY"))
helper = next(s for s in src if s.startswith("import os, re, json"))
stageA = next(s for s in src if "def load_policy" in s)
stageC = next(s for s in src if s.startswith("BETA"))
load = stageA[stageA.index("STOP_RE ="):stageA.index("SFT_DIR =")]
def cut(s, a, b):
    i, j = s.index(a), s.index(b)
    return s[:i] + s[j:]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# @@PERSON@@ · 多轮 RLAIF

Sonnet（你电脑上的 Claude Code，用订阅）演“你”，和模型聊 6 轮；模型每轮出 4 条，Sonnet 只挑、不替TA写。挑出来的好/差对再拿来训练。

1. 选 L4 或 A100，运行第 0 步的两格和第 1 步，然后**让第 1 步一直开着**，回 Claude Code 说“开始 RLAIF”
2. 聊完后 Claude 会把训练对传到 Drive，然后告诉你：重启会话 → 第 0 步两格 → 第 2 步、第 3 步
""")
md("## 0. 准备（每次重启后都要运行这两格）")
code(setup)
code(helper)
md("## 1. 生成服务：读 Drive 里的 `rlaif/RUN/in_*.jsonl`，写 `out_*.jsonl`\n\n停不动的时候：看最后一行提示。要停就点停止按钮。")
code("""
RUN = 'run1'           # @param {type:"string"}
IDLE_MIN = 120         # @param {type:"integer"}
import time, torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
""" + load + """
RDIR = f'{BASE}/rlaif/{RUN}'
os.makedirs(RDIR, exist_ok=True)
CUR = f'{OUT}/@@SLUG@@-{POLICY}-dpo-lora'
print('加载', CUR)
model, tok = load_policy(CUR)
FastLanguageModel.for_inference(model)
print('好了，等 Claude 的题目（', RDIR, '）。请让这一格一直开着')
last, tick = time.time(), 0
while time.time() - last < IDLE_MIN * 60:
    todo = []
    for f in sorted(os.listdir(RDIR)):
        if f.startswith('in_') and f.endswith('.jsonl') and not os.path.exists(f'{RDIR}/out_{f[3:]}'):
            todo.append(f)
    if not todo:
        time.sleep(10)
        tick += 1
        if tick % 30 == 0:
            print(time.strftime('%H:%M'), '还在等…')
        continue
    for f in todo:
        try:
            rows = read_jsonl(f'{RDIR}/{f}')
            assert rows and all(r['context'] for r in rows)
        except Exception as e:
            print('还没同步完，等一下：', f, type(e).__name__)
            time.sleep(10)
            continue
        out = []
        for b in range(0, len(rows), 8):
            batch = rows[b:b + 8]
            res = generate_batch(model, tok, [policy_prompt(tok, x['context']) for x in batch], 4)
            out += [{'id': x['id'], 'cands': t} for x, (t, _s) in zip(batch, res)]
        tmp = f'/content/out_{f[3:]}'
        with open(tmp, 'w', encoding='utf-8') as g:
            for r in out:
                g.write(json.dumps(r, ensure_ascii=False) + chr(10))
        import shutil
        shutil.copy(tmp, f'{RDIR}/out_{f[3:]}')
        print(time.strftime('%H:%M'), f, '→', f'out_{f[3:]}', len(out), '段')
        last = time.time()
print('等太久了，停了。重新运行这一格可以继续')
""")
md("## 2. 训练（等 Claude 说可以了再跑；先重启会话、运行第 0 步的两格）\n\n从现在的版本接着训，参考模型也是它。旧版在保存前才改名备份，中途失败不会丢。")
t = cut(stageC, "pairs = build_pairs", "import statistics as _st")
t = t.replace("BETA = 0.2 ", "RUN = 'run1'           # @param {type:\"string\"}\nKEEP_N = 300           # @param {type:\"integer\"}\nBETA = 0.2 ", 1)
for a in ("USE_REAL = True  # @param {type:\"boolean\"}\n", "USE_CHAT = True  # @param {type:\"boolean\"}\n", "CHAT_REPEAT = 3  # @param {type:\"slider\", min:1, max:5, step:1}\n",
          "USE_MISMATCH = True  # @param {type:\"boolean\"}\n", "MISMATCH_N = 1000    # @param {type:\"integer\"}\n"):
    assert a in t, a
    t = t.replace(a, "")
t = t.replace("DPO_EPOCHS = 1 ", "DPO_EPOCHS = 2 ", 1)
t = t.replace("SFT_DIR = find_adapter(POLICY)", "SFT_DIR = find_adapter(POLICY, 'dpo-lora')     # 从现在的版本接着训")
t = t.replace("同一个 SFT LoRA 再加载一份", "同一个 LoRA 再加载一份")
i = t.index("import statistics as _st")
t = t[:i] + """import random
_pf = f'{BASE}/rlaif/{RUN}/rlaif_pairs.jsonl'
rl = [{'prompt': render(x['context']), 'chosen': x['chosen'], 'rejected': x['rejected']} for x in read_jsonl(_pf)]
assert rl, f'没有 {_pf}：Claude 还没传训练对'
old = [x for x in build_pairs(read_jsonl(f'{WORK}/ranked_{POLICY}.jsonl'), {x['id']: x for x in dpo_prompts}, render, use_real=True, len_ratio=LEN_RATIO)]
random.Random(0).shuffle(old)
pairs = rl + old[:KEEP_N]                  # 混一点旧对，防止语气跑偏
random.Random(0).shuffle(pairs)
print(f'RLAIF {len(rl)} 对 + 旧的 {len(pairs) - len(rl)} 对')
""" + t[i:]
# 旧版备份挪到保存之前
a, b = t.index("# 上一版 DPO 的结果改名"), t.index("print('示例：'")
block = t[a:b]
t = t[:a] + t[b:]
t = t.replace("model.save_pretrained(DPO_DIR", block.replace("新版从 SFT 重新训", "新版保存成默认") + "model.save_pretrained(DPO_DIR", 1)
t = t.replace("if os.path.exists(fp):\n    import shutil\n    shutil.copy(fp,", "if fixed is not None:\n    torch.save(fixed, ", 1).replace("torch.save(fixed,  f'{DPO_DIR}/fixed_tokens.pt')", "torch.save(fixed, f'{DPO_DIR}/fixed_tokens.pt')")
t = t.replace("# 同一个 LoRA 再加载一份", "fixed = torch.load(fp) if os.path.exists(fp) else None\n\n# 同一个 LoRA 再加载一份", 1)
code(t)
md("## 3. 新模型在留出题上回复（接着上一格跑）")
evalc = next(s for s in src if s.startswith("# DPO 模型对验证集"))
evalc = evalc[:evalc.index("# 多轮评测")] + """held = read_jsonl(f'{BASE}/rlaif/{RUN}/heldout.jsonl')
gen_eval(model, tok, held, f'{BASE}/rlaif/{RUN}/heldout_new.jsonl')
print('完成。回 Claude Code 说“跑完了”')
"""
code(evalc)
nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cells}
dump_nb(nb, os.path.join(ROOT, "notebooks/rlaif_colab.ipynb"))
print("ok", len(cells))

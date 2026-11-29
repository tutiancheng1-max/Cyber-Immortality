import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import dump_nb
import json, os, sys

cells = []
import re as _re
CLEAN_SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reply_clean.py'), encoding='utf-8').read()
CLEAN_SRC = _re.sub(r'^\"\"\"[\s\S]*?\"\"\"\n', '', CLEAN_SRC).strip()
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# @@PERSON@@ 聊天模型 · Claude 评委 + DPO

评委是 **Claude（用你的订阅，在电脑上的 Claude Code 里打分）**，不走 API。Colab 负责生成和训练，打分在本地做：

| 阶段 | 在哪 | 做什么 | 产出（Drive 的 `Chatbot/judge/`） |
|---|---|---|---|
| **A** | Colab（L4 / A100） | SFT 模型对每段对话生成 4 个候选；对验证集各生成 1 个回复 | `cands_*.jsonl`、`eval_*.jsonl` |
| **B** | 你的电脑 | 下载 `judge/` → Claude 排序、打分 → 上传结果 | `ranked_*.jsonl`、`score_*.jsonl` |
| **C** | Colab（L4 / A100） | 用排序结果做 DPO，存新 LoRA；对验证集生成回复 | `models/@@SLUG@@-*-dpo-lora`、`eval_dpo-*.jsonl` |
| **D** | 你的电脑 | 再下载一次 → Claude 给 DPO 的回复打分 → 上传 | `score_dpo-*.jsonl` |
| **对比** | Colab（不用 GPU） | 评委分数 + 说话风格统计并排比较 | 对比表 |

Colab 的阶段开始前：代码执行程序 → 重启会话 → 运行第 0 步的两格。中途断线也没关系，每一步都会跳过已经做完的部分。

前提：已经用 `train_colab.ipynb` 训好了 SFT LoRA（存在 Drive 的 `Chatbot/models/`）。
""")

md("## 0. 准备（每次重启后都要运行这两格）")
code(r"""
POLICY = 'Qwen3-14B-Base'  # @param ['Qwen2.5-3B', 'Qwen2.5-7B', 'Qwen2.5-14B', 'Qwen2.5-32B', 'Qwen3-14B-Base']

!pip install -q --upgrade unsloth unsloth_zoo

from google.colab import drive
drive.mount('/content/drive')
import os
BASE = '/content/drive/MyDrive/Chatbot'
DATA, OUT, WORK = f'{BASE}/data', f'{BASE}/models', f'{BASE}/judge'
os.makedirs(WORK, exist_ok=True)
""")
code(r"""
import os, re, json, random, gc

SYSTEM = '@@SYSTEM@@'  # 必须和训练时一样
N_DPO = 1200   # 用多少段对话做 DPO（训练集里取）
N_EVAL = 200   # 用多少段对话做评测（验证集里取，模型没见过）

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.exists(p) else []

def append_jsonl(p, rows):
    with open(p, 'a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def done_ids(p):
    return {r['id'] for r in read_jsonl(p)}

def find_adapter(model_name, suffix='lora'):
    cands = [f'{OUT}/@@SLUG@@-{model_name}-{suffix}', f"{OUT}/@@SLUG@@-{model_name.split('-')[-1]}-{suffix}"]
    for p in cands:
        if os.path.exists(f'{p}/adapter_config.json'):
            return p
    raise FileNotFoundError(f'没找到 {cands[0]}；Drive 的 models/ 里有：{os.listdir(OUT) if os.path.exists(OUT) else "（空）"}')

# ---------- 从训练/验证数据里抽“上下文 → TA的真实回复” ----------
def turn_prompts(samples, per_sample, seed, ctx_turns=12):
    rng = random.Random(seed)
    out = []
    for si, s in enumerate(samples):
        msgs = s['messages']
        idx = [i for i, m in enumerate(msgs) if m['role'] == 'assistant' and i >= 2]
        pick = idx if per_sample is None else rng.sample(idx, min(per_sample, len(idx)))
        for i in sorted(pick):
            ctx = msgs[1:i][-ctx_turns:]
            while ctx and ctx[0]['role'] != 'user':
                ctx = ctx[1:]
            if ctx:
                out.append({'id': f'{si}-{i}', 'date': s['date'], 'context': ctx, 'real': msgs[i]['content']})
    rng.shuffle(out)
    return out

def get_prompt_sets():
    # 只在第一次生成并存到 Drive，之后每次都读同一份，保证各阶段、各模型比的是同一批对话
    pd, pe = f'{WORK}/prompts_dpo.jsonl', f'{WORK}/prompts_eval.jsonl'   # 不能以 eval_ 开头，那是模型输出的命名
    if not os.path.exists(pd):
        append_jsonl(pd, turn_prompts(read_jsonl(f'{DATA}/train.jsonl'), 2, seed=0)[:N_DPO])
    if not os.path.exists(pe):
        ev = turn_prompts(read_jsonl(f'{DATA}/val.jsonl'), None, seed=1)[:N_EVAL]
        append_jsonl(pe, ev)
        append_jsonl(f'{WORK}/eval_real.jsonl', [{'id': x['id'], 'cands': [x['real']]} for x in ev])  # 真实回复也让评委打分，当“满分参照”
    return read_jsonl(pd), read_jsonl(pe)

# ---------- 显示用 ----------
def fmt_context(ctx, last=8):
    who = {'user': '朋友', 'assistant': '@@PERSON@@'}
    return '\n'.join(f"{who[m['role']]}: {m['content'].replace(chr(10), ' / ')}" for m in ctx[-last:])

def fmt_reply(t):
    return t.replace('\n', ' / ') if t.strip() else '（空）'

def build_pairs(ranked, prompts_by_id, render_prompt, use_real=True, len_ratio=2.0):
    # 好 vs 差。len_ratio：差回复最多比好回复长几倍（好回复不足 4 字按 4 字算）。
    # 不限的话，差回复大多是又长又乱的，DPO 会学成“越短越好”。
    # 所以从排名最后往上找第一个长度不超标的当“差”；找不到就跳过这一对。len_ratio=0 表示不限长度。
    def ok(good, bad):
        return not len_ratio or len(bad.strip()) <= len_ratio * max(len(good.strip()), 4)
    pairs = []
    for r in ranked:
        p = prompts_by_id.get(r['id'])
        if not p or len(r['ranking']) < 2:
            continue
        prompt = render_prompt(p['context'])
        best = r['ranking'][0]
        bad = [t for t in reversed(r['ranking'][1:]) if ok(best, t)]
        if bad:
            pairs.append({'prompt': prompt, 'chosen': best, 'rejected': bad[0]})
        real = p['real'].strip()
        if use_real and real and real not in (t.strip() for t in r['ranking']):
            bad = [t for t in reversed(r['ranking']) if ok(real, t)]
            if bad:
                pairs.append({'prompt': prompt, 'chosen': p['real'], 'rejected': bad[0]})   # 真实回复永远比候选好
    return pairs

# 错配对：专治“鸡同鸭讲”。好 = 这段对话里该说的话；差 = 别的对话里的话（语气一样像TA，唯一的错就是接不上）
GEN_RE = re.compile(r'\[[^\[\]\n]{1,12}\]|[哈嗯哦噢啊呀吧呢嘛诶唉]|[\U0001F300-\U0001FAFF\u2600-\u27BF]|[\s，。,.!！?？~～…、]')

def mismatch_pairs(items, render_prompt, n, seed=0, len_ratio=2.0):
    # items: [(对话编号, 上下文, 这段对话里该说的话)]
    rng = random.Random(seed)
    items = [x for x in items if len(GEN_RE.sub('', x[2])) >= 3]      # “嗯”“哈哈哈”放哪都接得上，不能算错配
    out = []
    for cid, ctx, good in rng.sample(items, min(n, len(items))):
        g = good.strip()
        for _try in range(50):
            oid, _octx, other = rng.choice(items)
            o = other.strip()
            if oid.split('-')[0] != cid.split('-')[0] and o != g and len(o) <= len_ratio * max(len(g), 4) and len(g) <= len_ratio * max(len(o), 4):
                out.append({'prompt': render_prompt(ctx), 'chosen': good, 'rejected': other})
                break
    return out

""" + "\n\n# ---- reply cleanup (same as scripts/reply_clean.py) ----\n" + CLEAN_SRC + r"""

dpo_prompts, eval_prompts = get_prompt_sets()
print('DPO 用', len(dpo_prompts), '段；评测用', len(eval_prompts), '段')
""")

md(r"""
---
# 阶段 A：用 SFT 模型生成候选（L4 / A100）

第一次大约 20–40 分钟。

**SFT 模型重新训练/修复过之后**再跑这一步：旧模型生成的文件会自动改名成 `-v1`（对比表里会多一行 `sft-…-v1`，方便看修复前后的区别）。
勾着 `REUSE_OLD` 时，旧候选里“自己停下来、没复读”的会留下来（会先截掉乱码），只补生成缺的，大约省一半时间。
评测用的 200 条回复全部用新模型重新生成，因为这就是在测新模型。
""")
code(r"""
import torch, glob
from tqdm.auto import tqdm
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

REUSE_OLD = True   # @param {type:"boolean"}
# If the SFT model was retrained or repaired, the old candidates are renamed to -v1 (-v2...) automatically.
# With REUSE_OLD checked, old candidates that "stopped on their own and didn't loop" are kept, and only the missing ones get generated.

STOP_RE = re.compile(r'<\|[^|>]+\|>')   # cut at any special marker (end, next turn, padding)
STATS = {'n': 0, 'stopped': 0}

def load_policy(adapter_dir):
    model, tok = FastLanguageModel.from_pretrained(adapter_dir, max_seq_length=4096, load_in_4bit=True)
    tok = get_chat_template(tok, chat_template='qwen-2.5')
    fp = f'{adapter_dir}/fixed_tokens.pt'
    if os.path.exists(fp):   # the chat-marker vectors the Base model was patched with during training
        emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        with torch.no_grad():
            for i, (e, h) in torch.load(fp).items():
                emb[i] = e.to(emb.device, emb.dtype)
                head[i] = h.to(head.device, head.dtype)
    return model, tok

def policy_prompt(tok, ctx):
    return tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}] + ctx, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate_batch(model, tok, prompts, n, temperature=0.9, max_new_tokens=96):
    # Returns, for each prompt: ([n cleaned replies], [whether each one stopped on its own])
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = '<|endoftext|>'
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    stop = [i for i in tok.convert_tokens_to_ids(['<|im_end|>', '<|endoftext|>']) if isinstance(i, int)]
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                         top_p=0.9, top_k=50, num_return_sequences=n, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    L = enc.input_ids.shape[1]
    texts, stops = [], []
    for o in out:
        s = any(t in stop for t in o[L:].tolist())
        STATS['n'] += 1
        STATS['stopped'] += s
        texts.append(cut_reply(STOP_RE.split(tok.decode(o[L:], skip_special_tokens=False))[0]))
        stops.append(s)
    return [(texts[k * n:(k + 1) * n], stops[k * n:(k + 1) * n]) for k in range(len(prompts))]

SFT_DIR = find_adapter(POLICY)
SFT_VER = int(os.path.getmtime(f'{SFT_DIR}/adapter_model.safetensors'))   # used to tell which version of the SFT model produced it
CANDS, EVAL = f'{WORK}/cands_{POLICY}.jsonl', f'{WORK}/eval_sft-{POLICY}.jsonl'

def archive_if_old(path, scored):
    # If the file was generated by an older SFT model: rename it (and the matching ranked/score files) to -vN
    rows = read_jsonl(path)
    if not rows or rows[0].get('sft') == SFT_VER:
        return
    k = 1
    while os.path.exists(path.replace('.jsonl', f'-v{k}.jsonl')):
        k += 1
    for p in (path, scored):
        if os.path.exists(p):
            os.rename(p, p.replace('.jsonl', f'-v{k}.jsonl'))
            print('Generated by the old SFT model, renamed:', os.path.basename(p), '→', os.path.basename(p).replace('.jsonl', f'-v{k}.jsonl'))

archive_if_old(CANDS, f'{WORK}/ranked_{POLICY}.jsonl')
archive_if_old(EVAL, f'{WORK}/score_sft-{POLICY}.jsonl')

reuse = {}
olds = sorted(glob.glob(f'{WORK}/cands_{POLICY}-v*.jsonl'), key=lambda p: int(re.search(r'-v(\d+)\.jsonl$', p).group(1)))
if REUSE_OLD and olds:
    for r in read_jsonl(olds[-1]):
        if 'stopped' in r:      # produced by the new stage A: already cleaned, and we know whether each one stopped
            keep = [t for t, s in zip(r['cands'], r['stopped']) if s and t and not is_loop(t)]
        else:                   # older stage A: raw text, judge it with usable()
            keep = [u for u in map(usable, r['cands']) if u]
        reuse[r['id']] = list(dict.fromkeys(keep))[:4]
    print(f'Reusing {sum(map(len, reuse.values()))} old candidates from {os.path.basename(olds[-1])}')

print('Loading SFT:', SFT_DIR)
model, tok = load_policy(SFT_DIR)
FastLanguageModel.for_inference(model)

def run_cands(items, out_path, n=4, bs=8):
    done = done_ids(out_path)
    groups = {}
    for x in items:
        if x['id'] not in done:
            groups.setdefault(n - len(reuse.get(x['id'], [])), []).append(x)   # group by how many are missing
    print(os.path.basename(out_path), ': done', len(done), ', still to do', sum(map(len, groups.values())),
          '; new candidates to generate', sum(k * len(v) for k, v in groups.items()))
    for need, xs in sorted(groups.items()):
        b = max(1, bs * n // max(need, 1))      # fewer missing per item means more items per batch
        for i in tqdm(range(0, len(xs), b), desc=f'missing {need}'):
            batch = xs[i:i + b]
            outs = generate_batch(model, tok, [policy_prompt(tok, x['context']) for x in batch], need) if need else [([], [])] * len(batch)
            rows = []
            for x, (texts, stops) in zip(batch, outs):
                old = reuse.get(x['id'], [])
                rows.append({'id': x['id'], 'cands': old + texts, 'stopped': [True] * len(old) + stops, 'n_old': len(old), 'sft': SFT_VER})
            append_jsonl(out_path, rows)

def run_eval(items, out_path, bs=16):
    done = done_ids(out_path)
    todo = [x for x in items if x['id'] not in done]
    print(os.path.basename(out_path), ': done', len(done), ', still to do', len(todo))
    for i in tqdm(range(0, len(todo), bs)):
        batch = todo[i:i + bs]
        outs = generate_batch(model, tok, [policy_prompt(tok, x['context']) for x in batch], 1)
        append_jsonl(out_path, [{'id': x['id'], 'cands': t, 'stopped': s, 'sft': SFT_VER} for x, (t, s) in zip(batch, outs)])

run_cands(dpo_prompts, CANDS)     # DPO candidates: 4 each (counting reused old ones)
run_eval(eval_prompts, EVAL)      # eval: 1 each, all newly generated (that's the measurement)

if STATS['n']:
    rate = STATS['stopped'] / STATS['n']
    print(f'\nOf the {STATS["n"]} newly generated this time, {rate:.0%} stopped on their own')
    if rate < 0.7:
        print('⚠️ Most of them don’t stop: go back to train_colab.ipynb and check step 6.1. Scoring now isn’t worth it')
print('Stage A done. Example:', read_jsonl(CANDS)[0])
""")

md(r"""
---
# 阶段 A2（可选）：多轮——用你和模型的聊天记录（L4 / A100）

单句的排序只教模型“这一句像不像TA”，教不了“聊着聊着别复读、别一直推回去”。这一步用你和模型真实聊过的记录（Drive 的 `Chatbot/chat_log.jsonl`，`train_colab.ipynb` 第 7 步自动存的）：

- 在你们聊天的每个位置，用**当时的上下文**再生成 `CHAT_NEW` 个候选；加上模型当时真说的那句、防复读扔掉的那几句，一起交给评委排序（阶段 B 一起做）
- 每 `CHAT_EVAL_EVERY` 句留 1 句不训练，阶段 C 之后用新模型在这些位置重新回复，和当时的回复二选一比较（阶段 D 一起做）
- `CHAT_FROM`：用哪个模型生成候选，要和你聊天时用的一样（默认 DPO 版）
- 聊天记录越多越好，建议至少攒 200 句TA的回复再跑。之后再聊、再跑这一格，只会补新的
""")
code(r"""
CHAT_NEW = 3          # @param {type:"slider", min:2, max:6, step:1}
CHAT_EVAL_EVERY = 7   # @param {type:"integer"}
CHAT_FROM = 'dpo'     # @param ['dpo', 'sft']

import torch, hashlib, gc
from tqdm.auto import tqdm
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

# ---- 把聊天记录拆成“上下文 → TA的回复” ----
chat = read_jsonl(f'{BASE}/chat_log.jsonl')
chat_items, ctx = [], []
for r in chat:
    if r['role'] == 'event':          # reset：上下文从这里断开
        ctx = []
        continue
    if r['role'] == 'assistant' and ctx and ctx[-1]['role'] == 'user':
        key = json.dumps([r['session'], r['time'], ctx[-1]['content'], r['content']], ensure_ascii=False)
        cid = 'chat-' + hashlib.md5(key.encode()).hexdigest()[:10]          # 按内容编号：删掉记录里几行也不会错位
        chat_items.append({'id': cid, 'date': r['time'][:10], 'context': ctx[-12:], 'real': '',
                           'orig': r['content'], 'rejected': r.get('rejected', []),
                           'split': 'eval' if int(cid[5:], 16) % CHAT_EVAL_EVERY == 0 else 'train'})
    ctx.append({'role': r['role'], 'content': r['content']})
with open(f'{WORK}/prompts_chat.jsonl', 'w', encoding='utf-8') as f:     # 每次都按最新的聊天记录重写
    for x in chat_items:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')
train_items = [x for x in chat_items if x['split'] == 'train']
print(f'聊天记录 {len(chat)} 行 → TA的回复 {len(chat_items)} 句（训练 {len(train_items)}，留作评测 {len(chat_items) - len(train_items)}）；'
      f'防复读扔掉的回复 {sum(len(x["rejected"]) for x in chat_items)} 个')
if len(chat_items) < 200:
    print('⚠️ 还比较少，多聊几次再跑效果更好（现在跑也可以，之后再跑只补新的）')

# ---- 用聊天时的模型，在每个位置再生成几个候选 ----
SRC_DIR = find_adapter(POLICY, 'dpo-lora') if CHAT_FROM == 'dpo' else find_adapter(POLICY)
if 'model' in globals():
    del model
    gc.collect()
    torch.cuda.empty_cache()
print('加载', SRC_DIR)
model, tok = FastLanguageModel.from_pretrained(SRC_DIR, max_seq_length=4096, load_in_4bit=True)
tok = get_chat_template(tok, chat_template='qwen-2.5')
fp = f'{SRC_DIR}/fixed_tokens.pt'
if os.path.exists(fp):
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    with torch.no_grad():
        for i, (e, h) in torch.load(fp).items():
            emb[i] = e.to(emb.device, emb.dtype)
            head[i] = h.to(head.device, head.dtype)
FastLanguageModel.for_inference(model)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = '<|endoftext|>'
STOP = [i for i in tok.convert_tokens_to_ids(['<|im_end|>', '<|endoftext|>']) if isinstance(i, int)]
STOP_RE = re.compile(r'<\|[^|>]+\|>')

CHAT_CANDS = f'{WORK}/cands_chat-{POLICY}.jsonl'
done = done_ids(CHAT_CANDS)
todo = [x for x in train_items if x['id'] not in done]
print('要生成候选的位置：', len(todo), '（已经做过的', len(done), '）')
bs = 8
for b in tqdm(range(0, len(todo), bs)):
    batch = todo[b:b + bs]
    prompts = [tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}] + x['context'], tokenize=False, add_generation_prompt=True) for x in batch]
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=96, do_sample=True, temperature=0.9, top_p=0.9, top_k=50,
                             num_return_sequences=CHAT_NEW, eos_token_id=STOP, pad_token_id=tok.pad_token_id)
    L = enc.input_ids.shape[1]
    texts = [cut_reply(STOP_RE.split(tok.decode(o[L:], skip_special_tokens=False))[0]) for o in out]
    rows = []
    for k, x in enumerate(batch):
        old = [x['orig']] + x['rejected']                       # 当时真说的 + 防复读扔掉的
        rows.append({'id': x['id'], 'cands': old + texts[k * CHAT_NEW:(k + 1) * CHAT_NEW], 'n_old': len(old)})
    append_jsonl(CHAT_CANDS, rows)
print('完成：', CHAT_CANDS, '。和阶段 A 的结果一起下载到电脑排序（阶段 B）')
""")

md(r"""
---
# 阶段 B / D：在你电脑上让 Claude 打分（不用 GPU、不用 API）

1. 在 Google Drive 网页里右键 `Chatbot/judge` 文件夹 → 下载，解压后放到电脑的 `Downloads/Chatbot/judge/`（覆盖旧的）
2. 在 Claude Code 里打开 `Chatbot` 文件夹，跟 Claude 说：**“judge 文件夹下好了，帮我打分”**。它会：
   - 运行 `python3 scripts/judge_prep.py`，把待评的条目拆成每批 50 条（`judge/tasks/`），评分标准在 `judge/RUBRIC.md`
   - 按标准逐批排序/打分，答案写到 `judge/answers/`
   - 运行 `python3 scripts/judge_collect.py` 检查格式并汇总成 `judge/ranked_*.jsonl`、`judge/score_*.jsonl`
3. 把这几个 `ranked_*.jsonl`、`score_*.jsonl`（做过多轮评测的还有 `h2hres_*.jsonl`）上传回 Drive 的 `Chatbot/judge/`（覆盖同名文件）

做过阶段 A2 的话，阶段 B 会多一批多轮排序（`rank_chat-*`）；做过 A2 再跑阶段 C 的话，阶段 D 会多一批二选一（`pair_mix_*`：新模型 vs 你聊天时的回复），
`judge_collect.py` 最后会打印新模型赢了几次、差别显不显著。

阶段 B 之后去阶段 C；阶段 D 之后去最后的“对比”。

评一遍的量：阶段 B 约 1200 条排序 + 250 条打分（模型 200 + TA的真实回复 50 条当锚点；第一次评的时候是真实回复全部 200 条），阶段 D 约 250 条打分。打分是盲评：所有回复混在一起、打乱、换成编号，评委不知道哪条是模型、哪条是TA本人。会占用你订阅的用量，想省一点可以把第 0 步的 `N_DPO` 调小（比如 600）。
""")

md(r"""
---
# 阶段 C：DPO 训练（L4 / A100）

重启后运行第 0 步的两格，然后直接运行下面这格（它会自己加载 SFT 模型和排序结果）。

- 每段对话做成一对：评委排第一的候选 = 好，排最后的 = 差
- `USE_REAL`：再加一对“TA的真实回复 = 好，最差候选 = 差”，让模型一直往真人方向拉
- 参考模型就是 SFT 模型本身（同一个 LoRA 加载两份，一份训练、一份冻结当参考），所以 DPO 只会在 SFT 的基础上微调，不会跑太远
- `BETA` 越大越保守（离 SFT 越近）；`LR` 太大容易把模型训坏
- `LEN_RATIO`：“差”的回复最多比“好”的长几倍。不限长度的话，差回复往往又长又乱，DPO 会学成“越短越好”；
  设成 2 后好/差两边长度基本持平，模型只能学“像不像TA”。设 0 = 不限
- 重跑这一格会把上一版 DPO 自动备份成 `-v1`（LoRA、`eval_dpo-*`、`score_dpo-*` 一起改名），新旧版本都会出现在最后的对比表里
- `USE_MISMATCH`：加“错配对”，专治鸡同鸭讲：好 = 这段对话里该说的话，差 = 从别的对话里拿来的话（都是TA的语气，唯一的错是接不上），不用评委、自动生成。
  一半用TA的真实回复，一半用评委排第一的模型回复。看训练日志开头的 `rewards/accuracies`：如果一开始就接近 1，说明模型已经会区分了，这部分帮助就小
- `USE_CHAT`：做过阶段 A2、聊天记录也排过序的话，再加上多轮的偏好对（教它聊着聊着别复读、别推回去）。聊天的对数比单句少很多，`CHAT_REPEAT` 把它们重复几遍，免得被淹没
""")
code(r"""
BETA = 0.2       # @param {type:"number"}
LEN_RATIO = 2.0  # @param {type:"number"}
LR = 5e-6        # @param {type:"number"}
DPO_EPOCHS = 1   # @param {type:"slider", min:1, max:3, step:1}
USE_REAL = True  # @param {type:"boolean"}
USE_CHAT = True  # @param {type:"boolean"}
CHAT_REPEAT = 3  # @param {type:"slider", min:1, max:5, step:1}
USE_MISMATCH = True  # @param {type:"boolean"}
MISMATCH_N = 1000    # @param {type:"integer"}

import torch
from unsloth import FastLanguageModel, PatchDPOTrainer
PatchDPOTrainer()
from unsloth.chat_templates import get_chat_template
from trl import DPOTrainer, DPOConfig
from datasets import Dataset

SFT_DIR = find_adapter(POLICY)
model, tok = FastLanguageModel.from_pretrained(SFT_DIR, max_seq_length=4096, load_in_4bit=True)
tok = get_chat_template(tok, chat_template='qwen-2.5')
fp = f'{SFT_DIR}/fixed_tokens.pt'
if os.path.exists(fp):
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    with torch.no_grad():
        for i, (e, h) in torch.load(fp).items():
            emb[i] = e.to(emb.device, emb.dtype)
            head[i] = h.to(head.device, head.dtype)

# 同一个 SFT LoRA 再加载一份，冻结，当 DPO 的参考模型
model.load_adapter(SFT_DIR, adapter_name='reference')
model.set_adapter('default')
for n, p in model.named_parameters():
    if 'lora_' in n:
        p.requires_grad_('.default.' in n)
print('可训练参数：', sum(p.numel() for p in model.parameters() if p.requires_grad))

render = lambda ctx: tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}] + ctx, tokenize=False, add_generation_prompt=True)
pairs = build_pairs(read_jsonl(f'{WORK}/ranked_{POLICY}.jsonl'), {x['id']: x for x in dpo_prompts}, render, use_real=USE_REAL, len_ratio=LEN_RATIO)
chat_ranked = read_jsonl(f'{WORK}/ranked_chat-{POLICY}.jsonl')
if USE_CHAT and chat_ranked:
    chat_train = {x['id']: x for x in read_jsonl(f'{WORK}/prompts_chat.jsonl') if x.get('split') == 'train'}
    chat_pairs = build_pairs(chat_ranked, chat_train, render, use_real=False, len_ratio=LEN_RATIO)
    print(f'多轮（聊天记录）偏好对：{len(chat_pairs)} 对 × {CHAT_REPEAT} 遍；单句的：{len(pairs)} 对')
    pairs += chat_pairs * CHAT_REPEAT
    random.Random(0).shuffle(pairs)
elif USE_CHAT:
    print('没有 ranked_chat-*.jsonl：这次只用单句的偏好对（想加多轮的，先跑阶段 A2 再让 Claude 排序）')
if USE_MISMATCH:
    _by = {x['id']: x for x in dpo_prompts}
    _real = [(x['id'], x['context'], x['real']) for x in dpo_prompts if x['real'].strip()]
    _best = [(r['id'], _by[r['id']]['context'], r['ranking'][0]) for r in read_jsonl(f'{WORK}/ranked_{POLICY}.jsonl') if r['id'] in _by]
    _mm = mismatch_pairs(_real, render, MISMATCH_N // 2, seed=1) + mismatch_pairs(_best, render, MISMATCH_N // 2, seed=2)
    print(f'错配对（接得上 vs 接不上）：{len(_mm)} 对')
    pairs += _mm
    random.Random(0).shuffle(pairs)
import statistics as _st
_c, _r = [len(x['chosen']) for x in pairs], [len(x['rejected']) for x in pairs]
print('DPO 样本对：', len(pairs), f'｜好回复中位 {_st.median(_c):.0f} 字，差回复中位 {_st.median(_r):.0f} 字',
      f'｜好的比差的短：{100 * sum(a < b for a, b in zip(_c, _r)) / len(pairs):.0f}%（50% 左右 = 长度没有偏向）')

# 上一版 DPO 的结果改名 -vN 留着对比，新版从 SFT 重新训
DPO_DIR = f'{OUT}/@@SLUG@@-{POLICY}-dpo-lora'
_old = [x for x in (DPO_DIR, f'{WORK}/eval_dpo-{POLICY}.jsonl', f'{WORK}/score_dpo-{POLICY}.jsonl',
                    f'{WORK}/h2h_chat-dpo-{POLICY}.jsonl', f'{WORK}/h2hres_chat-dpo-{POLICY}.jsonl') if os.path.exists(x)]
if _old:
    import shutil
    k = 1
    while os.path.exists(f'{DPO_DIR}-v{k}') or os.path.exists(f'{WORK}/eval_dpo-{POLICY}-v{k}.jsonl'):   # score_dpo-vN may already have been renamed locally and uploaded
        k += 1
    for x in _old:
        y = f'{x}-v{k}' if x == DPO_DIR else x.replace('.jsonl', f'-v{k}.jsonl')
        shutil.move(x, y)
        print('上一版备份：', os.path.basename(x), '→', os.path.basename(y))
print('示例：', {k: v[-80:] if k == 'prompt' else v for k, v in pairs[0].items()})

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    tokenizer=tok,
    train_dataset=Dataset.from_list(pairs),
    args=DPOConfig(
        model_adapter_name='default',
        ref_adapter_name='reference',
        beta=BETA,
        learning_rate=LR,
        num_train_epochs=DPO_EPOCHS,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_ratio=0.1,
        lr_scheduler_type='linear',
        optim='adamw_8bit',
        max_length=1536,
        max_prompt_length=1280,
        logging_steps=10,
        save_strategy='no',
        output_dir='/content/dpo_outputs',
        report_to='none',
        seed=3407,
    ),
)
trainer.train()
# 看 rewards/accuracies：好回复得分高于差回复的比例，应该从 ~0.5 慢慢往上走

model.save_pretrained(DPO_DIR, selected_adapters=['default'])
tok.save_pretrained(DPO_DIR)
if os.path.exists(fp):
    import shutil
    shutil.copy(fp, f'{DPO_DIR}/fixed_tokens.pt')
print('DPO LoRA 已保存到', DPO_DIR)
""")
code(r"""
# DPO 模型对验证集生成回复（接着上一格运行，不用重启）
import torch
from unsloth import FastLanguageModel
STOP_RE = re.compile(r'<\|[^|>]+\|>')

@torch.no_grad()
def gen_eval(model, tok, items, out_path, bs=16, temperature=0.9, max_new_tokens=96):
    from tqdm.auto import tqdm
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = '<|endoftext|>'
    stop = [i for i in tok.convert_tokens_to_ids(['<|im_end|>', '<|endoftext|>']) if isinstance(i, int)]
    done = done_ids(out_path)
    todo = [x for x in items if x['id'] not in done]
    for b in tqdm(range(0, len(todo), bs)):
        batch = todo[b:b + bs]
        prompts = [tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}] + x['context'], tokenize=False, add_generation_prompt=True) for x in batch]
        enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                             top_p=0.9, top_k=50, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        L = enc.input_ids.shape[1]
        append_jsonl(out_path, [{'id': x['id'], 'cands': [cut_reply(STOP_RE.split(tok.decode(o[L:], skip_special_tokens=False))[0])]}
                                for x, o in zip(batch, out)])

FastLanguageModel.for_inference(model)
gen_eval(model, tok, eval_prompts, f'{WORK}/eval_dpo-{POLICY}.jsonl')
# 多轮评测：聊天记录里留出来的那些位置，用新模型重新回复，阶段 D 和当时的回复二选一
chat_eval = [x for x in read_jsonl(f'{WORK}/prompts_chat.jsonl') if x.get('split') == 'eval']
if chat_eval:
    gen_eval(model, tok, chat_eval, f'{WORK}/h2h_chat-dpo-{POLICY}.jsonl')
    print('多轮评测：', len(chat_eval), '个位置已重新回复')
print('完成。下一步：阶段 D —— 下载 judge/ 到电脑，让 Claude 打分，再上传回来，然后运行最后的“对比”')
""")

md(r"""
---
# 对比（不需要 GPU）

把评委分数和说话风格统计放在一起比较。`real` 是TA的真实回复，用来当参照：模型的数字越接近 `real` 越好；评委给 `real` 的分数就是“满分大概长什么样”。

不同轮打分的评委松紧会有差别。所以之后每轮都混进 50 条TA的真实回复当**锚点**：看它们这轮的分和第一轮差多少，就知道这轮评委偏松还是偏严。`校准后` 这一列就是减掉这个偏差、换算到第一轮尺度的分数，**拿它和 `real` 比**。
""")
code(r"""
import statistics as st

RE_EMO = re.compile(r'\[[^\[\]]{1,12}\]|[\U0001F300-\U0001FAFF☀-➿]')
AI_WORDS = ['当然', '希望', '建议', '可以试试', '加油哦', '！', '呢~', '~', '首先', '其次', '总之', '理解你']

def style(texts):
    lines = [l for t in texts for l in t.split('\n') if l.strip()]
    L = [len(l) for l in lines]
    n = len(texts)
    single = sum(1 for t in texts if '\n' not in t)
    return {
        '每条字数中位': st.median(L) if L else 0,
        '≤5字': f"{100 * sum(x <= 5 for x in L) / max(len(L), 1):.0f}%",
        '一轮只发1条': f"{100 * single / n:.0f}%",
        '带表情': f"{100 * sum(bool(RE_EMO.search(t)) for t in texts) / n:.0f}%",
        '带逗号': f"{100 * sum(bool(re.search('[，,]', t)) for t in texts) / n:.0f}%",
        'AI 腔词': f"{100 * sum(any(w in t for w in AI_WORDS) for t in texts) / n:.0f}%",
    }

# Anchors: every later scoring round re-scores 50 of their real replies, blind and mixed in.
# Their score in that round minus their first-round score = how much stricter (negative) or looser (positive) that round's judge is
real_first = {r['id']: r['score'] for r in read_jsonl(f'{WORK}/score_real.jsonl') if r.get('round', 'real') == 'real'}
anchor = read_jsonl(f'{WORK}/score_anchor.jsonl')
offset = {}
for rnd in sorted({a['round'] for a in anchor}):
    diffs = [a['score'] - real_first[a['id']] for a in anchor if a['round'] == rnd and a['id'] in real_first]
    if diffs:
        offset[rnd] = st.mean(diffs)
        print(f'Round「{rnd}」: anchors {len(diffs)}, this round’s judge was {"looser" if offset[rnd] > 0 else "stricter"} than round 1 by {abs(offset[rnd]):.2f} points')

rows = []
for path in sorted(p for p in os.listdir(WORK) if p.startswith('eval_') and p.endswith('.jsonl')):
    tag = path[len('eval_'):-len('.jsonl')]
    texts = [r['cands'][0] for r in read_jsonl(f'{WORK}/{path}')]
    sc = read_jsonl(f'{WORK}/score_{tag}.jsonl')
    raw = [r['score'] for r in sc]
    cal = [r['score'] - offset.get(r.get('round'), 0) for r in sc]   # converted to round 1's scale, so it compares directly with real
    row = {'模型': tag,
           '评委平均分': f'{st.mean(raw):.2f}' if raw else '（未打分）',
           '校准后': f'{st.mean(cal):.2f}' if cal else '',
           '已打分': len(raw)}
    row.update(style(texts))
    rows.append(row)
rows.sort(key=lambda r: r['模型'] != 'real')

import pandas as pd
display(pd.DataFrame(rows).set_index('模型'))

# 同一段对话，各模型的回复并排看几条
tags = [r['模型'] for r in rows]
data = {t: {r['id']: r['cands'][0] for r in read_jsonl(f'{WORK}/eval_{t}.jsonl')} for t in tags}
for x in eval_prompts[:5]:
    print('—' * 40)
    print(fmt_context(x['context'], last=4))
    for t in tags:
        print(f'  [{t}] {fmt_reply(data[t].get(x["id"], "（无）"))}')
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
dump_nb(nb, sys.argv[1])

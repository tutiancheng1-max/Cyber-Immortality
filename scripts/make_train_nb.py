import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import dump_nb
import json, os, sys

cells = []
import re as _re
CLEAN_SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reply_clean.py'), encoding='utf-8').read()
CLEAN_SRC = _re.sub(r'^\"\"\"[\s\S]*?\"\"\"\n', '', CLEAN_SRC).strip()   # strip the docstring
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# @@PERSON@@ 聊天模型 · Colab LoRA 微调

**使用前：**
1. 把本地 `Chatbot/data/` 文件夹上传到 Google Drive 的 `我的云端硬盘/Chatbot/data/`（里面有 `train.jsonl`、`val.jsonl`）
2. 菜单 **代码执行程序 → 更改运行时类型**，按第 3 步表格选 GPU
3. 从上到下依次运行

4-bit QLoRA（Unsloth）。数据是隐私，训练完的模型只存在你自己的 Drive 里。
""")

md("""
## 1. 选模型 + 安装依赖（约 2–3 分钟）

| 选项 | 训练 GPU | 之后聊天 GPU | 说明 |
|---|---|---|---|
| **Qwen2.5-14B**（稳妥） | L4 / A100 | T4 就行 | 配置确定能跑，先训这个当基准 |
| **Qwen3.8-27B**（最新） | A100（建议 80GB） | A100 | 2026-08 发布，更聪明；带视觉模块和思考模式，对话模板已验证，加载和显存部分第一次跑可能要调 |
| **Qwen3.5-9B**（新又省） | L4 | T4 就行 | 比 Qwen2.5-7B 新；带视觉模块和思考模式，对话模板已验证，加载部分第一次跑可能要调 |
| Qwen2.5-32B | A100 | A100 | |
| **Qwen3-14B-Base**（无助手腔） | L4 / A100 | T4 就行 | 没经过对话调教，没有“AI 味”，学语气更自然；偶尔不太听话 |
| Qwen2.5-7B | T4 | T4 | 最省 |
| Qwen2.5-3B | T4 | 8GB Mac 本地 | 想导出到 Mac 跑选这个 |
""")
code("""
MODEL = 'Qwen2.5-14B'  # @param ['Qwen2.5-3B', 'Qwen2.5-7B', 'Qwen2.5-14B', 'Qwen2.5-32B', 'Qwen3-14B-Base', 'Qwen3.5-9B', 'Qwen3.8-27B']
IS_Q38 = MODEL.startswith('Qwen3.8')
IS_NEW = MODEL.startswith(('Qwen3.8', 'Qwen3.5'))   # 新架构：多模态 + 思考模式 + 线性注意力
IS_BASE = MODEL.endswith('-Base')                    # 没经过对话调教的 Base 模型
NEW_REPO = {'Qwen3.5-9B': 'unsloth/Qwen3.5-9B', 'Qwen3.8-27B': 'unsloth/Qwen3.8-27B'}
CONTINUE = True  # @param {type:"boolean"}
# CONTINUE: if Drive already has a LoRA for this model, keep training from it instead of starting over (useful for repairing a Base model that won't stop; 1 round of EPOCHS is enough)

!pip install -q --upgrade unsloth unsloth_zoo
!pip install -q sentence-transformers   # 记忆检索用
if IS_NEW:
    !pip install -q flash-linear-attention   # 线性注意力加速内核，没有也能跑但会慢
""")

md("## 2. 挂载 Google Drive 并检查数据")
code("""
from google.colab import drive
drive.mount('/content/drive')

import os, json, torch
BASE = '/content/drive/MyDrive/Chatbot'
DATA = f'{BASE}/data'
OUT  = f'{BASE}/models'
os.makedirs(OUT, exist_ok=True)

for f in ('train.jsonl', 'val.jsonl'):
    p = f'{DATA}/{f}'
    assert os.path.exists(p), f'找不到 {p}，请先把 data/ 上传到 Drive 的 Chatbot/data/'
    print(f, sum(1 for _ in open(p, encoding='utf-8')), '条')

gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
need = {'Qwen2.5-3B': 8, 'Qwen2.5-7B': 14, 'Qwen2.5-14B': 20, 'Qwen2.5-32B': 38, 'Qwen3-14B-Base': 20, 'Qwen3.5-9B': 15, 'Qwen3.8-27B': 39}[MODEL]
print(f'GPU {torch.cuda.get_device_name(0)} {gpu_gb:.0f}GB，{MODEL} 训练约需 {need}GB 以上')
assert gpu_gb >= need, '显存不够：运行时类型里换 L4 / A100，或者选小一点的模型'
""")

md("""
## 3. 加载模型

Qwen3.5 / Qwen3.8 第一次会下载原始权重（9B 约 19GB，27B 约 56GB）再现场压成 4-bit，需要 5–20 分钟。
""")
code("""
FIXED_ROWS = {}      # Base 模型补过的对话标记向量（见下）
MAX_SEQ_LEN = 4096   # 训练样本最长约 1000 字；聊天时还要放检索到的回忆，所以留宽一点

if IS_NEW:
    from unsloth import FastModel as Loader
    model, processor = Loader.from_pretrained(
        model_name=NEW_REPO[MODEL],
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
    )
    # 多模态模型返回的是 processor，纯文本训练只用里面的 tokenizer
    tokenizer = getattr(processor, 'tokenizer', processor)
    model = Loader.get_peft_model(
        model,
        finetune_vision_layers=False,   # 只训语言部分
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16, lora_alpha=16, lora_dropout=0, bias='none',
        random_state=3407,
    )
    # 关闭思考模式：生成时模板会放一个空的 <think></think>（已在官方模板上验证）
    TEMPLATE_KW = {'enable_thinking': False}
    CONTINUING = False   # continuing training isn't supported for the new architectures yet
else:
    from unsloth import FastLanguageModel as Loader
    from unsloth.chat_templates import get_chat_template
    size = MODEL.split('-')[1]
    model, tokenizer = Loader.from_pretrained(
        model_name='unsloth/Qwen3-14B-Base-unsloth-bnb-4bit' if IS_BASE else f'unsloth/Qwen2.5-{size}-Instruct-bnb-4bit',
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
    )
    # Qwen3 Base 和 Qwen2.5 用同一套对话标记（<|im_start|>=151644, <|im_end|>=151645），直接用 Qwen2.5 的模板
    tokenizer = get_chat_template(tokenizer, chat_template='qwen-2.5')
    PREV_DIR = f'{OUT}/@@SLUG@@-{MODEL}-lora'
    CONTINUING = CONTINUE and os.path.exists(f'{PREV_DIR}/adapter_model.safetensors')
    if IS_BASE:
        # The Base model barely learned the chat markers. LoRA doesn't train the embedding or output layers, so we fix the vectors by hand,
        # record them, and save them with the LoRA.
        emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        START = tokenizer.convert_tokens_to_ids('<|im_start|>')
        END = tokenizer.convert_tokens_to_ids('<|im_end|>')
        EOT = tokenizer.convert_tokens_to_ids('<|endoftext|>')
        old_fp = f'{PREV_DIR}/fixed_tokens.pt'
        with torch.no_grad():
            if CONTINUING and os.path.exists(old_fp):
                # Continuing: use exactly the same input-side vectors as last time
                for i, (e, h) in torch.load(old_fp).items():
                    emb[i] = e.to(emb.device, emb.dtype)
                print('Restored the last run’s chat-marker vectors')
            else:
                avg = emb[:150000].float().norm(dim=-1).mean()
                for i in (START, END):
                    n = emb[i].float().norm()
                    print(f'{tokenizer.convert_ids_to_tokens(i)} vector length {n:.3f} (average {avg:.3f})')
                    if n < 0.2 * avg:
                        emb[i] = emb[:150000].mean(0)
                        print('  → too weak, filled in with the average vector')
            # Output side: point "I'm done" (<|im_end|>) at <|endoftext|>, which the Base model learned well in pretraining.
            # The old version used the average vector here: the model never learned to stop, and spat out junk tokens
            # that also sit near the average (CppCodeGenWriteBarrier and so on) and then kept talking.
            head[END] = head[EOT]
        for i in (START, END):
            FIXED_ROWS[i] = (emb[i].detach().cpu().clone(), head[i].detach().cpu().clone())
    model = Loader.get_peft_model(
        model,
        r=16, lora_alpha=16, lora_dropout=0, bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        use_gradient_checkpointing='unsloth',
        random_state=3407,
    )
    TEMPLATE_KW = {}
    if CONTINUING:
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        res = set_peft_model_state_dict(model, load_file(f'{PREV_DIR}/adapter_model.safetensors'))
        bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys) if 'lora_' in k]
        assert not bad, f'The old LoRA doesn’t match the current settings ({len(bad)} mismatched, e.g. {bad[:2]}): set CONTINUE to False and train from scratch'
        print('Continuing from the last LoRA:', PREV_DIR)
    elif CONTINUE:
        print('No previous LoRA found, training from scratch')

THINK = '<think>\\n\\n</think>\\n\\n'
A_TAG = '<|im_start|>assistant\\n'

def render(messages, add_generation_prompt=False):
    s = tokenizer.apply_chat_template(messages, tokenize=False,
                                      add_generation_prompt=add_generation_prompt, **TEMPLATE_KW)
    if IS_NEW:
        # Qwen3.5 只在最后一条回复前放空思考块，Qwen3.8 每条都放：统一成每条都有，训练和聊天格式一致
        s = s.replace(A_TAG + THINK, A_TAG).replace(A_TAG, A_TAG + THINK)
    return s

# 检查对话模板：确认 user/assistant 的分隔标记，并看看有没有残留的思考块
demo = render([{'role': 'system', 'content': 'SYS'},
               {'role': 'user', 'content': 'U1'}, {'role': 'assistant', 'content': 'A1'},
               {'role': 'user', 'content': 'U2'}, {'role': 'assistant', 'content': 'A2'}])
print(demo)
USER_TAG = '<|im_start|>user\\n'
# 新模型每条回复前都有空思考块：把它算进“提示”部分，模型只学回复正文
ASSIST_TAG = A_TAG + THINK if IS_NEW else A_TAG
assert demo.count(USER_TAG) == 2 and demo.count(ASSIST_TAG) == 2, '对话模板和预期不同，把上面打印的内容发给 Claude'
print('✅ 对话模板检查通过')
""")

md("## 4. 准备数据集")
code("""
from datasets import load_dataset

ds = load_dataset('json', data_files={'train': f'{DATA}/train.jsonl', 'val': f'{DATA}/val.jsonl'})
ds = ds.map(lambda b: {'text': [render(m) for m in b['messages']]},
            batched=True, remove_columns=ds['train'].column_names)
print(ds)
print(ds['train'][0]['text'][:500])
""")

md("""
## 5. 训练

只在 **TA的回复** 上计算 loss（你说的话只作为上下文）。粗略耗时（2 轮）：7B@T4 约 30–60 分钟，14B@L4 / A100 约 30–60 分钟，27B / 32B@A100 约 1–2 小时。

**训练轮数 `EPOCHS`**（右边的滑块）：整份数据从头到尾学一遍算一轮。
- 轮数太少：语气学不像，还带着原模型的“AI 味”
- 轮数太多：开始背台词、原样复读聊天记录，回复变死板
- 一般 2–3 轮；Base 模型通常要比 Instruct 多一轮
- 接着旧 LoRA 继续训练（第 1 步 `CONTINUE`）：1 轮就够，学习率自动减半

勾上 `KEEP_BEST` 后，每轮结束都会用验证集算一次 `eval_loss`（越低说明越接近TA真实的回复），训练结束自动换回最好的那一轮。所以可以放心设大一点（比如 4），多出来的轮数如果变差了会被丢掉，代价只是多花时间。

Qwen3.8 如果报显存不够（OOM）：换 A100 80GB，或把 `per_device_train_batch_size` 改成 1、`gradient_accumulation_steps` 改成 8。
""")
code("""
EPOCHS = 2        # @param {type:"slider", min:1, max:5, step:1}
KEEP_BEST = True  # @param {type:"boolean"}

from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

big_gpu = gpu_gb >= 70 or (gpu_gb >= 38 and not IS_Q38)
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds['train'],
    eval_dataset=ds['val'],
    args=SFTConfig(
        dataset_text_field='text',
        max_seq_length=MAX_SEQ_LEN,
        per_device_train_batch_size=4 if big_gpu else 2,
        gradient_accumulation_steps=2 if big_gpu else 4,
        num_train_epochs=EPOCHS,
        learning_rate=1e-4 if (IS_Q38 or CONTINUING) else 2e-4,   # continuing training uses a smaller learning rate
        warmup_steps=10,
        lr_scheduler_type='linear',
        optim='adamw_8bit',
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy='epoch',
        save_strategy='epoch' if KEEP_BEST else 'no',   # 每轮存一个检查点（在 Colab 本地，不占 Drive）
        save_total_limit=2 if KEEP_BEST else None,
        load_best_model_at_end=KEEP_BEST,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        seed=3407,
        output_dir='/content/outputs',
        report_to='none',
    ),
)
trainer = train_on_responses_only(trainer, instruction_part=USER_TAG, response_part=ASSIST_TAG)
stats = trainer.train()

evals = [(round(h['epoch']), h['eval_loss']) for h in trainer.state.log_history if 'eval_loss' in h]
for e, l in evals:
    print(f'第 {e} 轮  eval_loss = {l:.4f}')
if evals:
    best = min(evals, key=lambda x: x[1])
    print('最好的是第', best[0], '轮', '（已自动换回这一轮）' if KEEP_BEST else '（KEEP_BEST 没开，用的是最后一轮）')
    if best[0] == evals[-1][0] and len(evals) > 1:
        print('最后一轮还在变好：下次可以多训一轮试试')
""")

md("## 6. 保存 LoRA 到 Drive（防止断线丢失）")
code("""
ADAPTER_DIR = f'{OUT}/@@SLUG@@-{MODEL}-lora'
if CONTINUING and not os.path.exists(ADAPTER_DIR + '-v1'):
    import shutil
    shutil.copytree(ADAPTER_DIR, ADAPTER_DIR + '-v1')     # keep the old version before overwriting (for comparison)
    print('Backed up the old version to', ADAPTER_DIR + '-v1')
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
if FIXED_ROWS:
    torch.save(FIXED_ROWS, f'{ADAPTER_DIR}/fixed_tokens.pt')
print('已保存到', ADAPTER_DIR)
""")

md("""
## 6.1 检查：会不会自己停下来

Base 模型有时停不下来（在该停的地方吐乱码词、接着替你说话），所以训完检查一下。
从验证集随便挑 12 段对话让TA回，✅ = 自己停下来了而且没有乱码。
""")
code(r"""
import random
""" + CLEAN_SRC + r"""

Loader.for_inference(model)
STOP_IDS = [i for i in tokenizer.convert_tokens_to_ids(['<|im_end|>', '<|endoftext|>']) if isinstance(i, int)]
val = [json.loads(l) for l in open(f'{DATA}/val.jsonl', encoding='utf-8')]
rng = random.Random(0)
N, ok = 12, 0
for ex in rng.sample(val, N):
    msgs = ex['messages']
    k = rng.choice([k for k, m in enumerate(msgs) if m['role'] == 'assistant' and k > 1])
    ids = tokenizer(render(msgs[:k], add_generation_prompt=True), return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
    out = model.generate(input_ids=ids, max_new_tokens=96, do_sample=True, temperature=0.8, top_p=0.9,
                         eos_token_id=STOP_IDS, pad_token_id=STOP_IDS[0])
    gen = out[0][ids.shape[1]:].tolist()
    raw = tokenizer.decode(gen, skip_special_tokens=True)
    good = any(t in STOP_IDS for t in gen) and cut_reply(raw) == raw.strip() and not is_loop(raw)
    ok += good
    print('✅' if good else '❌', repr(raw[:90]))
print(f'\n{ok}/{N} 正常结束')
if ok >= 10:
    print('✅ 没问题，可以去 judge_dpo_colab.ipynb 跑阶段 A 了')
else:
    print('⚠️ 还是经常停不下来：把 EPOCHS 设 1、CONTINUE 保持勾选，再从第 3 步跑一遍（会接着这次的继续训）；还不行把输出发给 Claude')
""")

md("""
## 6.5 建立记忆库（让TA记得具体的事）

把 `data/memory_chunks.jsonl`（带日期的真实聊天片段）用 bge-m3 转成向量。第一次约 1–2 分钟，向量会存到 Drive，下次直接读取。

聊天时，每句话都会先从记忆库里找最相关的几段，放进提示词给TA参考。
""")
code("""
import numpy as np
from sentence_transformers import SentenceTransformer

MEM_PATH = f'{DATA}/memory_chunks.jsonl'
assert os.path.exists(MEM_PATH), f'找不到 {MEM_PATH}：在电脑上运行 python3 scripts/build_memory.py，再把 data/ 重新上传到 Drive'
memory = [json.loads(l) for l in open(MEM_PATH, encoding='utf-8')]

embedder = SentenceTransformer('BAAI/bge-m3', device='cuda')
embedder.half()

INDEX_PATH = f'{OUT}/memory_bge-m3.npy'
mem_emb = np.load(INDEX_PATH) if os.path.exists(INDEX_PATH) else None
if mem_emb is None or mem_emb.shape[0] != len(memory):    # 记忆库更新过就重新算
    mem_emb = embedder.encode([m['text'] for m in memory], batch_size=64,
                              normalize_embeddings=True, show_progress_bar=True)
    np.save(INDEX_PATH, mem_emb)
print('记忆库①（真实微信）：', len(memory), '段')

MEM_TOP_K = 3        # 每次最多取几段
MEM_MIN_SCORE = 0.5  # 相似度低于这个就不用（太低会塞进无关回忆，太高会什么都找不到）

def recall(query, k=MEM_TOP_K, min_score=MEM_MIN_SCORE):
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = mem_emb @ q
    top = np.argsort(-scores)[:k]
    hits = [(float(scores[i]), memory[i]) for i in top if scores[i] >= min_score]
    return sorted(hits, key=lambda h: (h[1]['date'], h[1]['start']))   # 按时间顺序排

def format_memory(hits):
    who = {'me': '朋友', 'them': '@@PERSON@@'}
    blocks = []
    for _, m in hits:
        lines = '\\n'.join(f"{who[x['who']]}: {x['text']}" for x in m['messages'])
        blocks.append(f"[{m['date']}]\\n{lines}")
    return '\\n\\n'.join(blocks)

# 试一下：看看能不能找到对的片段，顺便看相似度大概多少，用来调 MEM_MIN_SCORE
for q in ['最近在忙什么', '你还记得我们上次去哪玩吗', '考试考得怎么样']:
    print('==', q)
    for s, m in recall(q, min_score=0):
        print(f'  {s:.2f}  [{m["date"]}]', m['text'][:60].replace('\\n', ' / '))
""")

md("""
## 7. 和TA聊天

命令：`q` 退出，`reset` 清空上下文，`mem` 开/关显示每次检索到的回忆（也会显示防复读扔掉了几个回复）。

**防复读**（`NO_REPEAT`，默认开）：TA的回复如果和最近 6 轮里说过的话重复（3 个字以上的句子；“嗯”“😂”“？”这种短的不算）、整条和上一两条一样、复读刷屏或是空的，
就自动重新生成，最多再试 3 次，每次稍微随机一点。扔掉的回复会记在聊天记录里，之后做多轮 DPO 时直接当“差回复”用。`TEMPERATURE` 越低越稳、越少乱编，越高越随性。

**跨次记忆**：每句话都自动存到 Drive 的 `Chatbot/chat_log.jsonl`，断线也不丢。
- `RESUME`（默认关，免得把上次聊崩的接过来）：打开后先接上上次最后 `RESUME_TURNS` 句
- **两个记忆库，分开检索、分开放进提示词**：
  - ① 真实微信（`memory_chunks.jsonl`，第 6.5 步建的）：每次最多取 `MEM_TOP_K`=3 段
  - ② 和模型聊过的（`chat_log.jsonl` 切成 8 句一段）：每次最多取 `CHAT_TOP_K`=2 段，`CHAT_MEMORY` 关掉就不用
  - 提示词里会告诉TA ② 是“最近在这里聊的”，和 ① 对不上时以 ① 为准，所以模型编的事不会盖过真实的事
- 想让TA忘掉和模型聊过的：删掉 Drive 里的 `chat_log.jsonl`（只影响 ②，① 不变），或者删掉里面不对的几行

没运行第 6.5 步也能聊，只是没有记忆。第 7 步有两格，都要运行。
""")
code(r"""
# 回复整理：万一模型没停，在乱码词或“开始替对方说话”的地方截断
""" + CLEAN_SRC + r"""
""")
code(r"""
RESUME = False       # @param {type:"boolean"}
RESUME_TURNS = 12    # @param {type:"integer"}
RESUME_GAP_MIN = 60  # @param {type:"integer"}
CHAT_MEMORY = True   # @param {type:"boolean"}
CHAT_TOP_K = 2       # @param {type:"integer"}
CHAT_MIN_SCORE = 0.5 # @param {type:"number"}
NO_REPEAT = True     # @param {type:"boolean"}
TEMPERATURE = 0.65   # @param {type:"slider", min:0.3, max:1.0, step:0.05}
PICK = True          # @param {type:"boolean"}
PICK_N = 8           # @param {type:"slider", min:2, max:12, step:1}
PICK_TEMPERATURE = 0.9  # @param {type:"slider", min:0.5, max:1.0, step:0.05}
PICK_LONGER_HALF = True # @param {type:"boolean"}
# PICK: 每句先出 PICK_N 条，用打分器挑一条接得上的；打分器在 Drive 的 rerank/clf-lora。关掉就是原来的做法（只用 TEMPERATURE）
# PICK_LONGER_HALF: 只在较长的一半里挑，防止都挑成“嗯”“😂”
# TEMPERATURE: lower = steadier, less rambling or made-up; higher = more spontaneous
# NO_REPEAT: if the reply repeats what was said in the last few turns (or loops / comes out empty), regenerate it, up to 3 more tries
# RESUME (off by default, so a bad chat can't carry over): pick up from the last few lines of the previous chat, only if the last line is at most RESUME_GAP_MIN minutes old
# (training data starts a new conversation after 60 minutes, so older lines, including things it made up, are not carried over)
# CHAT_MEMORY: use memory library ② (past chats with the model); it's searched separately from ① (real WeChat)

import re, time
import numpy as np
Loader.for_inference(model)
# 不再每句都刷 “Both max_new_tokens and max_length seem to have been set” 的提示（无害，只是吵）
import warnings
from transformers.utils import logging as _hf_logging
_hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore', message='.*max_new_tokens.*max_length.*')
# 两个都当停止词：Instruct 模型用 <|im_end|>，Base 模型默认是 <|endoftext|>
STOP_IDS = [i for i in tokenizer.convert_tokens_to_ids(['<|im_end|>', '<|endoftext|>']) if isinstance(i, int)]

SYSTEM = '@@SYSTEM@@'
SENT = re.compile(r'(你|我)?(刚刚?|刚才|之前|昨天|上次)?(发|拍|录|转)(的|了|给|过)|快?(点)?(看|拉到)(一眼|看|最后|开头)|图片|视频|照片|朋友圈|pyq|截图|链接')
ASKS = re.compile(r'图|视频|照片|发|拍|录|pyq|朋友圈|截图|链接')
REAL_HEADER = ('\n\n下面是你们以前在微信上真实聊过的片段，括号里是日期。'
               '和现在的话题相关就自然地用上里面的事，不相关就忽略，不要照抄原话：\n\n')
CHAT_HEADER = ('\n\n下面是朋友最近在这里跟你说过的话，括号里是日期。相关就自然地提起，不相关就忽略；'
               '如果和上面微信里的真实聊天对不上，以真实聊天为准：\n\n')

# ---- 跨次记忆：每句话都存到 Drive，下次接着聊，旧聊天也能被“想起来” ----
CHAT_LOG = f'{BASE}/chat_log.jsonl'

def load_log():
    rows = []
    if os.path.exists(CHAT_LOG):
        for l in open(CHAT_LOG, encoding='utf-8'):
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass                      # 断线时写了一半的行
    return rows

def log_rows(rows):
    now = time.strftime('%Y-%m-%d %H:%M')
    with open(CHAT_LOG, 'a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({'session': SESSION, 'time': now, **r}, ensure_ascii=False) + '\n')

def log_turn(user_text, reply_text, rejected=(), scored=(), info=None):
    # rejected: the repeats that anti-repeat threw away. Kept for later multi-turn DPO (ready-made "bad replies")
    log_rows([{'role': 'user', 'content': user_text},
              {'role': 'assistant', 'content': reply_text, **({'rejected': list(rejected)} if rejected else {}),
               **({'cands': list(scored)} if scored else {}), **(info or {})}])

def chat_chunks(rows, size=8, step=6):
    # 以前的聊天按“每次打开”分开，再切成 8 句一段（重叠 2 句），格式和 memory_chunks.jsonl 一样
    sessions = {}
    for r in rows:
        if r['role'] == 'user':                        # only what you said: its lines may be made up
            sessions.setdefault(r['session'], []).append(r)
    out = []
    for msgs in sessions.values():
        for k in range(0, max(len(msgs) - size + step, 1), step):
            part = msgs[k:k + size]
            if len(part) < 2:
                continue
            out.append({'date': part[0]['time'][:10], 'start': part[0]['time'][11:], 'source': 'chat',
                        'messages': [{'who': 'me' if m['role'] == 'user' else 'them', 'text': m['content']} for m in part],
                        'text': '\n'.join(('我' if m['role'] == 'user' else '@@PERSON@@') + ': ' + m['content'] for m in part)})
    return out

past = load_log()
SESSION = time.strftime('%Y%m%d-%H%M%S')
history = [{'role': 'system', 'content': SYSTEM}]
_after_reset = past[max([k + 1 for k, r in enumerate(past) if r['role'] == 'event'] + [0]):]   # after the last reset
tail = [r for r in _after_reset if r['role'] in ('user', 'assistant')][-RESUME_TURNS:] if RESUME and RESUME_TURNS > 0 else []
def _gap_ok(t):
    try:
        return (time.time() - time.mktime(time.strptime(t, '%Y-%m-%d %H:%M'))) / 60 <= RESUME_GAP_MIN
    except ValueError:
        return False
if tail and not _gap_ok(tail[-1]['time']):
    print(f'（上次聊天是 {tail[-1]["time"]}，隔得久，这次从头聊，不接旧话）')
    tail = []
if tail:
    history += [{'role': r['role'], 'content': r['content']} for r in tail]
    print(f'（接着 {tail[-1]["time"]} 的聊天，上次最后几句：）')
    for r in tail[-4:]:
        print('   ', '我' if r['role'] == 'user' else '@@PERSON@@', ':', r['content'].replace('\n', ' / '))

# 记忆库②：以前和模型聊过的（接上的那几句已经在上下文里了，不重复放进来）
chat_memory, chat_emb = [], None
HAS_MEM = 'embedder' in globals() and 'memory' in globals()
if HAS_MEM and CHAT_MEMORY:
    _tail_ids = {id(r) for r in tail}
    chat_memory = chat_chunks([r for r in past if id(r) not in _tail_ids])
    if chat_memory:
        chat_emb = embedder.encode([m['text'] for m in chat_memory], batch_size=64, normalize_embeddings=True)
if HAS_MEM:
    print(f'记忆库①真实微信：{len(memory)} 段｜记忆库②和模型聊过的：{len(chat_memory)} 段' + ('' if CHAT_MEMORY else '（CHAT_MEMORY 关着，不用）'))
else:
    print('（没运行第 6.5 步：这次没有记忆库，只接上次的几句）')
print(f'聊天记录存在 Drive 的 Chatbot/chat_log.jsonl（已有 {len(past)} 句）')
SHOW_MEMORY = False

def search(qv, mem, emb, k, min_score):
    if emb is None or not mem:
        return []
    scores = emb @ qv
    top = np.argsort(-scores)[:k]
    hits = [(float(scores[i]), mem[i]) for i in top if scores[i] >= min_score]
    return sorted(hits, key=lambda h: (h[1]['date'], h[1]['start']))   # 按时间顺序排

def build_system(recent):
    if not HAS_MEM:
        return SYSTEM
    # 只用你说的话检索（TA的话可能是编的，会越找越偏）；太短（嘿、？）就不找
    query = '\n'.join(m['content'] for m in recent[-5:] if m['role'] == 'user')
    if len(_norm(query)) < 4:
        return SYSTEM
    qv = embedder.encode([query], normalize_embeddings=True)[0]
    real = search(qv, memory, mem_emb, MEM_TOP_K, MEM_MIN_SCORE)                                    # ① 真实微信
    chat = search(qv, chat_memory, chat_emb, CHAT_TOP_K, CHAT_MIN_SCORE) if CHAT_MEMORY else []     # ② 和模型聊过的
    if SHOW_MEMORY:
        for src, hits in (('①微信', real), ('②聊过', chat)):
            for s, m in hits:
                print(f'  （回忆{src} {s:.2f} [{m["date"]}] {m["text"][:50]}…）'.replace('\n', ' / '))
    out = SYSTEM
    if real:
        out += REAL_HEADER + format_memory(real)
    if chat:
        out += CHAT_HEADER + format_memory(chat)
    return out

def generate_once(ids, temperature):
    out = model.generate(input_ids=ids, max_new_tokens=200, temperature=temperature,
                         top_p=0.85, top_k=20, repetition_penalty=1.05, do_sample=True,
                         eos_token_id=STOP_IDS, pad_token_id=STOP_IDS[0])
    return _clean_out(tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=False))

def generate_many(ids, n, temperature):          # 和盲评时同样的采样设置
    out = model.generate(input_ids=ids, max_new_tokens=96, temperature=temperature,
                         top_p=0.9, top_k=50, do_sample=True, num_return_sequences=n,
                         eos_token_id=STOP_IDS, pad_token_id=tokenizer.convert_tokens_to_ids('<|endoftext|>'))
    return [_clean_out(tokenizer.decode(o[ids.shape[1]:], skip_special_tokens=False)) for o in out]

# ---- 打分器：同一个底模上的小 LoRA，给“接不接得上”打分 ----
CLF_DIR = f'{BASE}/rerank/clf-lora/clf'
PICK_OK = False

def clf_ids(recent, t):
    who = {'user': '朋友', 'assistant': 'TA'}
    s = '\n'.join(f"{who[m['role']]}：{m['content']}" for m in recent[-12:])
    return tokenizer(f"微信聊天：\n{s}\n\nTA的候选回复：{t}\n\n这条回复接得上朋友刚说的话吗（不编事、不自相矛盾、不答非所问）？答：",
                     add_special_tokens=False).input_ids[-1400:]

@torch.no_grad()
def clf_scores(recent, texts):
    ids = [clf_ids(recent, t) for t in texts]
    n = max(map(len, ids))
    x = torch.full((len(ids), n), tokenizer.convert_tokens_to_ids('<|endoftext|>'), dtype=torch.long, device='cuda')
    a = torch.zeros_like(x)
    for k, q in enumerate(ids):
        x[k, :len(q)] = torch.tensor(q); a[k, :len(q)] = 1
    base = model.get_base_model()
    model.set_adapter('clf')
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = base.model(input_ids=x, attention_mask=a, use_cache=False).last_hidden_state
        last = torch.stack([h[k, len(q) - 1] for k, q in enumerate(ids)]).float()
        yes, no = (tokenizer(w, add_special_tokens=False).input_ids[0] for w in ('是', '否'))
        o = last @ base.lm_head.weight[[yes, no]].float().T
        return (o[:, 0] - o[:, 1]).tolist()
    finally:
        model.set_adapter('default')

if PICK:
    try:
        assert MODEL == 'Qwen3-14B-Base' and os.path.exists(f'{CLF_DIR}/adapter_config.json'), '没找到打分器或模型不是 Qwen3-14B-Base'
        if 'clf' not in model.peft_config:
            model.load_adapter(CLF_DIR, adapter_name='clf')
        model.set_adapter('default')
        _t = [{'role': 'user', 'content': '今天考试考砸了'}]
        _s = clf_scores(_t, ['啊 怎么了', '我刚换了个新的台灯'])
        PICK_OK = _s[0] > _s[1]                  # 自检：接得上的要比不接的分高
        print('打分器自检', '通过' if PICK_OK else '没通过', [round(v, 2) for v in _s])
    except Exception as e:
        print('打分器没装上，用原来的做法：', repr(e)[:200])
        try: model.set_adapter('default')
        except Exception: pass

def _laughs(t):                                  # 通篇哈哈哈
    n = t.count('哈')
    return n >= 5 and n >= 0.5 * len(_norm(t))

def _size(t):                                    # 长度：一串哈只算 2 个字，免得“较长的一半”都是哈哈哈
    return len(re.sub('哈{3,}', '哈哈', t))

def bad_cand(t, recent, prev):
    # 编的“你刚发的/快看”；或者你没在笑，TA却刷哈哈哈（TA上一句已经在刷，或者你只说了一两个字）
    said = ' '.join(m['content'] for m in recent[-4:] if m['role'] == 'user')
    if not ASKS.search(said) and SENT.search(t):
        return True
    last = recent[-1]['content']
    if _laughs(t) and not re.search('哈|笑|😂|🤣', last):
        return bool(prev and _laughs(prev[-1])) or len(_norm(last)) <= 4
    return False

def pick_reply(cands, recent, prev):
    # 8 条里挑一条：去空、去刷屏/复读、去重、去 bad_cand，在较长的一半里取分最高的
    # 返回 (文本, 候选+分, 是不是好的太少)
    pool, seen = [], set()
    for t in cands:
        k = re.sub('哈{3,}', '哈哈哈', _norm(t))
        if not k or k in seen or (NO_REPEAT and repeats(t, prev)):
            continue
        seen.add(k); pool.append(t)
    if not pool:
        return None, [], True
    good = [t for t in pool if not bad_cand(t, recent, prev)]
    all_bad, pool = len(good) * 4 <= len(pool), good or pool   # 好的不到 1/4 就算带偏了
    sc = clf_scores(recent, pool)
    lens = [_size(t) for t in pool]
    med = float(np.median(lens))
    use = [k for k in range(len(pool)) if not PICK_LONGER_HALF or lens[k] >= med]
    best = max(use, key=lambda k: sc[k])
    return pool[best], [[t, round(v, 2)] for t, v in zip(pool, sc)], all_bad

def _clean_out(text):
    text = re.split(r'<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>', text)[0]   # Base 模型万一没停，在对话标记处截断
    if '</think>' in text:                       # 万一模型还是“想”了一段，去掉
        text = text.split('</think>')[-1]
    return cut_reply(text)

_PUNCT = re.compile(r'[\s，。,.!！?？~～…、]+')
def _norm(t):
    return _PUNCT.sub('', t)

def repeats(text, prev):
    # Does it count as a repeat: empty / looping / identical to one of the last 2 replies / has a line (3+ chars) said in the last 6 turns
    # Short lines like 嗯, 😂, ？ people repeat a lot, so those don't count
    if not _norm(text) or is_loop(text):
        return True
    if _norm(text) in {_norm(p) for p in prev[-2:]}:
        return True
    seen = {_norm(l) for p in prev for l in p.split('\n')}
    return any(len(_norm(l)) >= 3 and _norm(l) in seen for l in text.split('\n'))

def reply(user_text, temperature=None):
    temperature = TEMPERATURE if temperature is None else temperature
    history.append({'role': 'user', 'content': user_text})
    recent = history[1:][-12:]
    ctx = [{'role': 'system', 'content': build_system(recent)}] + recent
    prompt = render(ctx, add_generation_prompt=True)
    ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
    prev = [m['content'] for m in history[1:] if m['role'] == 'assistant'][-6:]
    rejected, scored, text, rescued = [], [], None, False
    if PICK_OK:
        try:
            text, scored, all_bad = pick_reply(generate_many(ids, PICK_N, PICK_TEMPERATURE), recent, prev)
            if all_bad:
                # 好的太少 = 前面的话已经把TA带偏了：只留你最近 3 句，不带记忆，重出一次
                mine = [m['content'] for m in history[1:] if m['role'] == 'user'][-3:]
                fresh = [{'role': 'user', 'content': '\n'.join(mine)}]
                p2 = render([{'role': 'system', 'content': SYSTEM}] + fresh, add_generation_prompt=True)
                ids2 = tokenizer(p2, return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
                t2, sc2, bad2 = pick_reply(generate_many(ids2, PICK_N, PICK_TEMPERATURE), fresh, prev)
                if t2 is not None and not bad2:
                    text, scored, rescued = t2, sc2, True
                    history[1:] = fresh          # 带偏的那段不要了
        except Exception as e:                   # 挑选出错（比如显存不够）就退回一条
            print('（挑选出错，这句用普通生成：', repr(e)[:120], '）')
            model.set_adapter('default'); text, scored = None, []
        if SHOW_MEMORY and scored:
            for t, v in sorted(scored, key=lambda q: -q[1]):
                print(f'  （候选 {v:+.1f} {t[:40]}）'.replace('\n', ' / '))
    for attempt in range(0 if text is not None else 4 if NO_REPEAT else 1):
        text = generate_once(ids, temperature + 0.05 * attempt)     # each retry is slightly more random
        if not NO_REPEAT or not repeats(text, prev):
            break
        rejected.append(text)
    else:
        if rejected: rejected.pop()              # all 4 repeated: use the last one anyway
    if rejected and SHOW_MEMORY:
        print(f'  （防复读：扔掉了 {len(rejected)} 个重复的回复）')
    history.append({'role': 'assistant', 'content': text})
    log_turn(user_text, text, rejected, scored, {'n_ctx': len(recent), 'mem': len(ctx[0]['content']) > len(SYSTEM), 'rescued': rescued})
    return text

while True:
    msg = input('我: ').strip()
    if not msg:
        continue
    if msg == 'q':
        break
    if msg == 'reset':
        history = history[:1]
        log_rows([{'role': 'event', 'content': 'reset'}])   # 下次接着聊、多轮 DPO 都从这里断开
        print('（已清空这次的上下文；聊天记录还在 Drive 上）')
        continue
    if msg == 'mem':
        SHOW_MEMORY = not SHOW_MEMORY
        print('（显示回忆：', '开' if SHOW_MEMORY else '关', '）')
        continue
    for line in reply(msg).split('\n'):
        print('@@PERSON@@:', line)
""")

md("""
## 8.（可选）导出 GGUF，在 Mac 上用 Ollama / LM Studio 本地跑

只建议 3B（约 2GB）：8GB 内存的 Mac 跑 7B 很吃力，14B 及以上跑不动。导出需要 10–20 分钟。
""")
code("""
EXPORT = False   # 改成 True 再运行
if EXPORT:
    GGUF_DIR = f'{OUT}/@@SLUG@@-{MODEL}-gguf'
    model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method='q4_k_m')
    !ls -lh "{GGUF_DIR}"
""")

md("""
## 下次直接聊天（不重新训练）

重新打开 notebook 时：在第 1 步选好**同一个** `MODEL` 并运行第 1、2 步，然后运行下面这格，再运行第 6.5 步（记忆库）和第 7 步（两格）。

`USE_DPO` 勾上（默认）= 用 `judge_dpo_colab.ipynb` 训出来的 DPO 版（`@@SLUG@@-<模型>-dpo-lora`，评委盲评最像TA的一版）；没有 DPO 版时自动退回 SFT 版。
想试旧版就把 `VERSION` 填成 `v1` 之类（对应 Drive 里 `-lora-v1` / `-dpo-lora-v1` 文件夹）。
""")
code("""
USE_DPO = True   # @param {type:"boolean"}
VERSION = ''     # @param {type:"string"}
_suf = f'-{VERSION}' if VERSION else ''
# 先找 DPO 版，再找 SFT 版
candidates = ([f'{OUT}/@@SLUG@@-{MODEL}-dpo-lora{_suf}'] if USE_DPO else []) + [f'{OUT}/@@SLUG@@-{MODEL}-lora{_suf}', f"{OUT}/@@SLUG@@-{MODEL.split('-')[-1]}-lora{_suf}"]
ADAPTER_DIR = next((p for p in candidates if os.path.exists(f'{p}/adapter_config.json')), None)
assert ADAPTER_DIR, f'没找到 LoRA，Drive 的 Chatbot/models/ 里现在有：{os.listdir(OUT)}；确认第 1 步选的 MODEL 和训练时一样'
print('加载', ADAPTER_DIR)
if IS_NEW:
    from unsloth import FastModel as Loader
    model, processor = Loader.from_pretrained(model_name=ADAPTER_DIR, max_seq_length=4096, load_in_4bit=True)
    tokenizer = getattr(processor, 'tokenizer', processor)
    TEMPLATE_KW = {'enable_thinking': False}
else:
    from unsloth import FastLanguageModel as Loader
    from unsloth.chat_templates import get_chat_template
    model, tokenizer = Loader.from_pretrained(model_name=ADAPTER_DIR, max_seq_length=4096, load_in_4bit=True)
    tokenizer = get_chat_template(tokenizer, chat_template='qwen-2.5')
    TEMPLATE_KW = {}
    fp = f'{ADAPTER_DIR}/fixed_tokens.pt'
    if os.path.exists(fp):   # Base 模型训练时补过的对话标记向量
        import torch
        emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        with torch.no_grad():
            for i, (e, h) in torch.load(fp).items():
                emb[i] = e.to(emb.device, emb.dtype)
                head[i] = h.to(head.device, head.dtype)
        print('已恢复 Base 模型的对话标记向量')

THINK = '<think>\\n\\n</think>\\n\\n'
A_TAG = '<|im_start|>assistant\\n'

def render(messages, add_generation_prompt=False):
    s = tokenizer.apply_chat_template(messages, tokenize=False,
                                      add_generation_prompt=add_generation_prompt, **TEMPLATE_KW)
    if IS_NEW:
        # Qwen3.5 只在最后一条回复前放空思考块，Qwen3.8 每条都放：统一成每条都有，训练和聊天格式一致
        s = s.replace(A_TAG + THINK, A_TAG).replace(A_TAG, A_TAG + THINK)
    return s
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

# ===================== One-click chat notebook: notebooks/chat_colab.ipynb =====================
import os
# Pieces copied straight from the cells above, so chat behaviour is always the same as train_colab's step 7
def _src(marker):
    hits = [c['source'] for c in cells if c['cell_type'] == 'code' and marker in c['source']]
    assert len(hits) == 1, marker
    return hits[0]

_reload = _src("USE_DPO = True")
_clean = _src("# 回复整理")
_memory = _src("INDEX_PATH = f'{OUT}/memory_bge-m3.npy'")
_memory = _memory[:_memory.index('# 试一下')].rstrip()          # skip the test queries
_chat = _src("RESUME = False")

_header = """MODEL = 'Qwen3-14B-Base'  # @param ['Qwen2.5-3B', 'Qwen2.5-7B', 'Qwen2.5-14B', 'Qwen2.5-32B', 'Qwen3-14B-Base', 'Qwen3.5-9B', 'Qwen3.8-27B']
IS_Q38 = MODEL.startswith('Qwen3.8')
IS_NEW = MODEL.startswith(('Qwen3.8', 'Qwen3.5'))
IS_BASE = MODEL.endswith('-Base')

!pip install -q --upgrade unsloth unsloth_zoo
!pip install -q sentence-transformers
if IS_NEW:
    !pip install -q flash-linear-attention

from google.colab import drive
drive.mount('/content/drive')
import os, json, torch
BASE = '/content/drive/MyDrive/Chatbot'
DATA = f'{BASE}/data'
OUT  = f'{BASE}/models'
assert torch.cuda.is_available(), '没有 GPU：代码执行程序 → 更改运行时类型 → 选 L4（或 T4）'"""

chat_cells = [
    {"cell_type": "markdown", "metadata": {}, "source": """# 和@@PERSON@@聊天

**用法：** 代码执行程序 → 更改运行时类型 → 选 **L4** GPU → 然后 **代码执行程序 → 全部运行**（Ctrl+F9 / ⌘F9）。
等 3–5 分钟（装环境、加载模型和记忆库），下面出现输入框就可以聊了。

- 命令：`q` 退出，`reset` 清空上下文，`mem` 显示每次想起了哪些回忆
- 退出后想再聊：只运行第二格就行（不用重新加载）
- 每句话都自动存到 Drive 的 `Chatbot/chat_log.jsonl`，每次打开都从头聊（想接着上次就勾 `RESUME`）
- 每句默认先出 8 条，由打分器挑一条接得上的（`PICK`，想关就取消勾选，关掉更快）
- 默认加载 Drive 上的最新版 DPO；参数（换模型、关防复读、关记忆等）在两格最上面的表单里，一般不用动
- 训练、导出等别的事还在 `train_colab.ipynb` 里"""},
    {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
     "source": "# @title 1. 准备（装环境、加载模型和记忆库）\n" + _header + "\n\n# ---------- 加载模型 ----------\n" + _reload
               + "\n\n# ---------- 回复整理 ----------\n" + _clean + "\n\n# ---------- 记忆库①：真实微信 ----------\n" + _memory
               + "\nprint('✅ 准备好了')"},
    {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
     "source": "# @title 2. 聊天（退出后再运行这一格就能再聊）\n" + _chat},
]
_chat_nb = {**nb, "cells": chat_cells}
_chat_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "chat_colab.ipynb")
dump_nb(_chat_nb, _chat_path)
print("也生成了", _chat_path)

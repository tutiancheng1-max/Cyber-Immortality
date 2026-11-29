#!/usr/bin/env python3
"""把从 Drive 下载的 judge/ 里待评的数据拆成小批任务，交给 Claude（订阅，在 Claude Code 里）打分。

用法:
    python3 scripts/judge_prep.py [--batch 50]

输入（从 Drive 的 Chatbot/judge/ 下载到本地 Chatbot/judge/）:
    prompts_dpo.jsonl, prompts_eval.jsonl     对话上下文 + TA的真实回复
    cands_<模型>.jsonl                        每段 4 个候选 → 需要排序
    cands_chat-<模型>.jsonl, prompts_chat.jsonl 多轮：你和模型聊天的每个位置的候选 → 需要排序（阶段 A2）
    eval_<标签>.jsonl                         每段 1 个回复 → 需要打分
    h2h_chat-<标签>.jsonl                     多轮评测：新模型 vs 当时的回复 → 二选一
输出:
    judge/RUBRIC.md                           评分标准（评委必读）
    judge/tasks/rank_<模型>_001.jsonl ...      排序任务
    judge/tasks/score_mix_001.jsonl ...      打分任务（混合盲评）
    judge/tasks/pair_mix_001.jsonl ...       二选一任务（多轮评测）
已经汇总进 ranked_*/score_* 的条目会跳过；还没汇总的旧任务和答案要先用 judge_collect.py 收掉。
"""
import argparse
import glob
import json
import os
import random
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "judge")
TASKS, ANSWERS = os.path.join(J, "tasks"), os.path.join(J, "answers")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PERSON, STYLE_PROFILE  # noqa: E402

RUBRIC = f"""# 评委标准：像不像「{PERSON}」本人

你在判断回复像不像TA本人在微信上会发的消息。**评判标准只有一个：像不像TA**（语气、长度、用词、态度、和上下文接不接得上）。

{STYLE_PROFILE}

规则：
- 排序任务里的 `real` 是TA当时真实发的回复，用来校准。候选不需要和 `real` 一样，但越像TA会说的越好
- **多轮任务**（id 以 `chat-` 开头，没有 `real`）：这是朋友和模型聊天的记录，`context` 里“{PERSON}”说的话其实是模型说的。
  除了像不像TA，还要看能不能把这段多轮对话接好：**重复TA前面已经说过的话**、**一直把问题推回去**（“你说呗”“你说啊”“我也不知道”轮着来）、
  **没接住朋友刚说的话**、**理解错意思后硬接** → 都要明显扣分
- 打分任务是**盲评**，不给 `real`：被评的可能是模型，也可能是TA本人的真实回复，同样条件打分，分数才能互相比较
- 说得“好”、“有帮助”、“完整”、“有礼貌”都**不加分**；像 AI 或客服（热情、完整句子、给建议、感叹号、“当然”“希望”“建议”）要**扣分**
- 回复里的换行表示分成几条消息连发（这是TA的习惯之一，不扣分）
- **接不上（鸡同鸭讲）是最严重的问题**：朋友多半在讲自己的事，回复要对得上他刚说的内容。答非所问、突然跳到没提过的事、自相矛盾、替对方说话、
  编出没发生的事（比如对方没发视频却说“你刚发的视频”）→ 即使语气再像也要排到后面、打低分
- 空回复、乱码、重复刷屏、出现 `<|...|>` 这类标记 → 最差
- 不要因为某个候选更长或更短就自动判好坏，要看TA在这个语境下会怎么回
- 每条独立判断，不要被同一批里别的条目影响

## 排序任务（tasks/rank_*.jsonl）
每行：`id`、`date`、`context`（最近几轮对话，“朋友”是对方）、`real`、`options`（A/B/C/D 等候选，顺序已打乱）。
输出到 `answers/` 下**同名文件**，每行一个 JSON：
```
{{"id": "...", "ranking": ["C", "A", "D", "B"], "reason": "一句话：最像的为什么像"}}
```
`ranking` 必须恰好包含该条所有选项字母各一次，从最像到最不像。

## 二选一任务（tasks/pair_*.jsonl）
每行：`id`、`date`、`context`（最近几轮对话）、`options`（A、B 两条，顺序随机）。选哪条更像TA、更能接住朋友刚说的话（看接不接得上、复读、推回、理解错、编没发生的事）。不要因为更短或更长就选。
两条确实分不出高下才选 `"tie"`。输出到 `answers/` 下**同名文件**，每行：
```
{{"id": "...", "pick": "A", "reason": "一句话"}}
```

## 打分任务（tasks/score_*.jsonl）
每行：`id`、`date`、`context`、`reply`（被评回复）。只凭上下文和上面的说话习惯判断。
打 1–10 分：10 = 完全就是TA会发的，5 = 有点像但能看出不是TA，1 = 完全不像。
TA本人的回复也会有接得不太顺、很随意的时候，真人感本身就是“像TA”的一部分；不要因为短或随意就扣分。
输出到 `answers/` 下**同名文件**，每行一个 JSON：
```
{{"id": "...", "score": 7, "reason": "一句话"}}
```
"""


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def fmt_context(ctx, last=8):
    who = {"user": "朋友", "assistant": PERSON}
    return "\n".join(f"{who[m['role']]}: {m['content']}" for m in ctx[-last:])


def shuffled_unique(cands, key):
    """和 notebook 里同一个逻辑：去重 + 用 id 做种子打乱。"""
    uniq = list(dict.fromkeys(c.strip() for c in cands if c.strip()))
    random.Random(key).shuffle(uniq)
    return uniq


def write_batches(prefix, rows, batch):
    paths = []
    for k in range(0, len(rows), batch):
        p = os.path.join(TASKS, f"{prefix}_{k // batch + 1:03d}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in rows[k:k + batch]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--anchors", type=int, default=50, help="how many of their real replies to mix into each round as anchors")
    ap.add_argument("--compare", nargs=2, metavar=("NEW", "OLD"), help="pick-one between two eval tags, e.g. --compare dpo-Qwen3-14B-Base dpo-Qwen3-14B-Base-v2")
    ap.add_argument("--include-old", action="store_true", help="also score the old-version eval_*-vN (for before/after comparison)")
    args = ap.parse_args()

    prompts = {x["id"]: x for f in ("prompts_dpo.jsonl", "prompts_eval.jsonl", "prompts_chat.jsonl") for x in read_jsonl(os.path.join(J, f))}
    assert prompts, f"{J} 里没有 prompts_*.jsonl：先把 Drive 的 Chatbot/judge/ 下载到这里"

    if glob.glob(os.path.join(ANSWERS, "*.jsonl")):
        raise SystemExit("judge/answers/ 里还有没汇总的答案：先运行 python3 scripts/judge_collect.py")
    if os.path.exists(TASKS):
        shutil.rmtree(TASKS)          # 任务文件都是可以重新生成的
    os.makedirs(TASKS)
    os.makedirs(ANSWERS, exist_ok=True)
    with open(os.path.join(J, "RUBRIC.md"), "w", encoding="utf-8") as f:
        f.write(RUBRIC)

    summary = []
    old_ver = re.compile(r"-v\d+$")   # old-version files renamed by stage A (-v1, -v2…): not scored by default
    for p in sorted(glob.glob(os.path.join(J, "cands_*.jsonl"))):
        name = os.path.basename(p)[len("cands_"):-len(".jsonl")]
        if old_ver.search(name):
            continue
        prefix = f"rank_{name}"
        done = {r["id"] for r in read_jsonl(os.path.join(J, f"ranked_{name}.jsonl"))}
        rows = []
        for c in read_jsonl(p):
            x = prompts.get(c["id"])
            shown = shuffled_unique(c["cands"], c["id"])
            if c["id"] in done or not x or len(shown) < 2:
                continue
            row = {"id": c["id"], "date": x["date"], "context": fmt_context(x["context"], last=12 if c["id"].startswith("chat-") else 8)}
            if x["real"].strip():
                row["real"] = x["real"]                # multi-turn tasks have no real reply
            row["options"] = {chr(65 + i): t for i, t in enumerate(shown)}
            rows.append(row)
        summary.append((prefix, len(rows), write_batches(prefix, rows, args.batch)))

    # ---- Score tasks: every model's replies mixed, shuffled, renumbered and scored blind ----
    # Once their real replies have been scored, each later round randomly mixes back in --anchors of them (default 50).
    # Their scores in the round minus their first-round scores = how much stricter or looser that round's judge is;
    # the comparison table calibrates with this.
    pending = {}                                   # tag -> [(id, reply)]
    for p in sorted(glob.glob(os.path.join(J, "eval_*.jsonl"))):
        tag = os.path.basename(p)[len("eval_"):-len(".jsonl")]
        if old_ver.search(tag) and not args.include_old:
            continue
        done = {r["id"] for r in read_jsonl(os.path.join(J, f"score_{tag}.jsonl"))}
        rows = [(r["id"], r["cands"][0] if r["cands"] else "") for r in read_jsonl(p)
                if r["id"] not in done and r["id"] in prompts]
        if rows:
            pending[tag] = rows
    model_tags = sorted(t for t in pending if t != "real")
    anchor_rows = read_jsonl(os.path.join(J, "score_anchor.jsonl"))
    base = "+".join(model_tags) or "real"          # name of this round: which models are being scored
    rnd, k = base, 1
    while args.anchors > 0 and sum(r.get("round") == rnd for r in anchor_rows) >= args.anchors:
        k += 1                                     # a re-trained model with the same name (e.g. DPO v2): this round's anchors are already full, start a new round
        rnd = f"{base}#{k}"
    real_scored = [r["id"] for r in read_jsonl(os.path.join(J, "score_real.jsonl"))]
    if model_tags and "real" not in pending and real_scored and args.anchors > 0:
        real_text = {r["id"]: r["cands"][0] for r in read_jsonl(os.path.join(J, "eval_real.jsonl"))}
        picked = random.Random(rnd).sample(sorted(real_scored), min(args.anchors, len(real_scored)))
        have = {r["id"] for r in anchor_rows if r.get("round") == rnd}
        anchors = [(i, real_text[i]) for i in picked if i not in have and i in real_text]
        if anchors:
            pending["anchor"] = anchors

    items = [(tag, i, reply) for tag in sorted(pending) for i, reply in pending[tag]]
    random.Random(rnd).shuffle(items)
    keymap, rows = {}, []
    for k, (tag, i, reply) in enumerate(items, 1):
        key = f"s{k:04d}"                          # scorers only see this number, not which model it is or whether it's the real person
        keymap[key] = {"tag": tag, "id": i, "round": rnd}
        x = prompts[i]
        rows.append({"id": key, "date": x["date"], "context": fmt_context(x["context"]), "reply": reply})
    with open(os.path.join(TASKS, "score_map.json"), "w", encoding="utf-8") as f:
        json.dump(keymap, f, ensure_ascii=False)
    paths = write_batches("score_mix", rows, args.batch)
    for tag in sorted(pending):
        summary.append((f"score_{tag}" + ("（锚点：TA的真实回复）" if tag == "anchor" else ""), len(pending[tag]), []))
    if rows:
        summary.append((f"→ 打分混在一起，本轮「{rnd}」", len(rows), paths))

    # ---- Pick-one tasks: at the positions held out from the chat log, new model vs the reply given at the time (blind, order random) ----
    pmap, prows, same = {}, [], 0

    def add_pair(tag, i, new, old, last):
        nonlocal same
        new, old = new.strip(), old.strip()
        if i in {r["id"] for r in read_jsonl(os.path.join(J, f"h2hres_{tag}.jsonl"))} or not new or not old:
            return
        if new == old:
            same += 1
            return
        x = prompts[i]
        flip = random.Random(tag + i).random() < 0.5
        key = f"h{len(prows) + 1:04d}"
        pmap[key] = {"tag": tag, "id": i, "A": "new" if flip else "old", "B": "old" if flip else "new"}
        prows.append({"id": key, "date": x["date"], "context": fmt_context(x["context"], last=last),
                      "options": {"A": new if flip else old, "B": old if flip else new}})

    for p in sorted(glob.glob(os.path.join(J, "h2h_chat-*.jsonl"))):
        tag = os.path.basename(p)[len("h2h_"):-len(".jsonl")]
        if old_ver.search(tag):
            continue
        for r in read_jsonl(p):
            if r["id"] in prompts and r["cands"]:
                add_pair(tag, r["id"], r["cands"][0], prompts[r["id"]].get("orig", ""), 12)
    if args.compare:
        nt, ot = args.compare
        na, oa = [{r["id"]: r["cands"][0] for r in read_jsonl(os.path.join(J, f"eval_{t}.jsonl")) if r["cands"]} for t in (nt, ot)]
        assert na and oa, f"找不到 eval_{nt}.jsonl 或 eval_{ot}.jsonl"
        for i in sorted(set(na) & set(oa) & set(prompts)):
            add_pair(f"{nt}_vs_{ot}", i, na[i], oa[i], 8)
    if prows:
        random.Random("pairs").shuffle(prows)
        with open(os.path.join(TASKS, "pair_map.json"), "w", encoding="utf-8") as f:
            json.dump(pmap, f, ensure_ascii=False)
        summary.append(("pair（二选一）", len(prows), write_batches("pair_mix", prows, args.batch)))
        if same:
            print(f"（二选一里有 {same} 个位置两边一模一样，跳过）")

    total = 0
    for prefix, n, paths in summary:
        if prefix.startswith("→"):
            print(f"  {prefix}：{n} 条 → {len(paths)} 个任务文件")
            continue
        total += n
        print(f"{prefix}: 待评 {n} 条" + (f" → {len(paths)} 个任务文件" if paths else ""))
    print(f"共 {total} 条。评分标准：judge/RUBRIC.md；任务：judge/tasks/；答案写到 judge/answers/（同名文件）")


if __name__ == "__main__":
    main()

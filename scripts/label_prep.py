#!/usr/bin/env python3
"""把 SFT 候选拆成“接不接得上”的标注任务（两遍，第二遍打乱选项），写到 rlaif/real1/。

用法: python3 scripts/label_prep.py [题数=600] [份数=9]
需要 judge/prompts_dpo.jsonl 和 judge/cands_Qwen3-14B-Base.jsonl（judge_dpo_colab 阶段 A 的产出）。
第一遍: tasks_K.jsonl → 评委写 ans1_K.jsonl；第二遍: tasks2_K.jsonl → ans2_K.jsonl（说明在 rlaif/LABEL_BRIEF.md）。
然后运行 rerank_data.py（打分器数据）或 real_pairs.py（训练对）。
"""
import json, os, random, sys
from judge_prep import J, fmt_context, read_jsonl, shuffled_unique

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{B}/rlaif/real1"
N, K = (int(sys.argv[1]) if len(sys.argv) > 1 else 600), (int(sys.argv[2]) if len(sys.argv) > 2 else 9)
P = {x["id"]: x for x in read_jsonl(f"{J}/prompts_dpo.jsonl")}
C = {r["id"]: r["cands"] for r in read_jsonl(f"{J}/cands_Qwen3-14B-Base.jsonl") if r["id"] in P}
assert C, "没有候选：先把 judge/ 从 Drive 下载到这里"
if os.path.exists(f"{D}/map2.json"):
    raise SystemExit(f"{D} 里已经有任务，先移走")
os.makedirs(D, exist_ok=True)
rng = random.Random(0)
ids = [i for i in sorted(C) if len(shuffled_unique(C[i], i)) >= 2]
ids = rng.sample(ids, min(N, len(ids)))
t1, t2, mp = [], [], {}
for i in ids:
    u = shuffled_unique(C[i], i)
    o = {chr(65 + k): t for k, t in enumerate(u)}
    base = {"id": i, "date": P[i]["date"], "context": fmt_context(P[i]["context"])}
    t1.append({**base, "options": o})
    ls = list(o); rng.shuffle(ls)
    mp[i] = {chr(65 + k): l for k, l in enumerate(ls)}          # 第二遍的字母 -> 第一遍的字母
    t2.append({**base, "options": {a: o[b] for a, b in mp[i].items()}})
rng.shuffle(t2)
for name, rows in (("tasks", t1), ("tasks2", t2)):
    for k in range(K):
        with open(f"{D}/{name}_{k + 1}.jsonl", "w", encoding="utf-8") as f:
            for r in rows[k::K]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(mp, open(f"{D}/map2.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(t1), "题 ×2 遍，各", K, "份 →", D)

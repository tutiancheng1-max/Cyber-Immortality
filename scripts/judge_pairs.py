#!/usr/bin/env python3
"""两两盲比出题（不泄题版）：同一个评委的题里，不会有一题的上下文露出另一题TA的真实回复。

用法: python3 scripts/judge_pairs.py 新名字=eval标签 旧名字=eval标签 [旧名字=eval标签 ...]
例:   python3 scripts/judge_pairs.py v3=dpo-Qwen3-14B-Base v2=dpo-Qwen3-14B-Base-v2 sft=sft-Qwen3-14B-Base
输出 judge/tasks/pair_mix_*.jsonl（每个文件一个评委）和 pair_map.json；评完仍用 judge_collect.py 汇总。
"""
import glob, json, os, random, sys
from judge_prep import J, TASKS, ANSWERS, RUBRIC, read_jsonl, fmt_context

JUDGES = int(os.environ.get("JUDGES", "4"))
specs = [a.split("=", 1) for a in sys.argv[1:]]
new, olds = specs[0], specs[1:]
P = {x["id"]: x for x in read_jsonl(os.path.join(J, "prompts_eval.jsonl"))}
ev = {n: {r["id"]: r["cands"][0].strip() for r in read_jsonl(os.path.join(J, f"eval_{t}.jsonl")) if r["cands"]} for n, t in specs}
if glob.glob(os.path.join(ANSWERS, "*.jsonl")):
    raise SystemExit("judge/answers/ 里还有没汇总的答案")
os.makedirs(TASKS, exist_ok=True); os.makedirs(ANSWERS, exist_ok=True)
for f in glob.glob(os.path.join(TASKS, "*")):
    os.remove(f)
open(os.path.join(J, "RUBRIC.md"), "w", encoding="utf-8").write(RUBRIC)

conv = lambda i: i.rsplit("-", 1)[0]
turn = lambda i: int(i.rsplit("-", 1)[1])
shown = {i: [m["content"] for m in x["context"][-8:]] for i, x in P.items()}
def leaks(a, b):      # b 的上下文里露出了 a 的真实回复
    return conv(a) == conv(b) and turn(a) < turn(b) and P[a]["real"] in shown[b] and P[a]["real"].strip()
bad = {i: {k for k in P if k != i and (leaks(i, k) or leaks(k, i))} for i in P}

items, same = [], {}
for on, _ in olds:
    for i in P:
        if i not in ev[new[0]] or i not in ev[on]:
            continue
        if ev[new[0]][i] == ev[on][i]:
            same[on] = same.get(on, 0) + 1
            continue
        items.append((on, i))
rng = random.Random(f"pairs-{new[0]}")
rng.shuffle(items)
items.sort(key=lambda t: -len(bad[t[1]]))          # 冲突最多的先放
n = JUDGES
while True:
    box = [[] for _ in range(n)]
    ok = True
    for it in items:
        cands = sorted(range(n), key=lambda k: (len(box[k]), k))
        for k in cands:
            got = {i for _, i in box[k]}
            if it[1] not in got and not (bad[it[1]] & got):
                box[k].append(it); break
        else:
            ok = False; break
    if ok: break
    n += 1
pmap, kk = {}, 0
for j, b in enumerate(box, 1):
    rng.shuffle(b)
    with open(os.path.join(TASKS, f"pair_mix_{j:03d}.jsonl"), "w", encoding="utf-8") as f:
        for on, i in b:
            kk += 1; key = f"h{kk:04d}"
            flip = rng.random() < 0.5
            a, c = (ev[new[0]][i], ev[on][i]) if flip else (ev[on][i], ev[new[0]][i])
            pmap[key] = {"tag": f"{new[0]}_vs_{on}", "id": i, "A": "new" if flip else "old", "B": "old" if flip else "new"}
            f.write(json.dumps({"id": key, "date": P[i]["date"], "context": fmt_context(P[i]["context"]), "options": {"A": a, "B": c}}, ensure_ascii=False) + "\n")
json.dump(pmap, open(os.path.join(TASKS, "pair_map.json"), "w", encoding="utf-8"))
print(f"{len(items)} 题 → {n} 个评委文件 {[len(b) for b in box]}；一模一样跳过 {same}")

#!/usr/bin/env python3
"""多轮 RLAIF：Sonnet 演“我”和模型聊，从模型的 4 条候选里挑好的；挑出的好/差对用来做 DPO。

Sonnet 只挑、不替TA写。流程（run 的文件都在 rlaif/<run>/）：
    rlaif.py init <run>                  用 openers.jsonl（每行 {"id","text"}）建 state.json
    rlaif.py ask <run>                   生成 in_KK.jsonl（上传到 Drive 的 Chatbot/rlaif/<run>/，Colab 会回 out_KK.jsonl）
    rlaif.py tasks <run> [--judges 4]    out_KK.jsonl 下载好以后，出盲评题 tasks_KK_J.jsonl
    rlaif.py collect <run>               收 answers_KK_J.jsonl，续上对话（自动检查格式，有错不写）
    rlaif.py pairs <run>                 训练对 rlaif_pairs.jsonl、留出题 heldout.jsonl，并打印体检数字
每 5 段对话留 1 段不训练（HELD）。候选里有一半的题按随机的一条续聊，另一半按挑中的最好那条续聊。
"""
import argparse, glob, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TURNS, CTX, HELD = 6, 12, 5

rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def wr(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
def load(d):
    return json.load(open(os.path.join(d, "state.json"), encoding="utf-8"))
def save(d, s):
    t = os.path.join(d, "state.json.tmp")
    json.dump(s, open(t, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(t, os.path.join(d, "state.json"))
def fmt(ctx):
    return "\n".join(("朋友" if m["role"] == "user" else "TA") + ": " + m["content"] for m in ctx)

def cmd_init(d, a):
    p = os.path.join(d, "state.json")
    assert not os.path.exists(p), "已经有 state.json"
    ops = rd(os.path.join(d, "openers.jsonl"))
    assert len({o["id"] for o in ops}) == len(ops) and all(o["text"].strip() for o in ops)
    convs = [{"id": o["id"], "held": k % HELD == HELD - 1, "msgs": [{"role": "user", "content": o["text"].strip()}]} for k, o in enumerate(ops)]
    save(d, {"round": 1, "convs": convs, "points": []})
    print(len(convs), "段对话，留出", sum(c["held"] for c in convs))

def cmd_ask(d, a):
    s = load(d); k = s["round"]
    rows = [{"id": c["id"], "context": c["msgs"][-CTX:] if c["msgs"][-CTX:][0]["role"] == "user" else c["msgs"][-CTX + 1:]} for c in s["convs"]]
    assert all(r["context"][0]["role"] == "user" and r["context"][-1]["role"] == "user" for r in rows)
    p = os.path.join(d, f"in_{k:02d}.jsonl"); wr(p, rows); print(p, len(rows))

def cmd_tasks(d, a):
    s = load(d); k = s["round"]
    out = {r["id"]: r for r in rd(os.path.join(d, f"out_{k:02d}.jsonl"))}
    miss = [c["id"] for c in s["convs"] if c["id"] not in out]
    assert not miss, f"out_{k:02d} 缺 {len(miss)} 段：还没同步完"
    tasks, maps = [], {}
    for c in s["convs"]:
        uniq = list(dict.fromkeys(x.strip() for x in out[c["id"]]["cands"] if x.strip())) or ["嗯"]
        rng = random.Random(f"{c['id']}-{k}"); rng.shuffle(uniq)
        opt = {chr(65 + i): t for i, t in enumerate(uniq)}
        cont = "best" if rng.random() < 0.5 else rng.choice(sorted(opt))
        maps[c["id"]] = {"opt": opt, "cont": cont}
        tasks.append({"id": c["id"], "context": fmt(c["msgs"][-CTX:]), "options": opt, "continue_with": cont, "last_round": k == TURNS})
    json.dump(maps, open(os.path.join(d, f"map_{k:02d}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for j in range(a.judges):
        wr(os.path.join(d, f"tasks_{k:02d}_{j + 1}.jsonl"), tasks[j::a.judges])
    print(f"第 {k} 轮：{len(tasks)} 题 → {a.judges} 份")

def cmd_collect(d, a):
    s = load(d); k = s["round"]
    maps = json.load(open(os.path.join(d, f"map_{k:02d}.json"), encoding="utf-8"))
    ans, bad = {}, []
    for p in sorted(glob.glob(os.path.join(d, f"answers_{k:02d}_*.jsonl"))):
        for r in rd(p):
            ans[r.get("id")] = r
    for c in s["convs"]:
        r, m = ans.get(c["id"]), maps[c["id"]]
        if r is None: bad.append((c["id"], "没答")); continue
        L = sorted(m["opt"])
        if sorted(r.get("ranking", [])) != L: bad.append((c["id"], "ranking"))
        elif sorted(r.get("fits", {})) != L or not all(type(v) is bool for v in r["fits"].values()): bad.append((c["id"], "fits"))
        elif k < TURNS and not str(r.get("next", "")).strip(): bad.append((c["id"], "next 空"))
        elif any(str(r.get("next", "")).strip() == t for t in m["opt"].values()): bad.append((c["id"], "next 抄了候选"))
    if bad:
        raise SystemExit(f"{len(bad)} 条有问题，没有写入：{bad[:10]}")
    for c in s["convs"]:
        r, m = ans[c["id"]], maps[c["id"]]
        s["points"].append({"id": f"{c['id']}-t{k}", "conv": c["id"], "turn": k, "held": c["held"], "context": list(c["msgs"][-CTX:]),
                            "opt": m["opt"], "fits": r["fits"], "ranking": r["ranking"], "cont": m["cont"], "reason": r.get("reason", "")})
        pick = r["ranking"][0] if m["cont"] == "best" else m["cont"]
        c["msgs"].append({"role": "assistant", "content": m["opt"][pick]})
        if k < TURNS:
            c["msgs"].append({"role": "user", "content": str(r["next"]).strip()})
    s["round"] = k + 1
    save(d, s)
    q = [p for p in s["points"] if p["turn"] == k]
    print(f"第 {k} 轮收完 {len(q)} 段；单条接得上 {sum(sum(p['fits'].values()) for p in q) / sum(len(p['fits']) for p in q):.0%}；至少一条接得上 {sum(any(p['fits'].values()) for p in q) / len(q):.0%}")

def cmd_recheck(d, a):
    """独立重标：第 k 轮的题全给第 k 个评委（同一评委看不到后文）。答案写 re_answers_K.jsonl：{"id","fits"}"""
    s = load(d)
    for k in range(1, TURNS + 1):
        wr(os.path.join(d, f"re_tasks_{k}.jsonl"), [{"id": p["id"], "context": fmt(p["context"]), "options": p["opt"]} for p in s["points"] if p["turn"] == k])
    print("re_tasks_1..6 写好")

def cmd_merge(d, a):
    """收重标：points 里加 fits2，打印两次一致率。"""
    s = load(d); R = {}
    for p in sorted(glob.glob(os.path.join(d, "re_answers_*.jsonl"))):
        for r in rd(p): R[r["id"]] = r
    n = ag = 0; c = [0, 0, 0, 0]
    for p in s["points"]:
        f = R[p["id"]]["fits"]
        assert sorted(f) == sorted(p["opt"]) and all(type(v) is bool for v in f.values()), p["id"]
        p["fits2"] = f
        for x in f: n += 1; ag += f[x] == p["fits"][x]; c[2 * p["fits"][x] + f[x]] += 1
    save(d, s)
    pe = ((c[0] + c[1]) * (c[0] + c[2]) + (c[2] + c[3]) * (c[1] + c[3])) / n / n
    print(f"{n} 条：一致 {ag / n:.0%}，kappa {(ag / n - pe) / (1 - pe):.2f}；两次都接不上 {c[0]}，只第一次 {c[1]}，只第二次 {c[2]}，都接得上 {c[3]}")

def ok_len(a, b, ratio=2.0):
    la, lb = max(len(a), 4), max(len(b), 4)
    return la <= ratio * lb and lb <= ratio * la

def cmd_pairs(d, a):
    s = load(d); pairs, held = [], []
    for p in s["points"]:
        if p["held"]:
            held.append({"id": p["id"], "context": p["context"], "old": p["opt"], "date": "", "real": ""})
            continue
        both = {x: (p["fits"][x], p.get("fits2", p["fits"])[x]) for x in p["opt"]}
        good = [x for x in p["ranking"] if both[x] == (True, True)]           # 两批评委都说接得上
        if not good: continue                                  # 四条都接不上：没有好的可学
        n = 0
        for x in reversed(p["ranking"]):                       # 差的从最不像的开始；只用接不上的当“差”
            for g in good[:2]:
                if both[x] == (False, False) and n < 2 and ok_len(p["opt"][g], p["opt"][x]):
                    pairs.append({"id": p["id"], "context": p["context"], "chosen": p["opt"][g], "rejected": p["opt"][x], "kind": "fit"}); n += 1; break
        if not n and len(good) == len(p["ranking"]) >= 3 and ok_len(p["opt"][good[0]], p["opt"][good[-1]]):
            pairs.append({"id": p["id"], "context": p["context"], "chosen": p["opt"][good[0]], "rejected": p["opt"][good[-1]], "kind": "style"})
    wr(os.path.join(d, "rlaif_pairs.jsonl"), pairs); wr(os.path.join(d, "heldout.jsonl"), held)
    for nm, sel in (("训练", [p for p in s["points"] if not p["held"]]), ("留出", [p for p in s["points"] if p["held"]])):
        if sel:
            print(nm, len(sel), f"题：单条接得上 {sum(sum(p['fits'].values()) for p in sel) / sum(len(p['fits']) for p in sel):.0%}，至少一条 {sum(any(p['fits'].values()) for p in sel) / len(sel):.0%}")
    import statistics as st
    c, r = [len(x["chosen"]) for x in pairs], [len(x["rejected"]) for x in pairs]
    if pairs:
        print(f"训练对 {len(pairs)}（接得上 vs 接不上 {sum(x['kind'] == 'fit' for x in pairs)}）；好/差中位 {st.median(c)}/{st.median(r)} 字，好的更短 {sum(x < y for x, y in zip(c, r)) / len(pairs):.0%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "ask", "tasks", "collect", "recheck", "merge", "pairs"]); ap.add_argument("run"); ap.add_argument("--judges", type=int, default=4)
    a = ap.parse_args(); d = os.path.join(ROOT, "rlaif", a.run); os.makedirs(d, exist_ok=True)
    globals()["cmd_" + a.cmd](d, a)

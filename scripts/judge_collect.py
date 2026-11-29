#!/usr/bin/env python3
"""检查并汇总 judge/answers/ 里的评分，写成 notebook 要的格式。

用法:
    python3 scripts/judge_collect.py

输出（上传回 Drive 的 Chatbot/judge/）:
    judge/ranked_<模型>.jsonl     {"id", "ranking": [从最像到最不像的回复原文], "reason"}
    judge/score_<标签>.jsonl      {"id", "score", "reason", "round"}（混合盲评的编号会按 tasks/score_map.json 换回真实 id 和模型）
    judge/score_anchor.jsonl     锚点：每轮混进去的TA的真实回复的分数
    judge/h2hres_<标签>.jsonl     多轮二选一：{"id", "winner": "new"/"old"/"tie", "reason"}，最后打印胜负
格式不对、字母不全、分数越界或没答的条目不会写进去，并会列出来；处理过的任务和答案移到 judge/archive/，
重新运行 judge_prep.py 会把没写进去的条目重新列为待评。
"""
import glob
import json
import os
import shutil
import time
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "judge")
TASKS, ANSWERS = os.path.join(J, "tasks"), os.path.join(J, "answers")
ARCHIVE = os.path.join(J, "archive", time.strftime("%Y%m%d-%H%M%S"))


def read_jsonl(p):
    out = []
    if os.path.exists(p):
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"_bad_line": i})
    return out


def main():
    written, problems, missing = {}, [], 0
    mp = os.path.join(TASKS, "score_map.json")
    keymap = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    pp = os.path.join(TASKS, "pair_map.json")
    pairmap = json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else {}
    have_cache = {}

    def have(path):
        if path not in have_cache:
            have_cache[path] = {(r.get("id"), r.get("round")) for r in read_jsonl(path)}   # anchors repeat across rounds: key by (id, round)
        return have_cache[path]

    for tp in sorted(glob.glob(os.path.join(TASKS, "*.jsonl"))):
        fname = os.path.basename(tp)
        kind, rest = fname.split("_", 1)
        target_name = rest.rsplit("_", 1)[0]                       # strip _001
        mixed = kind == "score" and target_name == "mix"            # mixed blind score: the number maps back to the model and the real id
        answers = {a.get("id"): a for a in read_jsonl(os.path.join(ANSWERS, fname)) if "id" in a}
        new_rows = {}                                               # out_path -> rows
        for t in read_jsonl(tp):
            if kind == "pair":
                m = pairmap.get(t["id"])
                if m is None:
                    problems.append(f"{fname} {t['id']}: 不在 pair_map.json 里（重新运行 judge_prep.py）")
                    continue
                out_path, real_id, extra = os.path.join(J, f"h2hres_{m['tag']}.jsonl"), m["id"], {}
            elif mixed:
                m = keymap.get(t["id"])
                if m is None:
                    problems.append(f"{fname} {t['id']}: 不在 score_map.json 里（任务文件和编号表对不上，重新运行 judge_prep.py）")
                    continue
                out_path, real_id, extra = os.path.join(J, f"score_{m['tag']}.jsonl"), m["id"], {"round": m["round"]}
            else:
                out_path = os.path.join(J, f"ranked_{target_name}.jsonl" if kind == "rank" else f"score_{target_name}.jsonl")
                real_id, extra = t["id"], {}
            a = answers.get(t["id"])
            if (real_id, extra.get("round")) in have(out_path):
                continue
            if a is None:
                missing += 1
                continue
            if kind == "pair":
                pick = str(a.get("pick", "")).strip()
                pick = pick.upper() if pick.upper() in ("A", "B") else pick.lower()
                if pick not in ("A", "B", "tie"):
                    problems.append(f"{fname} {t['id']}: pick={a.get('pick')!r} 应该是 A、B 或 tie")
                    continue
                new_rows.setdefault(out_path, []).append({"id": real_id, "winner": "tie" if pick == "tie" else m[pick], "reason": a.get("reason", "")})
            elif kind == "rank":
                letters = sorted(t["options"])
                rk = [str(x).strip().upper()[:1] for x in a.get("ranking", [])]
                if sorted(rk) != letters:
                    problems.append(f"{fname} {t['id']}: ranking={a.get('ranking')} 应该是 {letters} 的一种排列")
                    continue
                new_rows.setdefault(out_path, []).append({"id": real_id, "ranking": [t["options"][x] for x in rk], "reason": a.get("reason", "")})
            else:
                try:
                    s = float(a.get("score"))
                except (TypeError, ValueError):
                    problems.append(f"{fname} {t['id']}: score={a.get('score')!r} 不是数字")
                    continue
                if not 1 <= s <= 10:
                    problems.append(f"{fname} {t['id']}: score={s} 不在 1–10")
                    continue
                new_rows.setdefault(out_path, []).append({"id": real_id, "score": s, "reason": a.get("reason", ""), **extra})
        for out_path, rs in new_rows.items():
            with open(out_path, "a", encoding="utf-8") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            have(out_path).update((r["id"], r.get("round")) for r in rs)
            written[os.path.basename(out_path)] = written.get(os.path.basename(out_path), 0) + len(rs)
        ap = os.path.join(ANSWERS, fname)
        if os.path.exists(ap):     # 收完就归档；没答完/有问题的条目下次 judge_prep.py 会重新列出来
            os.makedirs(ARCHIVE, exist_ok=True)
            shutil.move(ap, os.path.join(ARCHIVE, "answer_" + fname))
            shutil.move(tp, os.path.join(ARCHIVE, "task_" + fname))

    for k, v in sorted(written.items()):
        total = len(read_jsonl(os.path.join(J, k)))
        print(f"{k}: 本次新增 {v}，共 {total} 条")
    print(f"还没有答案的：{missing} 条")
    if problems:
        print(f"格式有问题、已跳过的：{len(problems)} 条")
        for p in problems[:20]:
            print("  ", p)
    for p in sorted(glob.glob(os.path.join(J, "h2hres_*.jsonl"))):
        rs = read_jsonl(p)
        w = {k: sum(r.get("winner") == k for r in rs) for k in ("new", "old", "tie")}
        m = w["new"] + w["old"]
        if m:
            k = min(w["new"], w["old"])
            pval = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)   # two-sided sign test
            verdict = "差别显著" if pval < 0.05 else "差别还不显著（可能是运气）"
            print(f"{os.path.basename(p)}：新模型赢 {w['new']}，旧的赢 {w['old']}，平 {w['tie']}；新模型胜率 {w['new'] / m:.0%}，p={pval:.3f}，{verdict}")
    print("把 judge/ 里的 ranked_*.jsonl、score_*.jsonl、h2hres_*.jsonl 上传回 Drive 的 Chatbot/judge/（覆盖同名文件）")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""把聊天记录 Markdown 清洗成多轮对话训练数据 (OpenAI messages / ShareGPT 风格 JSONL)。

用法:
    python3 scripts/clean_chats.py            # 读取 raw/20*.md，输出到 data/

规则:
- config.ME -> user，config.PERSON -> assistant
- 连续同一人发的消息合并成一轮（用换行分隔，保留连发短句的习惯）
- 两条消息间隔超过 SESSION_GAP_MIN 分钟，切成新会话
- 撤回提示行丢弃
- 纯媒体消息([图片][表情]...)：user 侧保留作上下文，assistant 侧丢弃
- 微信小表情如 [吃瓜][旺柴] 保留（这是说话风格的一部分）
- user 引用回复时，把被引用内容以「回复：…」附在后面；assistant 侧不保留引用
- 每个会话必须以 user 开头；长会话按 MAX_TURNS 切块
- 按会话随机划分 train / val
"""
import glob
import json
import os
import random
import re
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "raw")
OUT_DIR = os.path.join(ROOT, "data")

sys.path.insert(0, ROOT)
from config import ME, PERSON, SYSTEM_PROMPT  # noqa: E402
SESSION_GAP_MIN = 60
MAX_TURNS = 24          # 每个样本最多多少轮(user+assistant 各算一轮)
MAX_CHARS = 4000        # 每个样本最多字符数
VAL_RATIO = 0.05
SEED = 42

MEDIA_TOKENS = {"[图片]", "[视频]", "[表情]", "[语音]", "[文件]", "[链接]",
                "[聊天记录]", "[视频号]", "[位置]", "[名片]", "[动画表情]"}

RE_DATE = re.compile(r"^## (\d{4}-\d{2}-\d{2})")
RE_MSG = re.compile(r"^- (\d{2}:\d{2}) \*\*(.+?)\*\*: ?(.*)$")
RE_SYS = re.compile(r"^- (\d{2}:\d{2}) _.*_$")          # 撤回等系统提示
RE_QUOTE = re.compile(r"^  > (?:[^:：]*?)[:：] ?(.*)$")
RE_CONT = re.compile(r"^  (?!>)(.*)$")


def parse_file(path):
    msgs, date = [], None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if m := RE_DATE.match(line):
                date = m.group(1)
                continue
            if RE_SYS.match(line):
                msgs.append(None)  # 占位，表示上一条结束
                continue
            if m := RE_MSG.match(line):
                hhmm, who, text = m.groups()
                ts = datetime.strptime(f"{date} {hhmm}", "%Y-%m-%d %H:%M")
                msgs.append({"ts": ts, "who": who, "text": text.strip(), "quote": None})
                continue
            last = msgs[-1] if msgs and msgs[-1] is not None else None
            if last is None:
                continue
            if m := RE_QUOTE.match(line):
                last["quote"] = m.group(1).strip()
            elif m := RE_CONT.match(line):
                last["text"] += "\n" + m.group(1).strip()
    return [m for m in msgs if m is not None]


def is_media_only(text):
    return text.strip() in MEDIA_TOKENS


def clean_text(text):
    text = re.sub(r"[ \t　]{2,}", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def to_sessions(msgs):
    sessions, cur, prev_ts = [], [], None
    for m in msgs:
        if prev_ts and (m["ts"] - prev_ts).total_seconds() > SESSION_GAP_MIN * 60:
            sessions.append(cur)
            cur = []
        cur.append(m)
        prev_ts = m["ts"]
    if cur:
        sessions.append(cur)
    return sessions


def session_to_turns(session):
    turns = []  # [{"role":..., "content":...}]
    for m in session:
        if m["who"] == ME:
            role = "user"
            text = m["text"]
            if m["quote"] and not is_media_only(m["quote"]):
                text = f"{text}「回复：{m['quote'][:80]}」"
        elif m["who"] == PERSON:
            role = "assistant"
            if is_media_only(m["text"]):
                continue
            text = m["text"]
        else:
            continue
        text = clean_text(text)
        if not text:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n" + text
        else:
            turns.append({"role": role, "content": text})
    # 必须以 user 开头，以 assistant 结尾
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()
    return turns


def chunk(turns):
    """把长会话切块；每块以 user 开头、assistant 结尾。"""
    out, cur, chars = [], [], 0
    for t in turns:
        if cur and t["role"] == "user" and (len(cur) >= MAX_TURNS or chars + len(t["content"]) > MAX_CHARS):
            out.append(cur)
            cur, chars = [], 0
        cur.append(t)
        chars += len(t["content"])
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= 2 and c[-1]["role"] == "assistant"]


def main():
    files = sorted(glob.glob(os.path.join(SRC_DIR, "20*.md")))
    msgs = []
    for p in files:
        msgs.extend(parse_file(p))
    msgs.sort(key=lambda m: m["ts"])

    samples = []
    for s in to_sessions(msgs):
        for c in chunk(session_to_turns(s)):
            samples.append({
                "date": s[0]["ts"].strftime("%Y-%m-%d"),
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + c,
            })

    random.Random(SEED).shuffle(samples)
    n_val = max(1, int(len(samples) * VAL_RATIO))
    val, train = samples[:n_val], samples[n_val:]

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_asst = sum(1 for s in samples for m in s["messages"] if m["role"] == "assistant")
    n_chars = sum(len(m["content"]) for s in samples for m in s["messages"] if m["role"] == "assistant")
    stats = {
        "source_files": len(files),
        "raw_messages": len(msgs),
        "samples_total": len(samples),
        "train": len(train),
        "val": len(val),
        "assistant_turns": n_asst,
        "assistant_chars": n_chars,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

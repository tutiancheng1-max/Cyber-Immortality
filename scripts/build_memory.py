#!/usr/bin/env python3
"""把原始聊天记录切成带日期的"记忆片段"，供聊天时检索。

用法:
    python3 scripts/build_memory.py           # 读取 raw/20*.md，输出 data/memory_chunks.jsonl

每个片段 = 一段会话里连续的若干条消息（双方都有），约 CHUNK_CHARS 字，
相邻片段重叠 OVERLAP_MSGS 条，避免一件事被切断。向量化在 Colab 上做（见 notebook 第 6.5 步）。
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_chats import ME, PERSON, ROOT, clean_text, is_media_only, parse_file, to_sessions  # noqa: E402

SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "raw")
OUT_PATH = os.path.join(ROOT, "data", "memory_chunks.jsonl")

CHUNK_CHARS = 300     # 每个片段大约多少字
MAX_MSGS = 24         # 每个片段最多多少条消息
OVERLAP_MSGS = 4      # 相邻片段重叠的消息数
MIN_CHARS = 20        # 太短的片段（比如只有"嗯""好"）不要


def session_messages(session):
    out = []
    for m in session:
        if m["who"] not in (ME, PERSON) or is_media_only(m["text"]):
            continue
        text = clean_text(m["text"])
        if text:
            out.append({"time": m["ts"].strftime("%H:%M"), "who": "me" if m["who"] == ME else "them",
                        "text": text, "date": m["ts"].strftime("%Y-%m-%d")})
    return out


def windows(msgs):
    i, n = 0, len(msgs)
    while i < n:
        j, chars = i, 0
        while j < n and (j == i or (chars < CHUNK_CHARS and j - i < MAX_MSGS)):
            chars += len(msgs[j]["text"])
            j += 1
        yield msgs[i:j]
        if j >= n:
            break
        i = max(j - OVERLAP_MSGS, i + 1)


def main():
    msgs = []
    for p in sorted(glob.glob(os.path.join(SRC_DIR, "20*.md"))):
        msgs.extend(parse_file(p))
    msgs.sort(key=lambda m: m["ts"])

    chunks = []
    for s in to_sessions(msgs):
        sm = session_messages(s)
        for w in windows(sm):
            if sum(len(m["text"]) for m in w) < MIN_CHARS or len({m["who"] for m in w}) < 2:
                continue  # 太短、或只有一方在说话的片段跳过
            label = {"me": ME, "them": PERSON}
            chunks.append({
                "id": len(chunks),
                "date": w[0]["date"],
                "start": w[0]["time"],
                "end": w[-1]["time"],
                # text 用来做向量检索；messages 用来在聊天时拼进提示词
                "text": "\n".join(f"{label[m['who']]}: {m['text']}" for m in w),
                "messages": [{"who": m["who"], "time": m["time"], "text": m["text"]} for m in w],
            })

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lens = sorted(len(c["text"]) for c in chunks)
    print(json.dumps({
        "chunks": len(chunks),
        "chars_p50": lens[len(lens) // 2],
        "chars_max": lens[-1],
        "first_date": chunks[0]["date"],
        "last_date": chunks[-1]["date"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

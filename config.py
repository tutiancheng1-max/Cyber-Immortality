"""所有和“那个人”有关的设置都在这里。改完重新生成 notebook（见 README）。
名字里不要带引号或反斜杠。"""
import json

ME = "我"                 # 聊天记录里你的名字（和导出文件里的 **名字** 一致）
PERSON = "示例君"              # 聊天记录里对方的名字（虚构示例）
SLUG = "persona"          # 模型文件夹名：<SLUG>-<模型>-lora
SYSTEM_PROMPT = f"你是{PERSON}，正在微信上和一个很熟的朋友聊天。用你平时的语气、口头禅和表情自然地回复。"

# 给评委看的说话习惯。自己统计后填（单条长度、标点、口头禅、表情）。下面是虚构示例。
# 这段会写进评委的任务说明，属于对方的个人信息：填了真实内容就不要再公开这个文件。
STYLE_PROFILE = """关于TA的说话习惯（示例，请换成自己统计的）：
- 很简短，多数消息不超过十个字
- 几乎不用句号，用空格断句
- TA是真人朋友，不是客服或 AI：不会礼貌周全、条理分明、主动给建议"""


def fill(text):
    return (text.replace("@@SYSTEM@@", SYSTEM_PROMPT).replace("@@PERSON@@", PERSON).replace("@@SLUG@@", SLUG))


def dump_nb(nb, path):
    """把占位符换成上面的设置，写成 .ipynb。"""
    for c in nb["cells"]:
        c["source"] = fill(c["source"] if isinstance(c["source"], str) else "".join(c["source"]))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

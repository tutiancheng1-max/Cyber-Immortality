# 赛博永生

**中文** | [English](README.en.md)

> 你有没有一段回不去的过去？
> 有没有一个人，你早就不联系了，却还是会在某个晚上翻到很久以前的聊天记录？

那些“在干嘛”“到家了吗”“哈哈哈哈”，当时随手就发了。后来才发现，想再听 TA 用那种语气回你一句，已经没有机会了。

TA 可能是走散的朋友，是没说出口的喜欢，是再也不会亮起来的头像。

这个项目不能把人带回来，也不能替你补上那句没说的话。它只做一件小事：**让一个模型从你们的聊天记录里，学会 TA 说话的样子。** 你说今天好累，它会像 TA 那样接一句。

也许只是一句“咋了”。但你会愣一下。

---

要做到这一点，光语气像还不够，还得**接得上**：不答非所问，不自相矛盾，不编没发生过的事。这个仓库就是为此搭的一整套流程：清洗、微调、评委、DPO、打分器，再到聊天。

这里没有任何人的聊天记录，也没有训练好的模型。`raw_example/` 里的对话是虚构的。故事是你自己的，请在你自己的电脑和云盘里留着它。

## 开始之前，想先说几句

- **它不是 TA。** 它会说 TA 的口头禅，也会一本正经地编 TA 的近况。别把它的话当成 TA 的心意，也别拿它去冒充 TA。
- **别公开。** 数据、权重、打分文件、聊天日志都不要传出去；微调过的权重可能背出你们说过的原话。`.gitignore` 默认忽略了这些，提交前再看一眼；`config.py` 填了真实信息也不要提交。
- **评委会读到内容。** 打分的 agent 会看到聊天片段，内容会发给它背后的模型服务商。介意就换本地模型。
- **照顾好自己。** 如果聊完更难受，就先关掉，去找一个真的能回你消息的人。

## 它是怎么学会的

```
聊天记录 ─清洗→ SFT（QLoRA）─→ 每段出几条候选 ─评委排序→ DPO
                                    └─标“接不接得上”→ 打分器（小 LoRA）

聊天：模型出 8 条 → 去掉空的/复读/编造的 → 打分器在较长的一半里挑最高分
```

| 步骤 | 在哪 | 文件 |
|---|---|---|
| 1. 清洗数据、建记忆库 | 本地 | `clean_chats.py`、`build_memory.py` |
| 2. SFT | Colab | `train_colab.ipynb` |
| 3. 出候选 → 评委排序 → DPO | Colab + 本地 | `judge_dpo_colab.ipynb`、`judge_prep.py`、`judge_collect.py`、`judge_pairs.py` |
| 4. 标“接不接得上” | 本地 | `label_prep.py`、`real_pairs.py` |
| 5. 训打分器 | Colab + 本地 | `rerank_data.py`、`rerank_colab.ipynb`、`rerank_eval.py` |
| 6. 出 8 条再挑，离线比较 | Colab + 本地 | `bestof_colab.ipynb`、`bestof_pick.py` |
| 7. 聊天 | Colab | `chat_colab.ipynb` |
| 可选：多轮 RLAIF | Colab + 本地 | `rlaif_colab.ipynb`、`rlaif.py` |

脚本在 `scripts/`，notebook 在 `notebooks/`。

评委的用法：脚本把题目写成文件，agent 读题写答案，脚本检查格式并汇总。评委**只挑选和标注，不替对方写句子**（多轮 RLAIF 里会扮演“你”这一边）。说明在 `rlaif/BRIEF.md` 和 `rlaif/LABEL_BRIEF.md`，评分标准由 `judge_prep.py` 生成。

## 动手

1. 改 `config.py`：双方的名字、系统提示、给评委看的说话习惯。
2. 把聊天记录按 `raw_example/2025-01.md` 的格式放进 `raw/`，文件名 `20YY-MM.md`。怎么导出不在本仓库范围内。
3. 清洗和建记忆库（想先试跑，两条命令后面都加 `raw_example`）：

   ```bash
   python3 scripts/clean_chats.py
   ```

   ```bash
   python3 scripts/build_memory.py
   ```

4. 生成 notebook（改过 `config.py` 就要按顺序重新生成）：

   ```bash
   python3 scripts/make_train_nb.py notebooks/train_colab.ipynb
   ```

   ```bash
   python3 scripts/make_judge_nb.py notebooks/judge_dpo_colab.ipynb
   ```

   ```bash
   python3 scripts/make_rlaif_nb.py
   ```

   ```bash
   python3 scripts/make_rerank_nb.py
   ```

   ```bash
   python3 scripts/make_bestof_nb.py
   ```

   `make_train_nb.py` 会顺带生成 `chat_colab.ipynb`。
5. 把 `data/` 传到 Google Drive 的 `Chatbot/data/`，按上面的表在 Colab 运行。每个 notebook 开头有说明，也写了需要的显卡。

## 数据怎么处理

- 连发的消息合成一轮；隔 60 分钟切成新对话；长对话切块，每块从你的话开头
- 去掉撤回提示和对方的纯图片/表情消息，保留 `[捂脸]` 这类小表情
- loss 只算在对方的回复上

## 路上踩过的坑

- **Base 模型停不下来**：对话结束标记的输出向量没训练好，模型会在该停的地方吐乱码。这里把它指向预训练时学好的 `<|endoftext|>`。
- **DPO 容易学成“越短越好”**：差的候选常常更长。用 `LEN_RATIO` 限制好/差的长度比。
- **评委可能偏爱短回复**：所以先取较长的一半，再按打分器挑，避免都挑成一两个字。
- **盲评**：候选打乱、去掉来源；同一个评委看不到会泄露答案的上下文；不同轮的评委松紧不同，只在同一轮里比。
- **每次聊天从头开始**：旧对话里可能有模型自己编的内容，接上来会越编越远。候选大多不好时，会清空上下文重出一次。

## 它做不到的

- 打分器和评测用的是同一类评委，可能有共同的偏差
- 它说的“自己的事”可能是编的，不要当真
- Colab 路径按 `MyDrive/Chatbot` 写死；部分环节只支持 Qwen3-14B-Base
- 整理成开源版后没有在 Colab 完整重跑过

## 许可

[MIT](LICENSE)。模型权重和依赖库遵循各自的许可。

---

愿你想念的人，都好好的。

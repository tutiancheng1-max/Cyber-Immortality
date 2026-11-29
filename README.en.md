# Cyber Immortality · 赛博永生

[中文](README.md) | **English**

> Is there a past you can't go back to?
> Is there someone you haven't spoken to in years, whose old messages you still scroll back to on certain nights?

"What are you up to." "Home yet?" "Hahahaha." You sent them without thinking. Only later did you realize there would be no more chances to hear them answer you in that voice.

Maybe they were a friend you drifted away from. A love you never said out loud. A profile picture that will never light up again.

This project can't bring anyone back, and it can't say the thing you never said. It does one small thing: **it lets a model learn, from your chat history, how they used to talk.** You say you're tired today, and it answers the way they would.

Maybe it's only "what's wrong". But you'll stop for a second.

---

Sounding like them isn't enough. The reply also has to **connect**: no talking past you, no contradicting itself, no inventing things that never happened. This repo is the whole pipeline built for that: cleaning, fine-tuning, judging, DPO, a reply scorer, and finally the chat.

There is nobody's chat history in here, and no trained model. The conversations in `raw_example/` are fictional. The story is yours; please keep it on your own computer and your own cloud drive.

## A few things before you start

- **It is not them.** It will use their catchphrases, and it will make up news about their life with a straight face. Don't take its words as their feelings, and don't use it to impersonate them.
- **A chat history belongs to two people.** If you can ask, ask whether they're okay with it. If they're not, let it go.
- **Don't publish it.** Not the data, the weights, the scoring files or the chat logs; fine-tuned weights can recite what you two actually said. `.gitignore` skips these by default, but check again before you commit. Don't commit `config.py` once it holds real information.
- **The judge reads the content.** The scoring agent sees pieces of the chat, and they go to the provider behind that model. If that bothers you, use a local model.
- **Take care of yourself.** If it leaves you feeling worse, close it, and find someone who can really write back.

## How it learns

```
chat history -clean-> SFT (QLoRA) --> several candidates each -judge ranks-> DPO
                                          \-label "does it connect"-> scorer (small LoRA)

Chat: model writes 8 replies -> drop empty / repeated / made-up ones
      -> scorer picks the best among the longer half
```

| Step | Where | Files |
|---|---|---|
| 1. Clean the data, build the memory library | local | `clean_chats.py`, `build_memory.py` |
| 2. SFT | Colab | `train_colab.ipynb` |
| 3. Candidates → judge ranking → DPO | Colab + local | `judge_dpo_colab.ipynb`, `judge_prep.py`, `judge_collect.py`, `judge_pairs.py` |
| 4. Label "does it connect" | local | `label_prep.py`, `real_pairs.py` |
| 5. Train the scorer | Colab + local | `rerank_data.py`, `rerank_colab.ipynb`, `rerank_eval.py` |
| 6. Best of 8, compared offline | Colab + local | `bestof_colab.ipynb`, `bestof_pick.py` |
| 7. Chat | Colab | `chat_colab.ipynb` |
| Optional: multi-turn RLAIF | Colab + local | `rlaif_colab.ipynb`, `rlaif.py` |

Scripts are in `scripts/`, notebooks in `notebooks/`. The pipeline is built for Chinese chats: prompts, notebooks and most comments are in Chinese.

How judging works: scripts write questions to files, an agent reads them and writes answers, scripts check the format and collect them. The judge **only picks and labels; it never writes the other person's lines** (in multi-turn RLAIF it plays your side). The instructions are in `rlaif/BRIEF.md` and `rlaif/LABEL_BRIEF.md`; `judge_prep.py` generates the rubric.

## Getting started

1. Edit `config.py`: both names, the system prompt, and the speaking habits shown to the judge.
2. Put the chat history in `raw/` in the format of `raw_example/2025-01.md`, named `20YY-MM.md`. Exporting it is out of scope here.
3. Clean it and build the memory library (to try it out first, add `raw_example` to both commands):

   ```bash
   python3 scripts/clean_chats.py
   ```

   ```bash
   python3 scripts/build_memory.py
   ```

4. Generate the notebooks (in this order, again whenever `config.py` changes):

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

   `make_train_nb.py` also generates `chat_colab.ipynb`.
5. Upload `data/` to `Chatbot/data/` on Google Drive and run the notebooks on Colab in the order of the table. Each one starts with instructions, including the GPU it needs.

## How the data is processed

- Consecutive messages are merged into one turn; a 60-minute gap starts a new conversation; long conversations are split into chunks, each starting with your line
- Recall notices and the other person's image- or sticker-only messages are removed; small inline emotes such as `[捂脸]` are kept
- Loss is computed only on the other person's replies

## Pitfalls along the way

- **The Base model won't stop**: the output vector of the end-of-turn token isn't trained well, so the model emits junk where it should stop. Here it is pointed at `<|endoftext|>`, which pretraining learned well.
- **DPO easily learns "shorter is better"**: bad candidates are often longer. `LEN_RATIO` limits the length ratio between good and bad.
- **The judge may prefer short replies**: so the longer half is taken first and the scorer picks within it, to avoid ending up with one or two characters every time.
- **Blind judging**: candidates are shuffled and their source hidden; no judge sees a context that gives away an answer; judges differ in strictness between rounds, so only compare within a round.
- **Every chat starts fresh**: old chats may contain things the model made up, and continuing them drifts further. When most candidates are bad, the context is cleared and the reply is generated again.

## What it can't do

- The scorer and the evaluation use the same kind of judge, so they may share its biases
- What it says about "its own life" may be made up; don't take it as fact
- The Colab path `MyDrive/Chatbot` is hard-coded; some steps only support Qwen3-14B-Base
- The open-source version hasn't been rerun end to end on Colab

## License

[MIT](LICENSE). Model weights and dependencies keep their own licenses.

---

May the ones you miss be well.

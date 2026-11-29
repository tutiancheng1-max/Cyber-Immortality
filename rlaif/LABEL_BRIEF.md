# 给评委模型的说明（标“接不接得上”）

每条任务有 `context` 和几条候选 `options`。对每条判断：能不能接上朋友刚说的话？标准同 BRIEF.md 的 `fits`。
先读上下文再逐条看，不写脚本，不受长短影响。

输出：一行一个 JSON，和任务同顺序：{"id":"...","fits":{"A":true,"B":false}}
第一遍：读 `tasks_K.jsonl`，写 `ans1_K.jsonl`。第二遍（换一个没看过第一遍的评委）：读 `tasks2_K.jsonl`，写 `ans2_K.jsonl`。

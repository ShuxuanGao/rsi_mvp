# SIV-Bench Full 官方协议适配（Qwen2.5-Omni，不涉及 Hard）

本地目录：`D:\rsi_mvp\sivbench_full_eval\`。计划部署到 `/dataset-2089190307977498624/gaoshuxuan/sivbench_full_eval/`，需要手动复制，MCP 无法写入这块盘。旧脚本 `tools/run_siv_qwen25.py` 和历史结果 `qwen25_benchmarks/siv_full/` 都没有改动。

| 文件 | 作用 |
|---|---|
| `official_ref/` | 官方 `evaluate_sivbench.py`、`siv_bench.py`、`config.json` 原件（Fancy0423/SIV-Bench @3432cff3），附 SHA256SUMS |
| `tools/sivfull_official_verbatim.py` | 官方 `split_answer_string` / `parse_model_answers` / `is_correct` 逐字复制，由测试 T1 比对 |
| `tools/sivfull_protocol.py` | 协议常量、Figure 18 Prompt、按视频打包、manifest、`max_new_tokens` 计算 |
| `tools/build_manifest.py` | 冻结评测集：保留 TSV 全部 8,728 行并逐行打标记 |
| `tools/run_sivfull_qwen25.py` | 推理脚本：每个视频生成一次，按 GPU 分片，断点续跑，写错误日志 |
| `tools/launch_sivfull.sh` | 4 卡启动脚本，环境和检查与 `launch_intentbench_lora650.sh` 相同 |
| `tools/score_sivfull.py` | 官方评分加 level 修复；Base/SFT 在两者都完成的样本交集上比较 |
| `tests/test_offline.py` | 离线测试 |

## 协议（来源：OFF = 官方代码或论文，ADP = 我们的适配）
- OFF：origin 视频；16 帧均匀采样（视频不足 16 帧时取 ⌊n/2⌋×2 帧）；同一视频的题目打包成一个 prompt；Figure 18 视频模板加官方 `--- QUESTIONS --- / Qn: / options` 块；要求输出 `1. [选项原文]`。
- OFF：答案解析和判对规则逐字采用官方实现，打包输入时按 `Q\d+:`、`A\d+:` 或 `\d+.` 拆分答案。判对条件有两种：GT 选项原文出现在回答中，或者回答第一个单词的首字母对应 GT 字母。
- 修复：官方 `main()` 会跳过没有 `level` 字段的题，而官方 QA_src 中所有题都没有这个字段。修复方法是按 category 映射填入 SSU/SSR/SDP，判对逻辑不变。题表从 TSV 生成，不用官方 `QA_src.json`。原因是 QA_src 有 698 个重复的 `video_path` 条目，后出现的会覆盖前面的；而且只有 409/1,144 个视频的题目顺序与 TSV 一致，直接用会让 `Qn` 对错题。
- ADP：不输入音频，与此前 SIV 实验一致；`max_pixels` 200704；Qwen2.5-Omni 默认 system prompt；greedy 解码；EOS [151643, 151645]，PAD 151643；模型加载、Segmented Vision SDPA、bf16 都沿用 `qwen25_benchmark_common`。
- ADP：`max_new_tokens` 按视频计算，公式为 48 + Σ(该题最长选项的 token 数 + 8)，上限 4096。按 token 数估算，最大约 1000，平均约 220。每条记录都标注 `hit_max_new_tokens`。

## 分母
TSV 共 8,728 题。其中 93 个视频缺失，涉及 481 题，在 manifest 中保留并标记 `missing_video`。**可评测 8,247 题 / 1,051 个视频**。可评测题中另有以下标记，全部保留并计入主结果，同时单独统计：
- `gt_letter_not_in_options`：8 题
- `truncated_options`：10 题
- `duplicate_question_in_video`：621 题。官方解析按题目文本把答案对回原题，所以同一视频内重复的题目会拿到后一道题的答案。这是官方行为，我们没有改。

评分时报告三种准确率：
- `official_acc`：与官方脚本一致，解析失败的题不计入分母。
- `strict_acc`：解析失败按答错计算，分母是 Base 和 SFT 都完成的视频交集上的全部题目。
- `corrected`（Corrected Accuracy）：仍用官方的 `split_answer_string` 和 `is_correct`，但答案按视频内题号（Q1→第 1 题）对回唯一的 `question_id`，不再按题目文本匹配，从而消除重复题互相覆盖的问题。同样给出 official 和 strict 两种分母。官方口径保持不变，两者并列报告。

两种都按 Overall、SSU/SSR/SDP 三个维度、10 个子任务分别报告，另附一份去掉标记题后的结果作为诊断。两个 run 的 manifest 或协议设置不一致时，评分脚本拒绝比较。

## 离线测试结果（全部通过）
- T1：官方函数逐字一致。
- T3：8,728 / 8,247 / 481 / 8 的计数都正确，manifest 可以复现。
- T5：模拟答案测试：
  - 模型输出 GT 选项原文时得分 99.98%，只有 2 道 GT 本身有问题的题判错。
  - 输出 GT 字母时得分 95.85%，342 道错题全部是同一视频内的重复题；非重复题为 100%。
  - 全部输出错误选项时得分 0.23%。
- T6：确认官方脚本原样运行会跳过全部题。
- T7：Base 和 SFT 在同一个交集上评分（8,219 = 8,219）；manifest 不一致时拒绝比较。

## 离线测试补充（T8，全部通过）
| 合成答案 | Official | Corrected |
|---|---|---|
| 正确选项原文 | 99.98%（8245/8247） | 100%（8247/8247） |
| 正确字母 | 95.85%（7905/8247，342 道错题全是视频内重复题） | 100%（8247/8247） |
| 错误选项 | 0.23%（19/8247） | 0.00%（0/8247） |
另外验证了：重复题按位置独立判分；单题视频输出不带编号时与官方行为一致；Base 和 SFT 的 Corrected 分母相同；加入 Corrected 后 Official 数值不变。

## 部署与运行
见 `DEPLOY_zh.md`。

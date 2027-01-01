# SIV-Bench-Hard 评测（官方 200 题版，与 Full Benchmark 分开）

服务器目录：`/store/gaoshuxuan/sivbench_hard_eval/`，新建目录，没有覆盖任何已有文件。
- `tools/`：脚本（已上传，语法自检通过）
- `transfer/`：需要手工放入官方 repo 快照和 `videos.zip`
- `official/`：由 `install_official.py` 生成；目标目录已存在时拒绝覆盖
- `results/<tag>/`、`logs/`

## 官方来源
kfq20/sivbench-hard @ `97d2a4fc`（2026-09-01）。17 个文件已在本机逐个通过 git blob SHA1 校验。Release v1.0.0-hard 中的 `videos.zip`：1,081,190,626 B，sha256 `1a0ae93c…`。

## 数据核验结论
- `questions.json`、`human_gt.json`、`hard_mapping.csv` 三个文件的 id 都是 0–199，视频都对应 `video_000…199.mp4`，三者一致。每题 5 个选项。`questions.json` 同时有中英文两套题目和选项。
- 两份 GT 不一致：`human_gt.json` 与 `hard_mapping.csv` 的 `correct_answer_index` 只在 119/200 题上一致。官方 `evaluate_accuracy.py` 用的是 `human_gt.json`，用它能复现论文数字：Gemini-3-Pro 45.50%、GPT-5.1 39.00%（Table 4）。按 `hard_mapping` 计算是 48.0% 和 33.0%，对不上论文。因此 **GT 以 `human_gt.json` 为准**，`hard_mapping` 只作为来源记录。
- 服务器上**原本没有** Hard 数据。
- 视频映射：`hard_mapping` 的源路径中，有 172/200 个在 Full 的 origin 目录下能找到同名文件，但只有 10 个子目录层级完全一致。199 道题的题面能在 Full TSV 中找到，但 TSV 的 `video_path` 与 Hard 的来源**全部对不上**（0/199）。这正是 README 警告的问题。**Hard 只能用 Release 中的视频**，不能从 Full 目录取视频。
- 官方结果文件中的题面全是英文（question_en），所以推理用 `question_en/options_en`（`lang=en`）。官方脚本按字面读取的是中文字段，与他们公开的结果不一致，这一点作为已知差异记录。

## 官方逻辑的复用
- Prompt：逐字复制 `test_others.py` 的模板，离线比对与官方模板完全一致。
- 解析：逐字复制 `parse_model_output` 和“字母转序号”的规则。在两份官方结果上重新解析原始回答，结果与官方记录 200/200 一致。
- Accuracy：使用 `human_gt.json`，计算方式与 `evaluate_accuracy.py` 相同，并且直接调用官方原脚本交叉验证（我们的脚本写出的结果文件被官方脚本读取后，得到相同的 45.50%）。
- LLM Judge：`judge_sivhard.py` 加载官方的 `evaluate_reasoning.py` 模块，prompt 和打分逻辑不改。官方脚本缺少 `questions_en.json`，wrapper 从 `questions.json` 和 `human_gt.json` 生成它。默认只做 dry-run，构建出 199 条 judge 输入，与官方 judge 结果的条数一致。只有加 `--run` 并设置环境变量中的 key 才会调用 API。**本阶段没有调用**。

## 推理（Qwen3-Omni，复用 IntentBench 的推理框架）
- 模型加载、`process_mm_info`、fps=2、`use_audio_in_video=True`、greedy、`cap_pixels_per_frame`、ffmpeg/decord 都与 `run_intentbench_full.py` 一致。
- 每题一行写入 `raw_predictions.jsonl`（fsync）；异常写入 `errors.jsonl`；按 `question_id` 断点续跑。`run_config.json` 记录配置，续跑时配置不同会拒绝运行。最终输出官方格式的 `<tag>_results.json`。
- `max_new_tokens=256`（需要输出解释，IntentBench 只用了 16）。每条记录 `hit_max_new_tokens`，用于检查截断。
- Base 和 SFT 只有 `--model` 和 `--tag` 不同，配置固定为 `omni_av_fps2`。

## 离线测试（都没有使用 GPU 或模型）
T1 官方脚本复现论文数字；T2 我们的评分脚本结果相同；T3 Prompt 和解析与官方一致；T4 推理 dry-run 构建了 200 条输入；T5 judge dry-run 构建了 199 条输入；T6 用官方 raw_response 跑通“写结果、续跑、官方脚本评分”全流程，得到 45.50%；服务器端语法自检通过。

## 启动前还差的步骤
1. 把 `transfer/` 下的 3 个 repo 文件和 `videos.zip` 放到服务器的 `transfer/`，然后执行 `python3 tools/install_official.py`。它会校验 tar、17 个 blob、zip 和 200 个视频的 sha256，并生成 `logs/video_verification.json`。
2. `bash tools/launch_sivhard.sh qwen3omni_base <base 路径>`，然后 `... qwen3omni_sft <sft 路径>`。

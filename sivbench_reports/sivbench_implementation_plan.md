# SIV-Bench 评测实现方案（Qwen2.5-Omni，2026-11-28）

本阶段只做设计，不运行推理，不占用 GPU。

## 0. 前提与阻塞项
- 可评测数据只有公开的 8,728 题版本（v1 数据，HF commit 79dda11c）。其中本地有视频的是 **8,247 题 / 1,051 个视频**，481 题因上游缺视频无法评测。
- **5,455 题的 ACL 版本无法评测**，因为题表没有公开。因此我们的分数**不能与 ACL 版 Table 2 直接比较**。与 v1 Table 2 比较时，也要注明我们少了 481 题。
- 无法访问 /store/wormlk/datasets/BENCHMARK/ 和 /dataset-2089190307977498624/gaoshuxuan/：MCP 只允许访问 /store/gaoshuxuan。三份报告目前只保存在本机 `D:\rsi_mvp\sivbench_reports\`，没有写入服务器。
- 关于 “EOS [151643,151645] / PAD 151643”：/store/gaoshuxuan/tools 下的现有脚本没有显式设置这两个参数，用的是 `generation_config.json` 中的空默认值。正在运行的 IntentBench 用的那版代码，很可能在我无法访问的目录中。正式启动前，需要确认使用的是哪一版。

## 1. 三类实现的区分
| 类别 | 内容 |
|---|---|
| **官方实现** | GH-F：VLMEvalKit fork、`siv_bench.py`、`evaluate_sivbench.py`。按原样运行有效题数为 0（`level` 问题），只用作规则参考 |
| **根据官方重建（R）** | 输入 origin 视频，均匀采样 16 帧；Prompt 用 Figure 18 视频模板；输出选项原文；判对规则用修正后的官方规则（见 §3）；报告 SSU/SSR/SDP/Overall 和 10 个子任务 |
| **Qwen2.5-Omni 适配参数（A）** | Thinker 加载方式；Segmented Vision SDPA；bf16；greedy；EOS/PAD；`max_pixels`；是否输入音频；帧数；单题还是打包；`max_new_tokens` |

## 2. 推荐的评测配置
| 配置 | 用途 | 视频 | 帧数 | max_pixels | 音频 | Prompt |
|---|---|---|---|---|---|---|
| **R16-origin（主结果）** | 与论文的口径最接近 | origin | 16，均匀采样 | 200704（448²，沿用 IntentBench） | 关 | Figure 18 视频模板改成单题版本 |
| A64-origin-audio | 发挥 Omni 的能力 | origin | 64 | 200704 | 开（use_audio_in_video） | 同上 |
| 字幕消融（可选） | 复现 Table 3 的方向 | w_sub / wo_sub | 16 | 同上 | 关 | 同上 |

- 单题还是打包：官方代码把同一视频的所有题目打包。我建议**单题输入**，避免多题回答的解析问题和串题，同一视频的视频特征做缓存复用（现有 `run_siv_qwen25.py` 已经这样做）。这属于适配，要在结果中注明。
- 旧结果：11-12 那次 `siv_full`（64 帧、无音频、只输出字母的 Prompt，58.59%）属于内部适配口径，不应称为官方口径。

## 3. 评分规则（重建版）
1. 先用严格规则抽字母：`^\s*\(?([A-N])[.)\:]` 或 `Answer: X`。
2. 抽不到字母时，做选项原文匹配：先做规范化（小写、去标点），再判断是否完全相等或互为子串；有多个选项命中时取最长的那个。
3. 如有必要，再用 `difflib` 做文本相似度匹配，阈值预先固定为 0.8（对应论文中 “text similarity” 的描述）。
4. **不使用**官方的“首单词首字母”规则作为主规则。用这个规则另算一份 `official_rule_acc` 作参考。
5. 剔除的题：8 道 GT 字母不在选项中的题；约 28 道选项截断的题要单独统计。分别报告“全部可评测题”和“剔除异常后”的结果。
6. Overall 同时给出按题目数的微平均和三个维度的平均。

## 4. 复用 IntentBench 基础设施
- 直接复用：`qwen25_benchmark_common.py`（模型加载、Segmented SDPA、`process_video`、`generate_text`）；`run_intentbench_qwen25_parallel.py` 的分片方式（`index % num_shards`，每张卡一个进程，launcher 检查 GPU 空闲显存，输出目录已存在则拒绝运行）；JSONL 逐行写入并 fsync；断点续跑；errors.jsonl；ffmpeg 转码兜底。
- 需要新写的部分（不修改现有脚本，另建新文件）：
  - `run_sivbench_qwen25_parallel.py`：单题 Prompt、`--video-variant {origin,w_sub,wo_sub}`、`--audio`、按 `video_path` 分片（让同一视频落在同一个分片，便于缓存）。
  - `score_sivbench.py`：离线评分，只读取原始预测 JSONL，同时输出重建版规则和官方规则的分数。
  - 显式传入 `eos_token_id=[151643,151645]` 和 `pad_token_id=151643`，并写入 summary。
- `max_new_tokens`：要求输出选项原文时设为 64（旧脚本是 8，只够输出字母）。
- 每条预测记录 `question_id`、`video_path`、`variant`、`nframes`、`max_pixels`、`audio`、`raw_output`、`parsed_letter`、`match_method`、`category`、`level`。

## 5. 正式评测前的步骤
1. 确认第 6 节的待决问题。
2. 在 /store/gaoshuxuan 或获授权的目录中新建脚本。在 CPU 上用已有的 `siv_full` 原始输出验证评分脚本（不跑模型）。
3. IntentBench 结束后，先跑 20 题 smoke 测试，再跑全量。

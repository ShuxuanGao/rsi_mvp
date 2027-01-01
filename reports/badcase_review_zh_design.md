# Bad Case 中文辅助人工归因审核：资源审计与平台设计（2026-11-28）

本轮只做离线审计和抽样，没有调用 API，没有安装软件包，没有改动历史产物。新产物只有 `outputs/badcase_review_zh_v1/sample_30.jsonl`。

## 1. 资源审计

| 资源 | 现状 |
|---|---|
| Teacher 归因 | `outputs/teacher_diagnosis_neon_v1/attribution_results.jsonl`，318 条，全部 `student_error_candidate`，模型是 gemini-4-neon（网关已下线，无法用同一 Teacher 重跑）。字段：`primary_category`、`secondary_categories`、`fine_grained_capabilities`、`evidence_refs`、`student_error_hypothesis`、`confidence`、`human_verification_items`（带起止秒）。主类分布：option_shortcut 117、social_reasoning 69、audio_understanding 66、event_tracking 35、visual_perception 22、unknown 9 |
| 配套记录 | 同目录下 `blind_answers.jsonl`（Teacher 看视频的盲答，带时间戳证据和引用的台词）、`text_only_answers.jsonl`、`triage_results.jsonl`（GT、Student 预测、`language_shortcut_risk`），按 `case_id` 关联 |
| 题目 | `D:/dataset/IntentBench/qa.json` 的 `qid` 与 `question_id` 全部能对上。SocialIQ 题的 `solution` 只有 `<answer>X</answer>`，没有解释 |
| 视频 | 318 条对应 182 个视频，本地都在，约 60 s/个，带 AAC 音轨（抽查 40/40） |
| 字幕 | **没有。** 182 个视频都没有字幕流，本地也没有 srt/vtt 或转录文件。Teacher 盲答的证据里有零散的台词引文，可以用来核对 ASR，但不能代替完整字幕。Social-IQ 2.0 官方是否发布了与 trimmed 视频对齐的转录，本轮没有核实 |
| ASR 与翻译环境 | 没有 GPU（`torch 2.7.1+cpu`）。CPU 16 核，内存 17 GB，D 盘剩余 279 GB，ffmpeg 可用。本地没有 whisper，但 `faster-whisper` 能通过 127.0.0.1:7890 代理下载，HF 也能访问。本地 Qwen2.5-0.5B 太弱，翻译质量不够；Qwen3-Omni-30B 在 17 GB 内存的 CPU 上跑不起来 |
| 可复用的网站 | `tools/reference_review_server.js` 与 client：Node、白名单视频 Range 播放、先答后揭示（`/api/reveal`）、追加写 JSONL；已有 IntentBench 题目展示。MIntRec 站（`pilot_review/site/server.py`）只依赖 Python 标准库，有逐句台词高亮和 JSONL/CSV 导出 |
| 正在运行的进程 | 只有 lab-server MCP 和一个短命令，没有看到 IntentBench 评测进程。新站使用独立端口 8773，不读写评测目录 |

## 2. 30 条分层抽样（已完成，零成本）

- **配额：** option_shortcut 6、social_reasoning 6、audio_understanding 6、event_tracking 6、visual_perception 5、unknown 1。
- **规则：** 排除已在 reference_review_v1 中出现过的 7 条；每个视频只取 1 条；在每个主类内尽量分散题型、心智维度、Teacher 置信度和文本捷径风险。随机种子 20261128。
- **结果：** 30 条来自 30 个不同视频，共约 29 分钟。
  - 题型：how 9、why 9、what 7、other 3、when 2。
  - 心智维度：emotion 8、intention 6、belief 5、knowledge 3、social_goal 2。
  - Teacher 置信度：medium 23、low 4、high 3。
  - 文本捷径风险：True 17、False 13。
  - 次类含 audio 的有 14 条。

## 3. 字幕与翻译方案

**ASR（本地 CPU，免费）**
- 安装 `faster-whisper` 和 `ctranslate2`（CPU wheel），模型用 `medium.en`（int8），开启词级时间戳和 VAD，输出 srt 和 json。
- 30 段约 29 分钟音频，估计 CPU 耗时 15–30 分钟（未实测）。如果太慢，降级到 `small.en`。
- 先在 1 个视频上试跑，与 Teacher 盲答中的台词引文对照，抽查准确率。
- 说话人分离不做，人工在页面上看画面判断。原音视频不动，字幕另存。

**翻译**：题目、选项、Teacher 归因和字幕，共约 7 万字符。三个选项：

| 选项 | 费用 | 说明 |
|---|---|---|
| A. gemini-3.8-flash 纯文本调用（推荐） | 约 $0.2 list，上限 $1 | 每条一次调用，固定术语表，输出 JSON。保留英文原文 |
| B. 由我在本会话中逐条翻译 | 不产生网关费用 | 速度慢、上下文开销大，适合不想动 API 时使用 |
| C. 本地小模型 | 0 | 质量不够，不推荐 |

如果再加上 Teacher 盲答证据（约 7.6 万字符），A 方案的费用约翻倍，仍低于 $0.5 list。

**术语表**示例：surface reading 译作"字面读法"，option shortcut 译作"选项捷径"。中文译文统一标 `machine_translated`，页面上英文原文始终可见，翻译问题单独记录。

## 4. 平台设计

- **形态**：新建 `tools/badcase_review_zh_server.js` 和对应的 client 与 html，从 reference_review 复制改写，不修改原文件。数据放在 `outputs/badcase_review_zh_v1/review_data.json`，审核结果放在 `human_review.jsonl`（追加写，同一条以最后一次保存为准），端口 8773。
- **分阶段揭示，由服务端控制**：某一阶段的答案保存之后，`/api/reveal?stage=n+1` 才返回下一阶段的内容。已提交阶段的字段不能再改，但可以追加备注。

| 阶段 | 展示内容 | 人工填写 |
|---|---|---|
| 1 | 视频；英中字幕，跟随播放高亮，点击可跳转；题目和选项（双语） | 自己的答案，或"无法判断"及原因；置信度；关键证据时间点（可多个，点击即可记录当前时刻）；所用模态 |
| 2 | GT | 题目是否可答；GT 是否合理（合理 / 另有可辩护选项 / 无正确选项）；标签问题备注 |
| 3 | Student 答案 | 候选错因，可多选，类别与 Teacher 一致，另有"Benchmark 缺陷"和"其他"；说明 |
| 4 | Teacher 归因（双语）及其需人工核验的条目（带时间段，可点击跳转） | 归因合理性（合理 / 部分合理 / 不合理 / 无法判断）；证据是否充分；对每条需核验条目判"成立 / 不成立 / 看不清"；竞争性解释；建议的 Student 干预实验（去音频、只给选项、换选项等，可多选并加备注） |

- **全局字段**：翻译问题（位置和说明）、自由文本备注、用时、审核者 ID。
- **导出**：`/api/export.jsonl`。每条带 `evaluation_only=true`、`training_eligible=false`，`teacher_status` 保留为 `teacher_hypothesis`。人工认可的归因记为 `human_plausible`，不写成 `confirmed`，因为它仍不等于已证实的 Student 失败机制。服务端拒绝写入 `training_eligible=true` 或 `confirmed=true`。

## 5. 执行顺序与费用

| 步骤 | 费用 | 需要你确认 |
|---|---|---|
| 1. 安装 faster-whisper（CPU），单视频试跑并对照 Teacher 引文 | 0 | 是：需要安装软件包 |
| 2. 30 段 ASR | 0（CPU 15–30 分钟，估计） | — |
| 3. 翻译（A 或 B） | A 约 $0.2 list，上限 $1；B 无网关费用 | 是：需要选 A 还是 B |
| 4. 构建数据包和网站，自测 4 个阶段的揭示与导出 | 0 | — |

待核实：Social-IQ 2.0 官方转录能否与 trimmed 视频对齐。如果能，就可以替代第 1–2 步。

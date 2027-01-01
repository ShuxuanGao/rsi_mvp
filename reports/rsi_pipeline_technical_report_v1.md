# 多模态社会心智 RSI 数据生产与训练闭环 技术报告 v1

日期：2026-12-01
范围：2026-11-16 至 2026-11-30 实际执行的全部数据生产工作
性质：只读复盘。本报告没有修改任何代码、配置、数据或 Prompt，没有调用付费 API，没有启动 GPU，没有干预任何运行中的任务。

**证据标记约定**

- **[核实]**：本报告从仓库内产物重新读取或重新计算得到的数字，附文件路径。
- **[报告值]**：来自此前的报告或日志，本次未重新计算。
- **[未核实]**：本地无法确认，明确标注，不做推断。
- 所有数量按"对话数 / 视频数 / QA 数"分层记录，不混用。

---

## 1. Executive Summary

**做成了什么。** 我们用 MIntRec2.0（情景喜剧对话）跑通了一条完整的多模态社会心智 QA 数据生产链：规则粗筛 → 纯文本标注 → 证据卡 → 定向出题 → 六项自动核验 → 有限修复 → 导出 RLVR 数据。最终交付 **117 道自动质检通过的 4 选 1 题目，来自 106 段对话 / 106 个拼接视频，共 153.18 MB**，导出文件为 `outputs/tqa_v2/export/rlvr_train.jsonl`，并已打包为 `outputs/tqa_v2/rsi_rl_upload/`（data 1.9 MB + videos 106 个 mp4）。

**没做成什么。** 这批数据的 `training_eligible` 全部为 `false`，`human_spot_check` 全部为 `not_done`，`split` 全部为 `rl_train`（没有验证/测试划分）。没有人工审核完成记录，没有服务器端上传的证据，没有开始任何训练，也没有任何训练后复评数据。**数据交付 ≠ 模型训练完成，更 ≠ 能力提升。**

**最大的科学风险。** 进入 V2 判定的 251 道题中，**98 道**最终因"只给题干和选项"（Q-only）文本盲测可猜中而被硬淘汰——这是所有淘汰原因中最大的一项，是第二名（能力不符 51 道）的近两倍。保留下来的 117 道里，仍有 **43 道**（`valid_standard`）至少有一次中/高置信度的纯文本盲测答对；真正一次都没被猜中的只有 **74 道**（`valid_strict`）。这是整条 pipeline 的核心瓶颈，也是 RL 训练最容易学到的捷径。

**成本。** V2 生产（history 重写 + 2 个批次）本地账本 list $26.62，网关实际扣费 $11.59，折合每道有效题 **$0.228 list / $0.099 actual**。全项目 Gemini 侧累计（截至 2026-11-30 12:33 UTC 网关快照）：**6,128 次 flash 请求 $15.62 actual / $62.50 list；2,001 次 neon 请求 $40.42 actual / $161.67 list**，两项合计 $56.04 actual。注意该 key 与 Claude 等其他模型的流量共享，$229.70 的剩余额度不能全部计为本项目预算。

**一句话结论。** 这是一条**半自动、人在回路、Teacher 驱动的离线数据流水线**，不是 RSI。闭环的前半段（评测 → 诊断 → 定向构造 → 复核）有真实实现与真实产物；后半段（训练 → 复评 → 反馈到生成策略）完全缺失，且"诊断 → 生成"的映射在代码层面尚不存在。

---

## 2. Project Motivation

目标能力是**多模态社会心智**：模型能否从一段带声音的真人对话里，读出人物的意图、信念、知识状态、情绪和社会目标，以及这些状态如何随对话推进而变化。

现有 benchmark 的评测结果暴露了两类系统性问题：

1. **模型没看视频也能答对。** 790 条 IntentBench SocialIQ 错题上，Teacher 只看题干与选项（text-only）时与标准答案的一致率是 **410/790 = 51.9%**（4 选 1，随机基线 25%）；在 318 条被判为"Student 自身错误"的样本中，这一比例是 **209/318 = 65.7%**（`outputs/teacher_diagnosis_neon_v1/summary_statistics.json`）。[核实]
2. **benchmark 本身有质量问题。** 同一份 790 条的 triage 中，`gt_ambiguous` 184 条（23.3%）、`teacher_gt_disagree` 131 条（16.6%）、`benchmark_defect_suspected` 109 条（13.8%）、`evidence_insufficient` 43 条（5.4%）。[核实]

所以单纯"多刷 benchmark"无法指导数据构造：错误里混着模型缺陷和题目缺陷。项目的核心假设是：

> 如果能把"模型错在哪"诊断清楚，再按诊断定向合成**必须看视频才能答对**的社会心智题，训练后应该能带来通用能力的提升；而新的错误又能反馈回生成策略，形成 RSI 循环。

本报告复盘的就是这条假设目前被执行到了哪一步。

---

## 3. Overall RSI Architecture

### 3.1 设计意图 vs 实际执行

```
 ┌─────────────┐   ┌──────────────┐   ┌───────────────┐   ┌──────────────┐
 │ 1 评测/发现 │──▶│ 2 错误归因   │──▶│ 3 定向数据构造 │──▶│ 4 训练       │
 │ benchmark   │   │ diagnosis    │   │ retrieval+QA  │   │ GRPO/GSPO    │
 └─────────────┘   └──────────────┘   └───────────────┘   └──────────────┘
        ▲                  │                   │                  │
        │                  ▼                   ▼                  ▼
        │           ┌──────────────┐   ┌───────────────┐   ┌──────────────┐
        └───────────│ 5 失败反馈    │◀──│ 质检/修复     │◀──│ 5 重新评测    │
                    │ (设计，未实现)│   │ (已实现)      │   │ (未实现)      │
                    └──────────────┘   └───────────────┘   └──────────────┘
```

实际执行状态：

| 环节 | 状态 | 依据 |
|---|---|---|
| 1 评测与错误发现 | **已实现并运行** | 790 条 IntentBench 错题；MuMA Batch 1（30 视频 → 6 题） |
| 2 错误归因 | **已实现并运行，产物未经人工确认** | `outputs/teacher_diagnosis_neon_v1/`，318 条 `confirmed=false` |
| 3 定向数据构造 | **已实现并运行** | `outputs/tqa_v2/`，117 道有效题 |
| 3' 诊断 → 生成的映射 | **仅有设计，代码中不存在** | 见 §5.4 |
| 4 训练 | **未开始** | 无训练日志、无 checkpoint；GPU 服务器 SSH 超时（见 §11.7） |
| 5 训练后复评 | **未开始** | 无任何 post-training 评测产物 |
| 5' 失败回流到生成策略 | **仅有设计** | `reports/rsi_rl_training_plan_v1.md` §5 的 L1–L4 全部标注"设想" |

### 3.2 三个独立的数据支线

复盘时容易混淆的是：仓库里其实有**三条互不相同的生产支线**，只有第三条进入了最终交付。

| 支线 | 数据源 | 时间 | 产物 | 结局 |
|---|---|---|---|---|
| A. MuMA 无声视频 | MuMA-ToM training_set（973 视频，无音轨） | 11-16 ~ 11-20 | `outputs/rsi_v1_batch1/`：6 道题，自动通过 2 | **停止扩量**。题目退化为"下一步动作预测"，无法覆盖社会心智 |
| B. K5 机制检索 | MIntRec2.0 | 11-23 ~ 11-24 | `outputs/local_k5_v1/`：22 段核验，strong 匹配 0 | **停止**。情景喜剧的反讽多为敌意性，与目标机制不符 |
| C. TQA 定向检索出题 | MIntRec2.0 train | 11-28 ~ 11-30 | `outputs/tqa_pilot_v1/` → `tqa_scale_v1/` → `tqa_v2/`：**117 道有效题** | **当前交付物** |

支线 A 的失败是本项目最有价值的一次负结果，它直接导致数据源从 MuMA 换成 MIntRec2.0（见 §6.1）。

---

## 4. Evaluation and Failure Discovery

### 4.1 使用的模型与版本

| 角色 | 模型 | 用途 | 依据 |
|---|---|---|---|
| Teacher（生成 / 核验） | `gemini-3.8-flash`（V2 请求中标记为 `gemini-3.8-flash-n`） | TQA 全流程 | `outputs/tqa_v2/batch_01/requests.jsonl` 中 953/953 条 model 字段 [核实] |
| Teacher（诊断） | `gemini-4-neon` | 790 条 Bad Case 归因 | `outputs/teacher_diagnosis_neon_v1/summary_statistics.json` 中 `model_versions_returned: {"gemini-4-neon": 1898}` [核实] |
| Student（被诊断对象） | Qwen3-Omni-30B-A3B（仅 Thinker） | 产出 790 条错题 | `outputs/intentbench_defects_v2/diagnosis_records.jsonl` 的 provenance 指向外部运行记录 [核实] |
| Student（目标训练模型） | Qwen3-Omni-30B-A3B-Instruct | RL 训练与复评 | `reports/rsi_rl_training_plan_v1.md` §0 [报告值] |

注意 `gemini-3.8-flash-n` 与 `gemini-3.8-flash` 的差异只在请求字符串后缀，网关按同一模型计价（`stats.json` 中 `gateway_flash` 的计费增量与本地 token 账本吻合）。[核实]

### 4.2 各评测集的实际使用情况

| 数据集 | 本地规模 | 实际用途 | 是否参与了训练数据构造 |
|---|---|---|---|
| IntentBench | 633 视频 / 2,689 题，其中 SocialIQ 2,356、EMER 133、MDPE 200 | **错误发现 + 泄漏比对**。790 条错题全部来自 SocialIQ | **禁止**。仅用于指纹与 6-gram 泄漏检查 |
| MuMA-ToM | 训练集 973 视频；评测集 225 视频 / 900 题 | 训练候选（支线 A）与题目构造参照（`reports/muma_tom_qa_construction_analysis.md`） | 曾用于支线 A，已停止 |
| MIntRec2.0 | 15,040 话语 / 1,245 对话；train 9,989 / 871 对话 | **唯一训练数据源** | 是 |
| SIV-Bench | 公开 TSV 8,728 题 / 2,792 视频；93 视频缺失（481 题），可评测 8,247 题 / 1,051 视频 | **仅协议适配，未运行** | 否 |

### 4.3 Base / SFT 评测结果：无法核实

这是本次复盘**必须明确标注的缺失项**。

- 本地存在 790 条错题记录，但它们是**从外部运行导出的 `wrong` 子集**：`outputs/intentbench_defects_v2/diagnosis_records.jsonl` 的 `provenance.source_file` 为 `C:\Users\86150\RSI-gemini\data\stage2_transfer\bad_cases.jsonl`，并且该目录的 `capability_profile.json` 明确写着 `denominator_note: "Bad cases only; counts are not capability accuracy or failure rates."`
- 仓库内**没有** Base 或 SFT 模型在 IntentBench / SIV-Bench / MuMA 上的完整评测结果文件。`reports/benchmark_reference_v1.md` 也明确写："错误导出不能用于估计 Student 全量准确率"。
- SIV-Bench 侧只有协议适配代码与离线测试（`sivbench_full_eval/README_zh.md` 记录 T1/T3/T5 离线测试通过），**没有任何本地评测结果数字**。

因此：**Base / SFT 的准确率本报告不予给出**。任何"提升了多少"的说法目前都没有基线支撑。`reports/rlvr_qa_scaleup_plan_v1.md` 已把"重跑 IntentBench 全量基线以获得答对的对照题"列为已知阻塞项。

### 4.4 Bad Case 的筛选方法与"错误"的定义

**筛选链**（[核实]，依据 `outputs/intentbench_defects_v2/`）：

1. Student 在 IntentBench SocialIQ 子集上作答，输出选项字母。
2. 与标准答案比对，保留 `status = wrong` 的样本：**790 条**。
3. 按 `(video_sha256, question, options)` 去重：**重复 0 条**（`ingestion_audit.json` 的 `rejected: []`，`input_count = imported_count = 790`）。
4. 视频完整性检查：272 个唯一视频，`missing_video_files: []`，`hash_mismatch_files: []`。
5. 每条记录打 `evaluation_only: true`、`training_eligible: false`。

**"错误"的定义在实际执行中被拆成两层**，这一点很关键：

| 层 | 定义 | 判定方式 | 结果 |
|---|---|---|---|
| 行为层 | Student 输出的字母 ≠ 标准答案字母 | 字符串比对 | 790 条，无歧义 |
| 认知层 | 这次错误是否**真的是模型的缺陷** | Teacher 看视频独立盲答 + 与 GT/Student 三方比对 | 只有 318/790 = 40.3% 被判为 `student_error_candidate` |

### 4.5 如何区分"模型能力缺陷"与"数据集本身问题"

这是本项目方法论上最扎实的一段。判定协议（`outputs/teacher_diagnosis_neon_v1/`，[核实]）：

| 阶段 | 输入 | 判定 |
|---|---|---|
| blind | 视频 + 题干 + 选项（**无 GT、无 Student 输出**） | Teacher 独立作答，给出证据时间戳、模态、置信度 |
| textonly | 题干 + 选项（无视频） | 检测格式/语言捷径 |
| attribute | blind 结果 + GT + Student 选择（无视频） | 只对候选样本执行 |
| triage (v3) | 三方答案比对 | 六类裁决 |

**triage 六类裁决与计数**（790 条）：

| 裁决 | 含义 | 数量 | 占比 |
|---|---|---:|---:|
| `student_error_candidate` | Teacher 盲答正确、Student 错 → 模型缺陷候选 | 318 | 40.3% |
| `gt_ambiguous` | 多个选项都可辩护 | 184 | 23.3% |
| `teacher_gt_disagree` | Teacher 盲答与 GT 不一致但 GT 本身可辩护 | 131 | 16.6% |
| `benchmark_defect_suspected` | 题目/答案本身有问题 | 109 | 13.8% |
| `evidence_insufficient` | 视频不足以判定 | 43 | 5.4% |
| `needs_human_review` | 无法自动归类 | 5 | 0.6% |

**这个协议能证明什么、不能证明什么**：

- 能证明：Teacher 在 58.7% 的样本上**不认同** Student 的错误（盲答一致率 409/790 = 51.8%，而 GT 可辩护率 585/790 = 74.1%）。也就是说近六成"错题"里，要么 GT 有问题，要么 Teacher 与 Student 错在同一处。
- 不能证明：Teacher 的归因是对的。`reports/stage1_failure_attribution/00_research_summary.md` 已引用忠实度文献说明"模型给出的理由可以和真正起作用的因素不一致"，因此 318 条归因全部标记 `teacher_hypothesis`、`confirmed=false`、`human_review_status=pending`。
- 关键缺口：**没有"答对的对照题"**。无法区分"模型在这道题上失败了"和"模型在这类题上系统性地弱"。

---

## 5. Failure Attribution

### 5.1 最初的理论假设（三分法）

项目启动时提出的归因框架是三层递进：

1. **视觉接收器能力不足** —— 模型是否"看清楚"了视频（分辨率、帧率、遮挡、光照）。
2. **视频理解能力不足** —— 是否理解了人物、事件、动作、时序。
3. **社会心智推理能力不足** —— 是否理解了意图、信念、情绪、人物关系及其动态变化。

### 5.2 实际执行的归因标签（六类 + 五个细粒度能力）

**必须明确：实际执行的标签体系与上面的三分法不一致。** 三分法是设计假设，六类法是 `schemas/teacher_attribution_v2.schema.json` 里写死的枚举。[核实]

```json
"primary_category": ["visual_perception", "audio_understanding", "event_tracking",
                     "social_reasoning", "option_shortcut", "unknown"]
"fine_grained_capabilities": ["belief", "knowledge", "intention", "emotion", "social_goal"]
```

**实际分布（318 条主类别）**（`summary_statistics.json`）：

| 主类别 | 数量 | 占比 | 是否在原始三分法中 |
|---|---:|---:|---|
| `option_shortcut`（选了真实但不回答问题的选项） | 117 | 36.8% | **否**——理论假设里没有这一类 |
| `social_reasoning` | 69 | 21.7% | 是（第 3 层） |
| `audio_understanding` | 66 | 20.8% | **否**——理论假设没考虑音频 |
| `event_tracking` | 35 | 11.0% | 部分对应第 2 层 |
| `visual_perception` | 22 | 6.9% | 是（第 1 层） |
| `unknown` | 9 | 2.8% | — |

**细粒度能力标签**（一条可带多个，318 条中 236 条有标签）：`emotion` 144、`intention` 82、`belief` 45、`social_goal` 29、`knowledge` 13。[核实]

### 5.3 你列出的其他归因类别：哪些真在代码里，哪些不在

| 你提到的类别 | 是否在实际标签体系中 | 证据 |
|---|---|---|
| 视觉接收器能力不足 | **是**（`visual_perception`，22 条） | schema 枚举 |
| 视频理解能力不足 | **部分**（`event_tracking`，35 条；"动作识别"没有独立类别） | schema 枚举 |
| 社会心智推理能力不足 | **是**（`social_reasoning` 69 条 + 五个细粒度能力标签） | schema 枚举 |
| **音频理解错误** | **是**（`audio_understanding` 66 条，且有 193/318 条主次类别都涉及音频） | schema 枚举；`reports/video_pool_audit.md` §4 |
| **时序关系错误** | **部分**：`event_tracking` 覆盖"混淆说话人/时刻/顺序"，但没有独立的"时序"类别 | schema 枚举 |
| **证据定位错误** | **否**。归因阶段没有这个类别。它是在**质检阶段**以 `locate:anchor_not_found` / `locate:anchor_off_target` / `gap:evidence_at_clip_edge` 的形式出现的 | `tools/tqa_v2.py` `decide()` |
| **题目不可回答** | **是**，但在 triage 层：`evidence_insufficient` 43 条；在质检层是 `correctness:not_answerable_from_clips` | `summary_statistics.json`；`tools/gdqa_pilot.py` |
| **题干或选项捷径** | **是**，且是最大的一类：`option_shortcut` 117 条（36.8%）。质检层的对应项是 `shortcut:question_options_only`（V2 中淘汰 98 题） | schema；`stats.json` |
| **标签或答案本身有问题** | **是**，在 triage 层：`gt_ambiguous` 184 + `teacher_gt_disagree` 131 + `benchmark_defect_suspected` 109 = 424 条（53.7%） | `summary_statistics.json` |

**结论**：理论与执行的重合度只有约三分之一。真正主导错误的恰恰是理论假设**没有**的两类——选项捷径（36.8%）与音频理解（20.8%）——以及题目本身的质量问题（53.7%）。这个偏差是后续所有设计调整的起点。

### 5.4 一个必须指出的空白：诊断没有接进生成

`reports/qa_generation_postmortem.md` §5 记录得很清楚：

- MuMA Batch 1 使用的 `defect_basis` 来自**旧 Teacher（3.8 Flash）关键词聚类**，只以提示文字形式注入 Prompt，**不参与选视频、选子类型和核验**。
- neon 的 318 条归因**从未接入任何生成配置**。
- 设计中的 `defect_hypotheses.json` 与 `generation_plan.json` **从未生成**。
- 仓库中**不存在** `case_id → 目标子类型 / 所需证据 / 干扰项规则` 这样的结构化映射。

TQA V2 的定向检索（T1/T2）依据的是**对话自身的结构特征**（事件数、说话人数、句间依赖数），不是模型缺陷画像。这是一个精确但要紧的区分：**流程是"缺陷驱动"的叙事，实现是"结构驱动"的检索。**

---

## 6. Video Retrieval and Data Selection

### 6.1 数据源切换：为什么放弃 MuMA

`reports/video_pool_audit.md` 与 `reports/qa_generation_postmortem.md` 给出的理由（[报告值]）：

| 维度 | MuMA-ToM | MIntRec2.0 |
|---|---|---|
| 音频 | **无**（973/973 视频无音轨） | 有 |
| 可覆盖的缺陷画像 | 约 20/318（不依赖音频且确实需要看视频） | 模态与能力上接近缺陷来源 |
| 可用规模 | 排除泄漏风险后仅 170 个视频 | 1,245 段对话 / 15,040 片段 |
| 生成结果质量 | 6 道题中 4 道是"目的 = 几秒后的下一个动作" | 见 §8 |

关键判断：`reports/synth_targeted_v1.md` 记录了明确的 **NO-GO**——"通过的三道题接近同义反复（walked over ... to reach toward X），训练的是下一步动作预测，不是社会推理"。同时 `outputs/local_k5_v1/matched_videos_stats.json` 显示 K5 机制检索在 22 段中 strong 匹配 0 段，`feasible.no = 21`。

### 6.2 使用的数据集与来源（[核实]）

- **MIntRec2.0**：`D:/dataset/MIntRec2.0/`，15,040 个话语片段 mp4（14.19 GB），标注来自 `reports/annotation_audit/merged_annotations.csv`（15,040 行，含 `split` / `Source` / `Start_timestamp` / `speaker_name` / `Label` / `Text`）。本地**没有**官方意图标签的原发文件，标签是从 merged CSV 读取的。
- **划分**：train 9,989 话语 / 871 对话；dev 1,821 / 125；test 3,230 / 249。[核实]
- **剧目**：superstore 7,931 话语、friends 3,816、bigbang 3,293。

### 6.3 对话筛选条件（[核实]，`configs/tqa_pilot_v1.pilot_backup.yaml` 与 `pool_coarse.json`）

```yaml
select: {min_lines: 6, max_lines: 25, min_speakers: 2,
         max_gap_s: 15.0, max_clip_total_s: 80, max_request_mb: 22}
split: train
```

即：只用 train；单段对话 6–25 句；说话人 ≥2；相邻句时间缺口 ≤15 s；拼接片段总时长 ≤80 s；单次请求 ≤22 MB。此外排除已被前序实验消费的对话（`exclude_dialogues`）。

**注意 max_gap_s = 15 的含义**：句间缺口超过 15 s 的对话被整个剔除，而不是把缺口内容补进来。这保证了"台词之外的信息"只可能来自画面与声音，而不是未提供的镜头——这个约束在质检阶段被反复使用（`gap:evidence_at_clip_edge`）。

### 6.4 视频检索与候选筛选策略

**没有使用内容检索。** 实际策略是"结构化打分 + 分层抽样"（`tools/tqa_pilot.py` 的 `scores()`）：

| 目标 | 准入条件 | 打分 |
|---|---|---|
| **T1 选项对齐** | 事件数 ≥4；涉及 ≥2 个说话人；`show_knowledge_needed = false` | min(事件数, 8) + 2×[说话人 ≥3] + [有 cause 依赖] |
| **T2 跨轮对话理解** | ≥2 条句间依赖，跨度 ≥2 句或跨说话人 | Σ 依赖权重（reference/cause/knowledge_update 记 2，reply/reaction 记 1）+ [≥3 人] |
| **T3 社会心智** | ≥1 个"开放时刻"（置信度非 high、有备选解释、未被后续台词点破） | 开放时刻数×2 + Σ alternatives（上限 4）− 2×[仅靠罐头笑声] |

打分**只依赖纯文本标注**，不依赖 MIntRec2.0 的意图标签。原因见 §6.6。

V1（pilot / scale）采用"定向组 + 随机组"四格设计（T1_targeted / T1_random / T2_targeted / T2_random，各 6 或 14 段），用于检验"定向检索是否比随机更好"。V2 取消了这四格设计，改为只按准入资格分配、按 `t2_share = 0.5` 平衡（`configs/tqa_v2.yaml`，`tools/tqa_v2.py: assign_targets()`）。[核实]

### 6.5 去重、指纹比对与泄漏防护

三层防护，强度递减：

| 层 | 方法 | 覆盖 | 结果 |
|---|---|---|---|
| 视频指纹（对 IntentBench） | 逐秒感知哈希 + 帧比对，`tools/local_k5_overlap.py` | 每段对话的每个片段 | V2：batch_01 `full` 8 / `partial` 92；batch_02 `full` 5 / `partial` 95；`not_run` 0；`hits_excluded` 0 [核实] |
| 文本 n-gram | 与 IntentBench 题干/选项比对 ≥6-gram | 全部题目 | 导出 117 题中 **44 题**有命中（82 条命中 / 34 个唯一串）[核实] |
| 题目近重复 | 题干+正确项内容词 Jaccard > 0.6 | 导出时 | **重复 0 条**（`export_summary.json` 的 `duplicates: []`）[核实] |

**两个必须说明的问题**：

1. **指纹状态 `partial` 不等于"已排除"**。`batch_01/fingerprint.jsonl` 的 note 字段原文：*"partial = some clips < 2 s were not compared; their overlap is unknown, not cleared"*。平均片段覆盖率 batch_01 **0.686**、batch_02 **0.664**——即约三分之一的视频内容从未与 IntentBench 比对过。
2. **44/117 题的 n-gram 命中几乎全是人物描述短语**。实测命中串：`why does the man in the`（17）、`the man in the plaid shirt`（8）、`why does the woman in the`（8）、`the man in the white shirt`（7）……[核实]。这类命中是**模板巧合**而非内容泄漏，但也说明我们与 IntentBench 的题干风格高度同构——这本身就是一种风险（见 §13）。

### 6.6 为什么 MIntRec2.0 的意图标签不能直接用

这是本阶段最重要的方法论点，有三条独立理由：

1. **标签粒度不匹配。** 官方 30 类意图（Taunt / Joke / Complain / Doubt …）标记的是**单句的言语行为**，不是人物的心理状态，更不是跨句的状态演化。用标签选对话会选中"标签有趣但不需要推理"的段落。
2. **标签会泄漏答案。** 质检规则里专门有 `label:restates_intent_label` 与 `label:high_overlap_with_intent_label`：如果正确答案的内容词与所引台词的意图标签高度重合（>0.5），说明题目只是在复述标签（`tools/gdqa_pilot.py` `decide()`）。因此 V2 把所有意图标签**从生成输入中全部移除**，单独存为 `intent_labels_withheld.json`（batch_01 5,419 行、batch_02 5,534 行）。[核实]
3. **标签与目标条件对不上。** S0 阶段的结论（`reports/video_retrieval_mini_research.md`）："不按意图标签挑选，因为 S0 已经证明标签与目标条件对不上"。K5 检索用"负面词 + Taunt/Complain/Doubt"召回，核验后 22 段中 `nc2_playful_nonliteral`（双方都知道是玩笑）只有 1 段 present、16 段 absent。

### 6.7 候选池数量变化（对话数）

| 阶段 | 池内对话 | 本阶段排除 | 累计已消费 | 依据 |
|---|---:|---:|---:|---|
| MIntRec2.0 train 全量 | 871 | — | — | `merged_annotations.csv` [核实] |
| 规则粗筛后 | **544** | 327 | 0 | `outputs/tqa_pilot_v1/pool_coarse.json` [核实] |
| 减去 V1 pilot 的 60 段 | 484 | 60 | 60 | `outputs/tqa_scale_v1/batch_01/pool_coarse.json` [核实] |
| 减去 V1 scale batch_01 的 90 段 | 394 | 90 | 150 | `outputs/tqa_v2/batch_01/pool_coarse.json` [核实] |
| 减去 V2 batch_01 的 100 段 | 294 | 100 | 250 | `outputs/tqa_v2/batch_02/pool_coarse.json` [核实] |
| 减去 V2 batch_02 的 100 段 | 194 | 100 | 350 | `outputs/tqa_v2/batch_03/pool_coarse.json` [核实] |
| **V2 batch_03** | 194 → 选中 100 | **0 标注成功** | 350 | 见 §11.5 |

**当前剩余可用池 = 194 段对话**（batch_03 选中的 100 段因 DNS 中断未产生任何标注，仍可复用）。按 V2 实测的"每段对话 0.44 道有效题"（47/100 与 41/100），194 段最多再产出约 85 道题——**这是不扩源时的理论上限**。

---

## 7. Annotation and Evidence Construction

### 7.1 纯文本标注（Annot）

**输入**（`prompts/text_annot_v1.md`）：
- 台词逐句文本、句号、说话人、该句前的时间缺口
- **不给**视频、音频、意图标签、剧集名、人物名
- 人物一律称 "speaker of line N"

**输出字段**（`schemas/text_annot_v1.schema.json`）[核实]：

| 字段 | 含义 | 如何服务后续出题 |
|---|---|---|
| `lines[].text_reading` | 只凭文字读出的心理状态（belief / knowledge / intention / emotion / social_goal） | 作为"文本先验"，用于构造 transcript_reading 干扰项 |
| `lines[].confidence` | 无视频读者的确信度 | 非 high 是开放时刻的必要条件 |
| `lines[].alternatives` | 文字同样能辩护的其他读法 | 直接变成 T3 的备选解释与 T1 的干扰项素材 |
| `lines[].settled_by_later_line` | 哪一句把状态说破了 | 若非 null，该时刻不可出 T3 题（已在台词内解决） |
| `lines[].needs_prior_context` | 是否需要本场景之前的信息 | 标记剧集依赖风险 |
| `dependencies[]` | 句间依赖：reply / reference / cause / knowledge_update / reaction，含方向与一句话说明 | T2 的题源；也是"跨句"判据 |
| `events[]` | 可从台词确认的事实（谁做了什么/说了什么），不含心理推断 | T1 干扰项的 in_scene 事实来源 |
| `flags` | `show_knowledge_needed` / `laugh_track_only_cue` / `sarcasm_spelled_out_at` | 三道否决闸门 |

**规模**：pilot 60 段、V1 batch_01 90 段、V2 batch_01 100 段、V2 batch_02 100 段，合计 350 段。[核实]

### 7.2 证据卡（Evidence Card）

**输入**（`prompts/tqa_card_v1.md`）：逐句切片视频（带声音）+ 台词 + 纯文本标注中与该段相关的事件/依赖/开放时刻。**不给**意图标签。

**抽取方式**（关键设计：事实与解释严格分离）：

```
observations   —— 看得见/听得见的东西，带句号与片段内时间：
                  台词、语气、面部表情、手势、他人的反应。只写事实。
inferred_state —— 对某一人此刻心理状态的解释。标注为 hypothesis + 置信度。
```

**每个条目的结构**：`id` / `utt` / `person` / `observations[]`（含 `modality`：`speech_content` / `prosody` / `face` / `gesture_body` / `other_person`，含 `clip_time_s`）/ `inferred_state` / `competing_interpretations[]`（每个附 `plausible_from_transcript` 与 `ruled_out_by`）/ `transcript_alone`。

**开放时刻的三种状态**（`text_reading_check`，本阶段最核心的判定）：

| 状态 | 定义 | 后续用途 |
|---|---|---|
| `confirmed_open` | 画面/声音**真的**分开了几种解释，且纯文本读法不是正确答案 | 唯一可出 T3 题的入口 |
| `actually_settled` | 台词已经说破，或纯文本读法本身就是对的 | 不出 T3 题（出了也是文本捷径） |
| `not_a_mental_state` | 该时刻没有心理状态，只是动作/陈述 | 排除 |

每条判定附 `kind` 字段：`contextual`（需结合多句/多人）、`nonverbal`（靠语气/表情/手势）、`both`、`none`。

**`in_scene_facts`**：逐条核实纯文本标注里的事件（`verified: true/false`，`source: transcript_event / added_from_clips`），并补充画面中社会相关的事实（谁看谁、谁离开、谁笑、谁拿着什么）。这是 T1/T2 干扰项的唯一合法来源。

**usable / unusable 判定**（`scene_verdict`）：

- `usable`：至少有一个 `candidate_points` 条目，且该条目满足全部四条——① `transcript_alone` 为 `leaves_open` 或 `points_elsewhere`；② 是心理状态而非动作，置信度 high/medium；③ 至少一个竞争解释"文本可辩护且被具名观察排除"；④ 证据不落在缺口里。
- `skip`：以上都不成立，必须写明 `skip_reason`。Prompt 原文："Skipping is a correct and expected outcome."

**实际产出**（[核实]）：

| 批次 | 证据卡数 | 全部判为 usable | 总条目数 | 均值条目/卡 |
|---|---:|---:|---:|---:|
| V1 pilot | 30 | 30 | 144 | 4.79 |
| V1 batch_01 | 70 | 70 | 344 | 4.91 |
| V2 batch_01 | 83 | 83 | 388 | 4.67 |
| V2 batch_02 | 81 | 81 | 377 | 4.65 |

**这里有一个值得警惕的现象**：证据卡**从不输出 `skip`**（0/265）。原设计里 `skip` 是"正确且被期待的产出"，实测一次都没触发。合理解释是分段筛选已在前面完成（只有高分对话才被送进卡），但这也意味着**证据卡这道闸门实际没有起到过滤作用**。

### 7.3 为什么 MIntRec2.0 的意图标签不能替代新增标注

这个问题值得单独给结论，因为它决定了整条 pipeline 的存在理由。

| 需要的信息 | MIntRec2.0 原始标注 | 新增标注提供 |
|---|---|---|
| 单句言语行为类别 | ✅ 有（30 类） | ✅ 有（作为对照） |
| 说话人此刻的**心理状态** | ❌ 无 | ✅ `text_reading` + `inferred_state` |
| **只凭文字**能读到什么、还有什么别的读法 | ❌ 无 | ✅ `confidence` + `alternatives` |
| 状态是否被后续台词**点破** | ❌ 无 | ✅ `settled_by_later_line` + `sarcasm_spelled_out_at` |
| **句与句之间的依赖**（谁在回应谁、谁学到了什么） | ❌ 无 | ✅ `dependencies` |
| **音视频**证据（语气、表情、他人反应）及时间点 | ❌ 无 | ✅ `observations` + `in_scene_facts` |
| 场景中**真实发生但不回答问题**的事件 | ❌ 无 | ✅ `in_scene_facts`（干扰项来源） |
| 是否依赖剧集知识 / 罐头笑声 | ❌ 无 | ✅ `flags` |

直观地说：意图标签告诉你"这句话是嘲讽"，但不告诉你"这句话嘲讽的对象是谁、为什么此时此地嘲讽、只读文字会不会误读成真心赞美、哪个表情能证明它是嘲讽"。**而后者才是社会心智题的全部内容。**

---

## 8. QA Generation

### 8.1 Teacher 与 Prompt 版本

| 项 | 值 | 依据 |
|---|---|---|
| 生成模型 | `gemini-3.8-flash` | `generated.jsonl` 的 `model` 字段 [核实] |
| 定价 | 输入 $0.75/M，输出（含 thinking）$3.75/M，actual = 0.25 × list | `configs/pricing_gemini.yaml`；网关拟合 [核实] |
| 温度 | 0.2 | `configs/gdqa_pilot_v1.yaml` |
| 输出上限 | `tqa_annot` 16,384 / `tqa_card` 32,768 / `tqa_generate` 32,768 | `configs/tqa_pilot_v1.pilot_backup.yaml` |
| 每对话最多题数 | **2** | `configs/tqa_v2.yaml` `max_questions_per_dialogue: 2` |
| 生成 Prompt | V1：`prompts/tqa_generate_v1.md`；V2：`prompts/tqa_generate_v2.md` | — |
| 修复 Prompt | `prompts/tqa_rewrite_v2.md` | — |

### 8.2 T1 / T2 / T3 的区别（`tools/tqa_pilot.py` `TARGET_BLOCKS`）

| 目标 | 问什么 | 干扰项规则 | V2 是否使用 |
|---|---|---|---|
| **T1 answer_alignment**（选项对齐） | 某人**为什么**做了/说了某事，或想达到什么 | ≥2 个干扰项必须是**已核实的场景事实**但被当作理由（`true_fact_wrong_reason` / `wrong_cause`）；四个选项同为"理由"或同为"原因"，不许出现动作描述 | 是 |
| **T2 cross_turn**（跨轮理解） | 两句以上之间的**连接**：回应了什么、代词指谁、刚学到什么、为什么有这个反应 | `wrong_person` / `wrong_time` / `wrong_cause` / `true_fact_wrong_reason`；必须至少两句、不同说话人 | 是 |
| **T3 social_mind**（社会心智） | 此刻此人**感受/相信/知道/想要**什么 | 必须来自 `confirmed_open` 时刻；一个干扰项必须是纯文本读法；其余为被证据排除的竞争解释 | **V1 用过，V2 完全停用** |

**T3 为什么停用**：[核实] V1 pilot 中 T3 生成 10 题、**有效 0 题**；`hard_reasons` 为 `T3b:transcript_suffices` 9 次、`modality:claimed_av_but_transcript_suffices` 9 次、`shortcut:question_options_only` 6 次。即 90% 的 T3 题一旦给了台词就能答对——情景喜剧的"非言语心智"时刻几乎不存在。V1 scale batch_01 生成 27 题 T3，同样全部被排除（`valid_qa_tiers_batch01.jsonl` 中 `excluded_T3_paused: 27`）。

### 8.3 题目结构

每题的结构（`schemas/tqa_qa_v1.schema.json`）：

```
qid, slot, target_category, capability,
question,
options: [ {label: A-D, text, role: correct|true_fact_wrong_reason|wrong_person|
                        wrong_time|wrong_cause|wrong_mind|transcript_reading|...,
            ruled_out_by, fact_ids} ],
answer, modality_requirement, gap_dependency,
evidence: [ {id, utt, modality, clip_time_s, observation} ]   # ≥2 条，跨句或跨模态
cot:      [ 2–6 步，最后一步指向选项 ]                          # 内部使用，不给 Student
card_entries, anchor_utts
```

### 8.4 如何防止题干/选项泄漏答案

五道防线，前四道是代码硬检查，第五道是模型自查：

| 防线 | 实现 | 结果 |
|---|---|---|
| **① 代码预检：内部引用** | 正则检测 `line \d+`、`utt\d+`、`ev\d+`、时间戳、`speaker of line` | V2 batch_01：`first_precheck_internal_ref = 0`；batch_02 = 1 [核实] |
| **② 代码预检：角色名** | 与剧集人物名表比对 | 命中即拒 |
| **③ 代码预检：词面对齐** | 题干专有词只出现在正确项 → 标 `lexical:stem_word_only_in_correct` | V2 全量 6 次（review） [核实] |
| **④ 代码检查：选项形式** | 长度比 ≤1.4；选项互为改写（Jaccard ≥0.7）即拒 | 命中 `format:option_length_ratio` 4 次、`format:paraphrase_options` 1 次 [核实] |
| **⑤ Prompt 约束** | 题干中性（禁 actually / really / true / secretly / tone of voice / sarcastic）；四个选项**语义层级、具体度、推断深度必须一致**；正确项不得是唯一抽象/深奥/社会成熟的一项 | 结果见下 |

Prompt 里最关键的一句（`tqa_generate_v2.md` 规则 3）：

> "A reader who sees only the question and options, and has not watched the scene, must have no reason to prefer the correct option."

### 8.5 如何避免只凭文本或选项猜出答案 —— 以及为什么仍然失败

**机制上做了三件事**：

1. **选项打乱两次**：Q-only 盲测跑 2 次，每次按种子重排选项（`gdqa_text_v1.md` + `verify` 的 `_shuffle`），避免位置偏差。
2. **纯文本标注前置**：在出题**之前**就知道"文字会怎么读"，把"文字读法"变成可命名的干扰项（`transcript_reading`），而不是等出完题再发现。
3. **T3 专门设卡**：对 T3 题，如果"给台词后两次都中高置信答对"，直接硬淘汰（`T3b:transcript_suffices`）。

**实际效果（这是本报告最重要的一组数字）**：

| 指标 | V1 pilot (T1/T2) | V1 scale batch_01 | V2 全量（117 道有效题中） |
|---|---|---|---|
| Q-only 两次都以中/高置信答对（硬淘汰） | 11/31 = **35%** | 58/88 = **66%** | 生成后 98 道被判此因（详见 §9.4） |
| Q-only 至少一次中/高置信答对 | 0.74 | 0.81 | 52 道仅单次命中（review，不淘汰） |
| 给台词后两次都答对 | 0.94 | **1.00** | — |

（V1 两批的对比 Fisher p = 0.005，见 `outputs/tqa_audit_v1/stage_funnel.json`。）

**给台词后 100% 答对**这件事本身说明：在这批情景喜剧上，"文字是否足够"不是区分题目的有效变量——它几乎总是足够。真正起作用的判据变成了"文字是否**太明显**"。

### 8.6 重点分析：`shortcut:question_options_only`

这是唯一一个在**每一轮**都主导淘汰的原因。V2 全量统计（[核实]，`outputs/tqa_v2/stats.json` 汇总）：

- **第一轮生成**被判此因：90 题（batch_01 69、batch_02 5、history 16）
- **最终**仍被判此因：98 题（含修复后仍失败者）
- 另有 52 题是"单次命中"（`shortcut:question_options_only_single_run`）、23 题"低置信命中"——这两类是 review 标记，**不淘汰**。

**68 道选项捷径题的成因分析**（`outputs/tqa_audit_v1/shortcut_features.json`，156 题多标签统计）[核实]：

| 成因标签 | 命中数 | 含义 |
|---|---:|---|
| `video_not_needed_transcript_suffices` | 150 | 不看视频也能从题干/选项推出剧情 |
| `commonsense_or_genre_prior` | 131 | 靠"这类情景喜剧通常这样"的先验 |
| `weak_distractors` | 99 | 干扰项在常识上就不成立 |
| `show_knowledge` | 41 | 认识角色/剧集人设就能答 |
| `stem_leak` | 34 | 题干直接复述了原因 |
| `possible_verifier_misjudge` | 3 | 疑似核验器误判 |

**核验器自陈的理由最能说明问题**（原文摘录）：

> "Proposing to check for a purchase option is a common way to test whether an e-commerce website is authentic or a fraudulent clone/mock-up, making A the most logically coherent purpose."

> "Among these, D identifies the underlying pragmatic social intent (flirting) rather than literal interpretations, **which is typically the correct answer in social interaction QA benchmarks**."

第二条尤其值得注意：核验器不再是在读题，而是在**识别 benchmark 的出题套路**。这既是它成功的原因，也暴露了我们生成的题目与公开 benchmark 在结构上高度同构——一个只见过公开 benchmark 的模型，也可能用同样的套路作答。

**为什么单靠 Prompt 修不好**：

1. 正确项天然更"深"。要求四个选项"推断深度一致"在自然语言里很难自我检查；模型对"哪一项更像标准答案"的先验，比任何规则都强。
2. 干扰项要"真实且被证据排除"，可用的真实素材只有场景内的事件。一旦场景只有 3–5 个可命名事件，干扰项的组合空间就很小，很容易出现"只有一项说得通"。
3. 修复（rewrite）只改题干与措辞，**不改答案的事实基础**。`tqa_rewrite_v2.md` 规则 5 明确禁止改变"同一人、同一时刻、同一心理状态、同类问题"。所以如果这个时刻本身就不需要视频，改写只能延缓、不能根治。实测修复成功率：batch_01 15/51 = 29%，batch_02 47/102 = 46%。[核实]

---

## 9. Quality Verification

### 9.1 六项检查（V2 全量执行，`tools/tqa_v2.py: verify()`）

| # | 检查 | 输入 | 输出字段 | 通过条件 |
|---|---|---|---|---|
| 1 | **Question-only ×2**（文本） | 题干 + 选项（打乱两次），无视频无台词 | `text_qonly[2].{answer, confidence, correct}` | 两次都**不是**"中/高置信答对" |
| 2 | **Student blind**（音视频） | **一个拼接视频 + 声音 + 题干 + 选项**，无台词、无句号、无人名 | `answer, confidence, anchor, anchor_time_s, answerable_from_video, other_defensible_options, relied_on[], issues[]` | 与预设答案一致；无其他可辩护项；`answerable_from_video = true`；`anchor = unique` |
| 3 | **Audit: correctness** | 全部片段 + 台词 + 证据声明 | `claims[]`（supported/unsupported/contradicted/cannot_see）、`answer_unique`、`identity_consistent` | 无 unsupported/contradicted；`answer_unique = yes`；身份唯一 |
| 4 | **Audit: evidence locating** | 同上 | 同上 + blind 的 `anchor_time_s` 映射回句号 | 证据 ≥2 条且跨句或跨模态；锚点落在题目所指句子上 |
| 5 | **Audit: ToM capability** | 同上 | `tests`、`capability_judged`、`capability_match`、`n_independent_evidence` | `tests = cross_utterance_tom`；能力声明一致 |
| 6 | **Format（代码）** | 生成的 JSON | — | 选项 A–D 齐全；唯一 correct；长度比 ≤1.4；无互为改写；证据时间不越界 |

补充规则：
- **缺口**：`gap_dependency = true` 直接硬拒；证据落在片段边缘（距缺口 ≤1 s）记 review `gap:evidence_at_clip_edge`。
- **剧集知识**：`requires_show_knowledge = yes` 硬拒。
- **标签复述**：正确项内容词与所引台词意图标签重合 >0.5，且审计判为 `label_classification` → 硬拒。

### 9.2 判定分层：Strict / Standard / Rejected / Incomplete_call

代码定义（`tools/tqa_v2.py: decide()`，[核实]）：

```python
complete = 有 2 次 q-only + 1 次 student_blind + 1 次 audit
valid    = complete and 没有 hard 原因
strict   = valid and 两次 q-only 中没有任何一次"正确且中/高置信"
tier     = valid_strict if strict else (valid_standard if valid else rejected)

if 任一非预算类调用失败:  tier = "incomplete_call"
```

| 层 | 数量 | 占比 | 含义 |
|---|---:|---:|---|
| `valid_strict` | **74** | 29.5% | 六项全过，且纯文本读者**一次都没**自信答对 |
| `valid_standard` | **43** | 17.1% | 六项全过，但至少 1 次纯文本盲测自信答对 |
| `rejected` | **134** | 53.4% | 有硬拒原因 |
| `incomplete_call` | 0（最终态） | — | 见 §11.5 |
| 合计 | **251** | 100% | 3 个 run 的全部题目 |

（数字来自 `outputs/tqa_v2/stats.json` 的三个 run，[核实]。）

**注意 `incomplete_call` 不在最终态里**：它是"调用失败导致核验不完整"的中间态，最终统计时会用 `final_attempts()` 取最后一次尝试。batch_02 曾有 134 条处于此态（`attempts.jsonl` 301 条记录），经 `tools/tqa_v2_resume_b02.py` 补跑后全部定论。

### 9.3 Rewrite / Repair 机制

**触发条件**（`repairable()`）：硬拒原因**全部**属于 `shortcut:` / `locate:` / `format:` / `correctness:` 前缀，且不含 `verify:incomplete`。

**修复方式**（`prompts/tqa_rewrite_v2.md`）：
- 模式 `stem_only`：只改题干，选项原文不动（用于"题干泄漏/内部引用"）。
- 模式 `stem_and_options`：可改编题干，选项只允许在"消除内部引用"或"让干扰项与正确项同样具体"时改写；**答案标签、每个选项的角色、所依据的事实一律不变**。

**反馈注入**（`feedback_for()`，逐条把失败原因翻译成给模型的指令）：

> "- A reader who saw ONLY the question and options (no video) picked the correct option in 2/2 runs. Their reasons: … Remove whatever makes it guessable: plot or episode details in the stem, wording that fits only the correct option, or a correct option that is more specific, deeper or more socially plausible than the distractors. Make every distractor as specific and as plausible without the video as the correct option."

> "- A careful viewer answered B (other defensible: ['A']); reasoning: … Make the moment and the question unambiguous so only the intended answer fits; **do not change which option is correct**."

**重试额度**：history 2 次、新批次 1 次（`configs/tqa_v2.yaml` `repair: {history_attempts: 2, new_attempts: 1}`）。

**修复效果**（[核实]）：

| run | 生成题数 | 进入修复 | 修复成功 | 修复成功率 |
|---|---:|---:|---:|---:|
| history | 40 | 13 | 7 | 54% |
| batch_01 | 108 | 51 | 15 | **29%** |
| batch_02 | 103 | 102 | 47 | 46% |

batch_02 的"102/103 进入修复"是 DNS 中断造成的假象——首轮核验全部 `incomplete_call`，恢复后重跑才定论。

### 9.4 四类淘汰的严格区分（本报告要求的核心区分）

| 类别 | 判定依据 | 是否算"题目质量不合格" | 是否计入分母 | V2 数量 |
|---|---|---|---|---:|
| **题目本身质量不合格** | `hard` 非空且非调用失败 | **是** | 是 | **134** |
| **API 调用失败导致未完成** | 某次核验抛 `CallFailed`（非 budget） | **否** | **否** | 首轮 98（batch_02 时点）；最终由补跑消化 |
| **格式错误** | `format:*` | 是（但通常可修复） | 是 | 7 |
| **答案错误 / 证据不充分** | `correctness:*` / `evidence:*` | 是 | 是 | 12 |

**最终硬拒原因分布**（可多因，合计 185 次；[核实]）：

| 原因 | 次数 | 类别 |
|---|---:|---|
| `shortcut:question_options_only` | **98** | 捷径 |
| `tom:capability_mismatch` | 51 | 能力不符 |
| `tom:explicit_statement` | 14 | 答案在台词里明说 |
| `evidence:claim_unsupported` | 5 | 证据不成立 |
| `format:option_length_ratio` | 4 | 格式 |
| `tom:other` | 4 | — |
| `correctness:other_option_defensible` | 3 | 答案不唯一 |
| `format:identity_ambiguous` | 2 | 人物指代不清 |
| `correctness:blind_disagrees` | 2 | 盲答与预设不一致 |
| `format:paraphrase_options` | 1 | 选项互为改写 |
| `T2_cross_turn:single_utterance` | 1 | 跨句要求不成立 |

**Review（不淘汰但记录）的高频项**：`gap:evidence_at_clip_edge` 166、`distractor:role_does_not_hold` 140、`shortcut:question_options_only_single_run` 52、`locate:anchor_off_target` 29、`tom:action_or_event_recall` 28。

**这里有两个严重程度需要正视的信号**：

1. `distractor:role_does_not_hold` 140 次——**超过一半的题至少有一个干扰项的角色不成立**。这意味着题目设计"靠证据排除干扰项"的机制在多数题上只有部分实现。
2. `gap:evidence_at_clip_edge` 166 次——证据落在片段边界，可能依赖被裁掉的缺口内容。这条只是 review，没有升级为硬拒。

---

## 10. RL Dataset Construction and Delivery

### 10.1 数据文件的具体路径

| 文件 | 路径 | 大小 | 内容 |
|---|---|---|---|
| **主训练文件** | `outputs/tqa_v2/export/rlvr_train.jsonl` | 135,684 B | 117 行，每题一行 |
| 审计文件 | `outputs/tqa_v2/export/audit/<id>.json` | 117 个，约 1.4 MB | 每题一份完整审计 |
| 导出摘要 | `outputs/tqa_v2/export/export_summary.json` | 358 B | 去重/字母/泄漏统计 |
| 统计 | `outputs/tqa_v2/stats.json` | — | 三个 run 的分层与成本 |
| 视频 | `outputs/tqa_v2/videos/d<did>.mp4` + `.json` | 198 个 mp4 / 285 MB | 全部已构建的拼接视频 |
| **上传包（数据）** | `outputs/tqa_v2/rsi_rl_upload/data/rlvr_train.jsonl` | md5 与主文件**完全一致** | 117 行 |
| **上传包（审计）** | `outputs/tqa_v2/rsi_rl_upload/data/audit/` | 117 个 | 同上 |
| **上传包（视频）** | `outputs/tqa_v2/rsi_rl_upload/videos/` | **106 个 mp4，153.18 MB** | 与主目录逐字节一致（106/106 SHA-256 相同）[核实] |
| 训练脚本对接样例 | `outputs/tqa_v2/michael_rl_samples/`（+ `.zip` 3.7 MB） | 3 题 + 3 视频 | 给训练端做脚本开发用的最小样例 |

### 10.2 JSONL Schema（实测，[核实]）

```json
{
  "id": "tqa2-history-0111-q1",
  "media": {"video": "outputs/tqa_v2/videos/d111.mp4", "duration_s": 19.94},
  "prompt": {"question": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}},
  "answer": "D",
  "answer_text": "...",
  "labels": {"target_category": "T1_answer_alignment", "capability": "social_goal",
             "source": "history", "run": "history", "show": "superstore", "group": "T1_random"},
  "split": "rl_train",
  "quality_tier": "valid_strict",
  "audit_ref": "audit/tqa2-history-0111-q1.json",
  "leak_check": {"fingerprint": "no_overlap_found_partial", "clip_coverage": 0.833,
                 "intentbench_ngram_hits": ["the man in the plaid shirt"]},
  "auto_qc_passed": true,
  "human_spot_check": "not_done",
  "training_eligible": false
}
```

字段全集（13 个）：`id, media{video,duration_s}, prompt{question,options}, answer, answer_text, labels{6}, split, quality_tier, audit_ref, leak_check{3}, auto_qc_passed, human_spot_check, training_eligible`。

**审计文件字段**（`audit/*.json`，17 个）：`id, iid, dialogue_id, option_permutation_new_to_internal, internal_question{question,options,answer,evidence,cot,...}, anchor_utts, anchor_time_s, card_entries, evidence, cot, attempt, how, rewrite_meta, precheck, verification{text_qonly,student_blind,audit}, decision{tier,hard,review,locate,metrics}, v1_source, teacher_model, prompts[4]`。

注意：审计文件包含**原始题干（带句号）与选项原始标签映射**，训练时不可读入，否则等于给模型泄漏答案位置。

### 10.3 视频路径与映射关系

**映射链**：`id → labels.run + dialogue_id → videos/d<dialogue_id>.mp4 → videos/d<dialogue_id>.json`

视频索引 json 结构（[核实]）：

```json
{"dialogue_id": 1003, "video": "d1003.mp4", "duration_s": 55.11,
 "segments": [{"utt": 0, "start_s": 0.0, "end_s": 3.6}, ...],
 "note": "internal only; never sent to the Student or the student-condition verifier"}
```

**拼接规格**（`tools/tqa_v2.py: video()`，`configs/tqa_v2.yaml` `video:`）：640×360、25 fps、CRF 26、H.264、AAC 44.1 kHz 双声道 96 kbps，**句间插入 0.5 s 黑场 + 静音**以标示片段不连续。

**两个必须修正的问题**：

1. **路径不一致**。`rlvr_train.jsonl` 里是 `"media": {"video": "outputs/tqa_v2/videos/d111.mp4"}`（仓库根相对路径）；上传包里视频在 `videos/d111.mp4`。若训练端按原字段解析，从上传包根目录启动会全部找不到文件。`michael_rl_samples/samples.jsonl` 用的是正确的相对路径（`videos/d3.mp4`），两处不一致。[核实]
2. **没有 `line_index` 字段**。V1 的设计（`reports/rlvr_qa_scale_v1.md` §5）要求带逐句时间索引，供训练端把"第 N 句"映射到视频时刻。V2 的导出**没有写这个字段**——因为 V2 的题干已经不再含句号（改为"near the end of the scene"等自然语言定位）。所以 `segments` 只存在于视频侧 json，训练端拿不到。**这是 V2 相对 V1 设计的一处回退**：题目可读性提高了，但证据定位标注丢失了。

### 10.4 训练 / 验证 / 测试集划分

**当前不存在。**

- 117 行**全部** `split = "rl_train"`（[核实]）。
- `reports/rsi_rl_training_plan_v1.md` §4 明确要求"按视频（dialogue）切分，不按题切；同一对话的两题不能跨集合；MVP 约 70/15/15"，但导出代码（`cmd_export()`）里**没有任何 split 逻辑**。
- 由于 106 段对话承载 117 道题（11 段对话有 2 题），按对话切分时需要保证同对话的题不跨集——这一步必须在训练前补做。

### 10.5 去重与质量过滤

| 项 | 结果 | 依据 |
|---|---|---|
| 近重复（题干+正确项 Jaccard > 0.6） | **0 条** | `export_summary.json: "duplicates": []` [核实] |
| 同一对话的题数 | 最多 2 题；95 段 1 题、11 段 2 题 | 实测 [核实] |
| `answer_text` 与 `options[answer]` 一致性 | 117/117 一致 | 实测 [核实] |
| 答案字母分布（重排后） | A 30、B 28、C 29、D 30 | `export_summary.json` [核实] |
| 原始答案分布（重排前） | V1 阶段 A 占 66%（31/47），这是导出时必须重排的原因 | `reports/rlvr_qa_scaleup_plan_v1.md` §2 [报告值] |

### 10.6 最终有效题目数量与结构

| 维度 | 数量 |
|---|---:|
| 有效题总数 | **117** |
| ├ `valid_strict` | 74（63.2%） |
| └ `valid_standard` | 43（36.8%） |
| 唯一对话 | 106 |
| 唯一视频 | 106 |
| 目标类型：T1_answer_alignment | 66 |
| 目标类型：T2_cross_turn | 51 |
| 能力：social_goal | 47 |
| 能力：intention | 43 |
| 能力：belief | 13 |
| 能力：emotion | 10 |
| 能力：knowledge | 4 |
| 剧目：superstore | 95 |
| 剧目：friends | 13 |
| 剧目：bigbang | 9 |
| 来源：V2 新生成（batch_01 + batch_02） | 88 |
| 来源：V1 有效题重写/复用（history） | 29 |

（全部 [核实]，来自 `rlvr_train.jsonl` 逐行统计。）

**剧目分布严重失衡**：superstore 占 81.2%。这与 `configs/tqa_v2.yaml` 的"分层抽样"不符——实际是粗筛池本身的分布决定的（train 中 superstore 5,334 / 9,989 = 53.4%），叠加"超参剧更容易通过准入"的选择效应。

### 10.7 Strict / Standard 的使用策略

- **`valid_strict`（74）**：可优先进入训练。纯文本读者从未自信答对，视频必要性证据最强。
- **`valid_standard`（43）**：建议只用于第二轮或作为对照臂。它们有 1 次自信的纯文本命中，正是 RL 最容易学到的捷径类型。

当前导出**没有在字段上区分使用策略**，只有 `quality_tier` 一个标签，需要训练端自行过滤。

### 10.8 视频文件数量、总大小与完整性

| 项 | 值 |
|---|---|
| 导出引用的唯一视频 | 106 |
| 总大小（按文件求和） | **153.18 MB** |
| 缺失文件 | **0**（117 条引用的路径全部存在）[核实] |
| 上传包视频数 | 106 |
| 上传包总大小 | 153.18 MB（`du` 显示 147 MiB） |
| 与主目录逐字节一致性 | 106/106 SHA-256 相同 [核实] |
| 时长分布 | min 10.79 s / median 29.55 s / max 73.39 s |
| 平均每题视频大小 | 1.44 MB |

### 10.9 是否已完成服务器端上传：**无法确认**

- 本地 `outputs/tqa_v2/rsi_rl_upload/` 于 2026-11-30 22:53 生成，说明**打包完成**。
- 通过 lab-server MCP 尝试连接 `10.208.57.207:2222` 得到 `Connection timed out`（本次复盘实测，与 `reports/rsi_rl_training_plan_v1.md` §0 记录一致）。
- 仓库内**没有任何 scp / rsync / 上传日志**，也没有服务器端目标路径的记录。
- 唯一相关的服务器侧证据是仓库根目录的两份 MIntRec2.0 清单：`mintrec_server_manifest.jsonl` 与 `mintrec_local_manifest.jsonl`，各 30,160 条，**路径集合与每个文件的大小完全一致**（15,050 个 mp4，14,188.8 MB）[核实]。这说明**原始 MIntRec2.0 素材在服务器上已有**，但**不包含**我们生成的 106 个拼接视频。

**结论：打包已完成，上传未确认，且大概率未发生。**

### 10.10 RL 训练端需要适配的事项

| # | 事项 | 现状 | 需要做什么 |
|---|---|---|---|
| 1 | 视频路径 | `outputs/tqa_v2/videos/dXXX.mp4` | 改为相对包根的 `videos/dXXX.mp4`，或在训练配置里改根目录 |
| 2 | 数据划分 | 全部 `rl_train` | 按 `dialogue_id` 切 70/15/15，同对话不跨集 |
| 3 | `training_eligible` | 全 `false` | 人工抽检通过后翻转，否则会被训练侧过滤掉 |
| 4 | `human_spot_check` | 全 `not_done` | 同上 |
| 5 | 逐句时间索引 | **缺失** | 若要用证据定位奖励，需从 `videos/dXXX.json` 的 `segments` 生成（只能在训练侧补，因为导出没写） |
| 6 | 选项顺序重洗 | 已按 `export_seed=20261130` 均衡 | 每个 epoch 需重洗并把 gold 一起重映射 |
| 7 | audit 泄漏 | `audit_ref` 指向的 json 含原始题干与答案映射 | 训练侧**禁止**读取 audit 目录 |
| 8 | 泄漏标记 | 44 题有 IntentBench n-gram 命中 | 用于 IntentBench 评测前必须逐题复核或剔除 |
| 9 | 音频 | 视频内嵌 AAC 音轨 | 需确认训练框架能否从视频直接抽音轨（verl-omni 要求 `use_audio_in_video=false` + 独立 16 kHz 解码） |
| 10 | 规模 | 117 题 | 对 RL 偏少：文献量级 HumanOmniV2 ~24K、Video-R1 260K、ToM-RL 3.2K |

### 10.11 数据当前处于什么状态（严格表述）

| 状态 | 是否达成 | 依据 |
|---|---|---|
| 已生成 | ✅ | 117 行 JSONL + 117 审计 |
| 已自动质检 | ✅ | 六项检查全部完成，`auto_qc_passed = true` |
| 已人工审核 | ❌ | `human_spot_check = "not_done"` 117/117 |
| 已通过人工抽检 | ❌ | 无记录 |
| 已打包 | ✅ | `rsi_rl_upload/` 22:53 生成 |
| 已上传服务器 | ⚠️ **未确认** | SSH 超时；无上传日志 |
| 已完成训练准备（划分 / eligible / 路径） | ❌ | 三项都未做 |
| 已开始训练 | ❌ | 无训练日志、无 checkpoint |

**数据交付 ≠ 训练完成。** 目前停在"自动质检通过的候选集，已打包，待人工抽检与格式适配"。

---

## 11. Engineering Implementation

### 11.1 项目目录结构（只列与本次生产相关的）

```
D:/rsi_mvp/
├─ configs/            18 个 YAML：每轮实验一份，参数与预算都在这里
│   ├─ tqa_pilot_v1.pilot_backup.yaml   V1 基础配置（V2 继承它）
│   ├─ tqa_scale_v1.yaml                V1 扩量
│   ├─ tqa_v2.yaml                      ★ V2 生产（当前交付物）
│   └─ pricing_gemini.yaml              单价（neon 不在其中，见 §11.5）
├─ prompts/            35 个 Markdown：每个 stage 一对 system/user
│   ├─ text_annot_v1.md                 纯文本标注
│   ├─ tqa_card_v1.md                   证据卡
│   ├─ tqa_generate_v1.md / _v2.md      出题（V2 = 自然语言定位）
│   ├─ tqa_rewrite_v2.md                修复
│   ├─ student_blind_v2.md              Student 条件盲测
│   └─ gdqa_text_v1.md / gdqa_audit_v1.md   文本盲测 / 审计
├─ schemas/            33 个 JSON Schema：全部输出强制校验
├─ src/rsi_mvp/
│   ├─ teacher.py      303 行：Gemini 客户端 + 缓存 + 重试 + 账本
│   ├─ cost.py         373 行：成本核算
│   ├─ jsonio.py       101 行：JSONL 追加写 / 原子写 / 稳定哈希
│   ├─ modules.py      295 行：Prompt 渲染与 schema 校验
│   └─ media.py        ffprobe 封装
├─ tools/
│   ├─ gdqa_pilot.py   766 行：Ctx / 预算 / 缓存 / 核验 / decide 的基座
│   ├─ tqa_pilot.py    760 行：选对话 / 标注 / 打分 / 证据卡 / 出题 / 计分
│   ├─ tqa_v2.py      1026 行：★ V2 编排器（history / batch / auto / export / stats）
│   ├─ tqa_v2_resume_b02.py   batch_02 补跑脚本
│   ├─ local_k5_overlap.py    视频指纹比对
│   └─ leak_check_v1.py / leak_check_fg.py   泄漏检查
└─ outputs/tqa_v2/
    ├─ history/  batch_01/  batch_02/  batch_03/    每次 run 一套完整中间产物
    ├─ videos/        198 个拼接视频 + 索引 json
    ├─ cache/         跨 run 共享的 Teacher 缓存
    ├─ export/        ★ rlvr_train.jsonl + audit/
    └─ rsi_rl_upload/ ★ 交付包
```

### 11.2 关键脚本与配置文件索引

| 文件 | 作用 | 关键实现 |
|---|---|---|
| `src/rsi_mvp/teacher.py` | Teacher 调用基座 | 缓存键 = `hash(model, prompt文本, media字节sha256, schema, 生成参数)`，见文件头注释 |
| `src/rsi_mvp/teacher.py: Caller.call` | 重试与账本 | `max_attempts=3`，指数退避 `3.0 × 2^(n-1)`；每次尝试写 `requests.jsonl` 与 `errors.jsonl` |
| `tools/gdqa_pilot.py: Ctx` | 预算 / 网关快照 | `snapshot(label)` 在每个 stage 前后抓 `/v1/usage` 增量 |
| `tools/gdqa_pilot.py: decide` | 通用判定规则 | 六项检查 → `(status, hard, review, metrics)` |
| `tools/tqa_pilot.py: scores` | T1/T2/T3 打分 | 只依赖纯文本标注 |
| `tools/tqa_pilot.py: decide` | T1/T2/T3 差异化规则 | 覆盖通用规则：T3 台词足够 → 硬拒；T2 单句 → 硬拒；Q-only 仅"两次全中"才硬拒 |
| `tools/tqa_v2.py: NetBreaker` | 网络熔断 | 连续 24 次 connection/timeout → 探测 DNS + usage → `Stop` |
| `tools/tqa_v2.py: force_direct` | 绕过本地代理 | `httpx.Client(trust_env=False)` |
| `tools/tqa_v2.py: discount_unbilled_dns` | 修正预算账本 | 从 `errors.jsonl` 里挑出 `getaddrinfo` 失败并退回其虚拟扣费 |
| `tools/tqa_v2.py: unresolved_calls` | 批健康度 | `share = max(对话缺口占比, 题目未完成占比)` |
| `tools/tqa_v2.py: cmd_export` | 导出 | 去重 → 答案重排 → 写 jsonl + 117 份 audit |
| `configs/tqa_v2.yaml` | 生产参数 | 目标 100 有效（≥60 新）；`run_budget` 4,000 次调用 / $40 list |
| `configs/pricing_gemini.yaml` | 单价表 | flash $0.75/$3.75 per M；**无 neon 条目** |

### 11.3 缓存机制

- **两级**：`outputs/<run>/cache/<task>/<key>.json`（本地）与 `outputs/tqa_v2/cache/<task>/`（跨 run 共享）。
- **缓存键覆盖所有能改变答案的输入**：模型名、system + user 文本、**所有媒体文件的字节 sha256**、schema 版本、温度、输出上限。
- **命中即零成本**：实测 Batch 1 重跑冒烟视频时 "0 次 API 调用，没有重复计费"（`reports/rsi_v1_batch1_report.md` §1）。
- **缓存失效即重算**：若缓存的响应过不了当前 schema/证据规则，抛 `CallFailed("cached response fails current ... rules")` 而不是静默使用。
- `configs/tqa_v2.yaml` 复用 `outputs/tqa_rewrite_sample_v1` 的 10 个样本作为 history 的一部分（`sample_dir`），也是靠缓存避免重算。

### 11.4 JSONL 中间产物与断点续跑

**每个 run 的产物清单**（以 batch_01 为例）：

| 文件 | 行数 | 作用 |
|---|---:|---|
| `selection_60.json` | 100 条 | 抽中的对话 + 指纹状态 |
| `pool_coarse.json` | 394 | 粗筛池 + 排除列表 |
| `intent_labels_withheld.json` | 5,419 | 意图标签（**刻意隔离**） |
| `text_annot.jsonl` | 100 | 纯文本标注 |
| `ranking.json` | 100 | T1/T2/T3 分数与分组 |
| `cards.jsonl` | 83 | 证据卡 |
| `generated.jsonl` | 83 | 出题原始输出 |
| `attempts.jsonl` | 152,868 B | **断点续跑的账本**：每条尝试一行 |
| `requests.jsonl` / `raw_responses.jsonl` / `errors.jsonl` / `failed.jsonl` | 953 / 271 / 280 / 68 | 调用账本 |
| `cost/gateway_snapshots.jsonl` | 17 | 网关快照 |

**断点续跑的实现**（`process_item` + `run_items`）：

1. 启动时 `load_attempts()` 读回 `attempts.jsonl`，按 `iid` 分组，按 `attempt` 排序。
2. `call_incomplete(a)` 过滤掉"调用失败"的尝试——**它们不占用重试额度**。
3. 若最后一次尝试已是 `valid` 或 `rejected` 且不可修复，直接返回，不再调用。
4. 若可修复且未超额度，从 `feedback_for()` 生成反馈，走 rewrite。
5. 每完成一次尝试**立即 `append_jsonl`**，进程被杀不丢已花的钱。

`cmd_batch` 里还有一层保护：如果 annotate 阶段失败导致 `ranking.json` 为空，会把它**重命名**为 `ranking.empty_<时间>.json`（保留证据，不删除）再重建，避免续跑卡死。

### 11.5 遇到的工程问题（按发生顺序）

#### 问题 1：本地代理约 60 秒断开连接

**现象**：`auto_run.log` 与 `resume_b02.log` 中大量 `connection` 失败，生成阶段尤其集中（batch_01 177 次 `tqa_generate` connection 失败、batch_02 198 次）。

**定位**：写了专门的网络诊断脚本 `outputs/tqa_v2_netdiag/netdiag.py`，用**生产环境的同一份请求**（同一 Prompt、同一证据卡、同一批片段、同一模型、同一参数）跑四个 arm：

| Arm | 路径 | 结果 |
|---|---|---|
| A | 代理 `127.0.0.1:7890` + `generateContent` | **`RemoteProtocolError: Server disconnected`，`elapsed_s = 60.52`，无响应** |
| B | 直连（`trust_env=False`）+ `generateContent` | **HTTP 200，`elapsed_s = 92.77`，输出有效** |
| C / D | 带 `streamGenerateContent?alt=sse` | 未作为生产路径采用 |

**结论**：本地代理对"长时间静默"的请求在 60 s 处切断。生产请求的生成耗时经常超过 60 s（B 的实测 92.8 s）。

**修复**：`tools/tqa_v2.py: force_direct()` —— 把 `GeminiTeacher` 与网关计量器的 httpx client 都换成 `trust_env=False` 的直连客户端，超时不变，**请求内容一字未改**。`configs/tqa_v2.yaml` 记 `network: {mode: direct}`。

**状态：已解决。** batch_02 恢复后 103 题全部定论。

#### 问题 2：本地 DNS 中断

**现象**：2026-11-30 08:23–08:44 UTC 期间，batch_02 的核验阶段报 `transport: [Errno 11001] getaddrinfo failed`；batch_03 的 annotate 阶段 300 次调用**全部**是这个错误，0 段对话被标注。

**连锁后果**：V1 的 `NeonBudget` 对每个记录的 connection/timeout 失败都**预留**一笔虚拟扣费（`failed_attempt_charge`）。905 次 DNS 失败被记成 $17.65，导致 batch_02 账面显示"花了 $29.30 而成功调用只值 $6.37"，会提前触发 $40 的运行上限。

**修复**：`discount_unbilled_dns()` —— 只挑出消息里含 `getaddrinfo` 的错误，把它们的虚拟扣费**精确退回**（905 × $0.0195 = $17.6475），并写 `net_events.jsonl` 留痕。理由是：DNS 解析失败**根本到不了网关**，不可能被计费。

**状态：已解决**（记账层面）。DNS 本身是外部故障。

#### 问题 3：HTTP 429 RESOURCE_EXHAUSTED

**现象**：V2 全过程 280 次 `429 {"status": "RESOURCE_EXHAUSTED", "message": "The service is temporarily busy"}`，集中在 batch_02 的核验阶段（396 次 `student_blind` 失败、393 次 `gdqa_audit` 失败）。[核实，`outputs/tqa_v2/batch_02/errors.jsonl`]

**处理**：`teacher.py` 把 429 归入可重试（`retry = status in (408, 429, 500, 502, 503, 504)`），走 3 次退避重试。部分仍失败 → `CallFailed` → `incomplete_call` → 补跑。

**状态：已缓解，未根治。** 没有做客户端限速（token bucket），仍靠重试 + 补跑。这是后续再扩量时必须先补的。

#### 问题 4：incomplete_call 被误计入低产判定

**现象**（这是本轮最严重的逻辑错误）：

```
08:44:41  batch_02: questions 103, tiers {incomplete_call: 100, rejected: 3}, valid_rate 0.0
08:44:41  before_batch k=3
08:54:43  batch_03: questions 0, tiers {}
08:54:43  stop_low_yield          ← 把网络中断读成了"数据质量差"
```

`auto_log.jsonl` 原文如此。两个相连的错误：

1. batch_02 因 DNS 中断产生 100 条 `incomplete_call`，被算进"有效率 0.0"，第一次低产计数 +1。
2. batch_03 在 DNS 尚未恢复时启动，100 段对话被选中、300 次标注调用全部失败，产出 0 题，第二次低产计数 +1 → 触发 `stop_low_yield`，**整个 auto 循环终止**。

**代价**：batch_03 消耗了 100 段对话的选择额度（池从 194 → 选中 100，虽未标注），且把一次 API 故障误报成数据结论。

**修复**（`configs/tqa_v2.yaml` 注释 + `cmd_auto()` 实现）：

```yaml
stop: {min_valid_rate: 0.05, consecutive_low_batches: 2,
       max_unresolved_call_share: 0.2}
# 11-30: share is max(dialogue share, question share); low yield counts decided questions only
```

```python
dec = {t: v for t, v in c.items() if t != "incomplete_call"}     # 低产只看已定论的题
rate = sum(valid) / max(1, n_dec)
if inc > max_unresolved_call_share * n:  → stop_api_failure   # 先判"API 故障"
if un["share"] > max_unresolved_call_share: → stop_unresolved_calls
if low >= 2: → stop_low_yield
```

新增 `NetBreaker`：连续 24 次 connection/timeout → 主动探测 DNS 与网关 `/v1/usage` → 抛 `Stop`，**不进入下一批**。

**状态：已修复并在 batch_02 恢复中验证**（103 题全部定论，`valid_rate = 0.456`）。但 batch_03 的那次误判**已经发生**，无法回溯。

#### 问题 5：模型被网关下架（gemini-4-neon → 404）

**现象**：2026-11-28，`gdqa_pilot_v1` 的 smoke 全部返回 `HTTP 404: {"message": "Unsupported model: gemini-4-neon", "status": "NOT_FOUND"}`（`outputs/gdqa_pilot_v1/smoke_neon404_failed/errors.jsonl`）。

**后果**：原计划"用 neon 做归因 + 定向出题的对照实验"无法执行。整个 TQA 支线改用 `gemini-3.8-flash`。

**代价**：`configs/pricing_gemini.yaml` 里从来没有 neon 条目，neon 的单价是靠网关数据**反拟合**出来的（$3/$15 per M，残差 1e-14）。这意味着 neon 阶段的所有成本数字都是"网关记录值"，不是"标价 × token"。

**状态：未解决**（是外部变化，只能绕行）。

#### 问题 6：截断计费漏记

**现象**（来自 `reports/api_cost_audit/00_cost_summary.md`）：neon 阶段 text-only 有 47 次输出被 `MAX_TOKENS` 截断，thinking 用满上限，浪费 $11.88（占该阶段费用 23%）。

**修复**：neon 版脚本的 `TruncationMeter` 记录截断尝试的 usage；但 `reports/qa_generation_postmortem.md` §4 明确指出 **Batch 1 的 `Caller` 还没接入这个修复**。

**状态：部分解决。** V2 使用 flash，输出上限 32,768，`stats.json` 中无 `max_tokens` 类失败，本批未受影响。

### 11.6 并发与超时配置

| 参数 | 值 | 位置 |
|---|---|---|
| `workers` | 4（线程池） | `configs/tqa_v2.yaml` |
| `timeout_s` | 480 | `configs/gdqa_pilot_v1.yaml` |
| `max_attempts` | 3 | 同上 |
| `backoff_s` | 5.0（指数：5 / 10 / 20） | 同上 |
| `temperature` | 0.2 | 同上 |
| 网络 | 直连，`trust_env=False` | `configs/tqa_v2.yaml` |
| 熔断 | 连续 24 次网络错误 | 同上 |

### 11.7 仍未解决的问题

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | **GPU 服务器不可达** | 无法验证 4×H100 的驱动/CUDA/显存/磁盘；`reports/rsi_rl_training_plan_v1.md` §0 明确写"未能验证" | 上机前第一件事：确认 SSH 与 `verl-omni` 的 `docs/start/install.md` 要求（CUDA ≥13.0 + 驱动 580+） |
| 2 | **没有客户端限速** | 429 靠重试消化，扩量时成本会放大 | 加 token bucket（如 4 workers × 每分钟 N 次） |
| 3 | **无 neon 标价** | 归因阶段成本不可预测 | 向网关索取价目，或改用现役模型重跑归因 |
| 4 | **截断计费修复未进主 `Caller`** | 若换回长输出模型会重现 | 把 `TruncationMeter` 提到 `src/rsi_mvp/teacher.py` |
| 5 | **`unresolved_calls` 的分母口径** | batch_03 的误判说明口径变更需要更保守的默认值 | 加"启动前预检"：先跑 3 次探针调用，全失败则不进入 annotate |
| 6 | **共享 key 的用量混入** | 网关快照里同时有 claude-opus-5-5 / sonnet 等其他模型的流量；闪存模型的增量不能百分之百归本项目 | 用独立 key，或按时间窗严格切分 |

---

## 12. Quantitative Results and Cost

### 12.1 完整数据漏斗表

**先分清楚三个层级**：对话（dialogue）、视频（video）、题目（QA）。一段对话 = 一个拼接视频；一道题属于一个对话。

#### 支线 A：MuMA（已终止）

| 阶段 | 输入 | 输出 | 淘汰 | 主要原因 |
|---|---:|---:|---:|---|
| 训练集视频 | 973 | 973 | 0 | — |
| 泄漏 v1 标记排除 | 973 | 170 可用 | 803 | 指纹风险候选（已知误报高，未认定泄漏） |
| 分层抽样 | 170 | 30 视频 | 140 | S3 可选池为 0，名额补给 S2 |
| 视频解析 | 30 | 30 解析成功 | 0 | — |
| 证据关 | 30 | 6 个 episode | 24 | 21 个模型未提议 episode，3 个可用事件 <2 |
| 出题 | 6 | 6 道 QA | 0 | 全部 Intention（I3×4、I1×2） |
| 自动核验 | 6 | 2 通过 | 4 | text-only 2/2 全中 ×3、降级窗口足够 ×1、时间戳不符 ×1 |
| **人工审核** | 2 | **0** | — | **未开始** |

#### 支线 C：MIntRec2.0 TQA（当前交付）

| 阶段 | 对话数 | 视频数 | QA 数 | 淘汰 | 主要原因 |
|---|---:|---:|---:|---:|---|
| 原始数据 | 1,245 | 15,040 片段 | — | — | — |
| 仅 train 划分 | 871 | 9,989 片段 | — | 374 对话 | dev 125 + test 249 保留 |
| 规则粗筛 | **544** | — | — | 327 | 6–25 句 / ≥2 人 / 缺口 ≤15 s / ≤80 s / ≤22 MB |
| **V1 pilot** 纯文本标注 | 60 | — | — | — | 分层抽样 |
| V1 pilot 准入 T1/T2/T3 | 60 | — | — | — | 55 / 55 / 39 段符合 |
| V1 pilot 证据卡 | 30 | 30 | — | 30 | 只对 T1/T2 定向+随机组共 30 段建卡 |
| V1 pilot 出题 | 30 | — | 47 | — | T1 17 / T2 20 / T3 10 |
| V1 pilot 质检 | — | — | 47 | 28 | **有效 19**（strict 8 / standard 11），T3 全灭 |
| **V1 scale batch_01** 标注 | 90 | — | — | — | 分层抽样 |
| 准入 | 90 | — | — | — | 78 / 79 / 62 |
| 证据卡 | 70 | 70 | — | 20 | 四组各 14 段 |
| 出题 | 70 | — | 115 | — | T1 41 / T2 47 / T3 27 |
| 质检 | — | — | 115 | 94 | **有效 21**（strict 11 / standard 10），T3 全灭 |
| **V2 history**（40 道 V1 有效题重写） | 40 题 | 40 | 40 | 11 | 重写定位方式后重跑六项检查 → **有效 29**（strict 19 / standard 10） |
| **V2 batch_01** | 100 标注 → 83 建卡 | 83 | 108 | 67 | **有效 41**（strict 30 / standard 11） |
| **V2 batch_02** | 100 标注 → 81 建卡 | 81 | 103 | 56 | **有效 47**（strict 25 / standard 22） |
| 全局去重 | — | — | 117 | **0** | Jaccard >0.6 无重复 |
| 导出去重 / 字母重排 | — | — | 117 | 0 | A30 / B28 / C29 / D30 |
| **RL 数据集** | **106** | **106** | **117** | — | strict 74 / standard 43 |

#### 汇总：各层级的最终数量

| 层级 | 数量 | 说明 |
|---|---:|---|
| 可用对话池（粗筛后） | 544 | 已被消费 350，**剩余 194** |
| 实际标注的对话 | 350 | V1 60+90，V2 100+100 |
| 建成证据卡的对话 | 265 | 30+70+83+81+1（含 history 独立） |
| 生成题目的对话 | 265 | 同上 |
| 生成的题目（V1+V2） | 251（V2 三个 run）+ 162（V1 两个批次，其中 40 道进入 V2 history） | 见下 |
| **最终有效题** | **117** | 来自 106 段对话 / 106 个视频 |
| 其中 strict | 74 | 63.2% |
| 其中 standard | 43 | 36.8% |

**题目的完整流转**：
```
V1 pilot      47 题 → 19 有效 ─┐
V1 batch_01  115 题 → 21 有效 ─┤→ 40 题进入 V2 history
                               │   → 重写+重检 → 29 有效
V2 batch_01  108 题 ───────────┼→ 41 有效
V2 batch_02  103 题 ───────────┘→ 47 有效
                                  ─────────────
                                  合计 117 有效 / 251 进入 V2 判定
```

### 12.2 成本表

口径说明：**list** = 网关按标价记录的费用；**actual** = 网关实际扣费 = 0.25 × list（全部快照区间一致）。本地 `requests.jsonl` 的 token 重算值会**略低于**网关增量，因为失败的尝试（429、连接断开）在本地无 usage 记录但在网关计费。

#### 按阶段（V2，本地账本 list，[核实]）

| run | 请求数 | 总成本 list | actual（网关增量） | 有效题 | 单位成本 list / actual |
|---|---:|---:|---:|---:|---:|
| history | 260 | $2.34 | $2.31 | 29 | $0.081 / $0.080 |
| batch_01 | 953 | $11.97 | $4.00 | 41 | $0.292 / $0.098 |
| batch_02 | 978 | $12.31 | $5.29 | 47 | $0.262 / $0.113 |
| **合计** | **2,191** | **$26.62** | **$11.59** | **117** | **$0.228 / $0.099** |

#### 按任务（V2 三个 run 合并，本地账本 list）

| 任务 | 请求数 | 成本 list | 占比 |
|---|---:|---:|---:|
| `tqa_generate`（出题） | 165 | $6.37 | 23.9% |
| `gdqa_audit`（审计） | 374 | $4.48 | 16.8% |
| `tqa_rewrite`（修复） | 165 | $4.29 | 16.1% |
| `tqa_card`（证据卡） | 167 | $3.27 | 12.3% |
| `gdqa_text_qonly`（Q-only ×2） | 740 | $3.20 | 12.0% |
| `tqa_annot`（纯文本标注） | 202 | $2.71 | 10.2% |
| `student_blind`（音视频盲测） | 377 | $2.28 | 8.6% |
| **合计** | **2,190** | **$26.62** | 100% |

**关键观察：验证类（Q-only + 盲测 + 审计）合计占 37.4%，生成类（标注 + 证据卡 + 出题）占 46.4%，修复单独占 16.1%。** 三个单项里最贵的是**出题**（23.9%）——因为每题要带全部片段与完整证据卡。这与 MuMA 阶段（视频解析占 69%）完全不同：MIntRec2.0 送的是短片段拼接而非整段视频，单次请求的视频 token 大幅下降，成本转移到"生成内容长、修复次数多"。**修复占 16.1% 而成功率只有 29–46%，是本流程最明显的成本效率问题。**

#### 全项目 Gemini 侧累计（网关快照，截至 2026-11-30 12:33 UTC，[核实]）

| 模型 | 请求数 | list | actual |
|---|---:|---:|---:|
| gemini-3.8-flash | 6,128 | $62.50 | **$15.62** |
| gemini-4-neon | 2,001 | $161.67 | **$40.42** |
| gemini-3-flash | 1 | $0.0003 | $0.0001 |
| **Gemini 小计** | **8,130** | **$224.17** | **$56.04** |

共享 key 的总用量（含其他模型）为 $570.30 actual / 剩余额度 $229.70（上限 $800）。**这个余额不能全部算作本项目预算**——同一 key 上还有 claude-opus-5-5（$382.97）等流量。

#### 各阶段单位成本横向对比（list）

| 阶段 | 单位成本 | 依据 |
|---|---:|---|
| 一条 Bad Case 完整诊断（neon） | $0.194（actual $0.048） | `reports/api_cost_audit/00_cost_summary.md` |
| 一个诊断出的错误候选 | $0.48（actual $0.12） | 同上 |
| MuMA 一个视频（解析+抽取） | $0.081（actual $0.020） | `outputs/rsi_v1_batch1/cost/cost_report.json` |
| MuMA 每道自动通过 QA | $1.24（actual $0.31） | 同上 |
| V1 TQA 每段对话（标注+卡+出题+核验） | $0.066（pilot）/ $0.106（scale） | 本地账本重算 |
| **V2 每道有效题** | **$0.228（actual $0.099）** | 本次 |
| V2 每段对话（全流程） | $0.253（actual $0.110） | 本次 |

### 12.3 已实现 / 未实现能力对照表

| 能力 | 状态 | 证据 |
|---|---|---|
| 自动发现模型错误 | **已实现** | 790 条 IntentBench 错题入库，去重 0、缺文件 0 |
| 区分模型缺陷 vs 题目缺陷 | **已实现（Teacher 假设，未人工确认）** | triage 六类；318 条 `confirmed=false` |
| 自动归因到 6 类能力 | **已实现（未人工确认）** | `schemas/teacher_attribution_v2.schema.json` |
| 按结构特征选对话 | **已实现** | `scores()` T1/T2/T3 |
| 按**诊断结果**选对话/出题 | **仅设计** | `defect_basis` 只在 Prompt 文本里；无映射文件 |
| 纯文本标注 | **已实现** | 350 段 |
| 音视频证据卡 | **已实现** | 265 张，全部 usable（从未 skip） |
| 定向出题（T1/T2） | **已实现** | 117 道有效 |
| 非言语社会心智题（T3） | **已实现但失败** | V1 生成 37 道，有效 0 |
| 六项自动核验 | **已实现** | 全部 251 题跑完 |
| 自动修复 | **已实现，成功率 29–54%** | batch_01 15/51、batch_02 47/102 |
| 排除纯文本捷径 | **部分实现** | 98/251 因此淘汰；但 43/117 交付题仍有单次自信命中 |
| 排除选项位置偏差 | **已实现** | 导出重排，A30/B28/C29/D30 |
| 视频泄漏比对 | **部分实现** | 平均片段覆盖率 0.66–0.69，其余"未知"而非"已排除" |
| 文本泄漏比对 | **已实现（但误报多）** | 44/117 n-gram 命中，几乎全是人物描述模板 |
| 人工审核 | **工具已就绪，审核未完成** | 5 个审核站点（8773/8774/8775 等），记录只有个位数 |
| 训练/验证/测试划分 | **未实现** | 全部 `rl_train` |
| 逐句证据时间索引导出 | **未实现（V2 回退）** | 只在视频侧 json |
| RL 训练 | **未开始** | 无日志 |
| 训练后复评 | **未开始** | 无产物 |
| 错误 → 生成策略的动态调整 | **未实现** | 无反馈代码 |

---

## 13. Limitations and Failure Analysis

### 13.1 数据质量：三个没有解决的问题

**L1. 纯文本可答是系统性问题，不是偶发缺陷。**

251 题中 98 题因 Q-only 两次全中被淘汰，43 道最终有效题仍有至少一次自信的纯文本命中。成因分析（§8.6）显示这是**三个因素的叠加**：情景喜剧的台词本身信息量大、场景内可用事实太少导致干扰项组合空间小、模型对"哪一项更像标准答案"的先验极强。

缓解手段（改写）只改措辞不改事实基础，成功率 29–46%，**上限很低**。

**L2. 证据卡从未产出 `skip`（0/265）。**

原设计把 `skip` 定义为"正确且被期待的产出"，实测一次未触发。这意味着这道闸门实际没有过滤作用——送进卡里的对话，卡里总能找到 4–12 条"可用"条目。真实原因可能是分段筛选已经足够严格，也可能是模型倾向于"找到东西"而不是"判定没有"。

**L3. 干扰项角色大量不成立（140 次 review）。**

超过一半的题至少有一个干扰项没有被证据真正排除。若训练时把这些题当作正例，模型学到的是"排除常识上说不通的选项"，而不是"用证据排除真实但不回答问题的选项"——恰好是我们想训练的反面。

### 13.2 评测效度：核验器本身的可信度未标定

| 检查 | 实测值 | 问题 |
|---|---|---|
| 音视频盲答与预设答案一致 | V1 pilot 31/31 = 1.00；V1 scale 86/88 = 0.98 | **过高**。若核验器与生成器同源（同一个 Teacher 模型），这可能反映自我一致性而非真实可答性 |
| 审计判定答案唯一 | 1.00 / 0.99 | 同上 |
| 能力声明不符 | V1 pilot 0.06 → V1 scale 0.20 | 波动大，说明单次审计判定的稳定性存疑 |

`reports/qa_data_quality_assessment_survey_v1.md` 已引用 MT-Bench / Self-preference 等工作指出：同源模型的"确认"存在自我偏好。**V2 仍然是生成与核验同用 gemini-3.8-flash，只是换了 Prompt 与输入条件。**

真正有区分力的只有 Q-only 一项——而它的方差也很大（同一批 0.35 → 0.66）。

### 13.3 泄漏防护不完整

- 视频指纹平均覆盖率 0.66–0.69，剩余部分状态是"未知"而非"无重叠"。导出字段 `leak_check.fingerprint` 写作 `no_overlap_found_partial`，字面容易被误读为"已确认无重叠"。
- 44/117 题有 IntentBench n-gram 命中。虽然人工查看后几乎全是 `the man in the plaid shirt` 这类模板短语，但**没有做逐题人工复核**。
- MIntRec2.0 与 IntentBench 的**逐秒指纹比对只在中段覆盖率上完成**；MIntRec2.0 与 SIV-Bench 的重叠**无法评估**（本地没有 SIV-Bench 视频）。

### 13.4 数据规模与分布

- 117 题对 RL 偏少。文献中 RL 数据量级：HumanOmniV2 ~24K、Video-R1 260K、ToM-RL 3.2K。
- 剧目极度失衡：superstore 95 / friends 13 / bigbang 9。用 IntentBench 评测时，若 superstore 相关能力提升而 friends 不提升，无法区分"学到了社会心智"还是"学到了 Superstore"。
- 能力分布偏斜：social_goal 47 + intention 43 = 90（77%），belief 13、emotion 10、knowledge 4。**belief/knowledge 是项目最初的核心目标之一，却只占 15%。**
- 11 段对话有 2 道题。按对话切分时必须保证不跨集，否则同一场景会同时出现在训练和验证里。

### 13.5 方法论的三个根本性空缺

**F1. 没有"答对的对照题"。**
790 条全是错题。没有基线准确率、没有按能力的正确率、无法计算任何"提升"。`reports/rlvr_qa_scaleup_plan_v1.md` §8 已将其列为阻塞项。

**F2. 诊断标签从未被验证。**
318 条归因 `confirmed=false`、`human_review_status=pending`，人工确认数为 0。`reports/stage1_failure_attribution/00_research_summary.md` 明确："四个方向都没有找到'同量随机弱点'对照"。也就是说，**"按诊断造数据比随机造数据好"这件事本身在本项目里也没有被证明**——`reports/gdqa_pilot_v1_design.md` 设计了 Baseline vs Global 的对照实验，但因 neon 下架从未执行。

**F3. 生成策略与错误之间没有闭环。**
`generation_plan.json` 从未生成。V2 的检索依据是对话结构，不是缺陷画像。所以即使训练后某些能力提升了，也无法归因到"因为我们针对了这个缺陷"。

### 13.6 一次具体的流程事故复盘

**batch_03 的 100 段对话被浪费。** 08:44 batch_02 因 DNS 中断被读成"低产"，auto 循环立刻开了 batch_03，选了 100 段对话，300 次标注调用全部 `getaddrinfo failed`，08:54 触发 `stop_low_yield` 终止。事后修复了判定逻辑，但这 100 段对话的选择额度已消耗（虽然标注未做，仍可复用）。

教训：**"数据质量差"与"API 故障"必须是两个正交的判断通道，且故障通道优先。** 修复后的代码已经这样做了，但事故本身说明：在长跑任务里，任何"基于比率"的停止规则都必须先扣除"未完成"的样本。

---

## 14. Current RSI Maturity

### 14.1 六个问题的直接回答

**Q1. 当前流程是否已经构成一个完整的自动化数据生产 loop？**

**部分是。** 从"给定对话池"到"导出 QA"这一段是自动的、可断点续跑的：`python tools/tqa_v2.py auto --approved` 一条命令跑完 history + 多批次。但：
- **loop 的入口是人工选的**：数据源（MuMA → MIntRec2.0）、目标能力（T1/T2，砍掉 T3）、每批规模、预算上限，全部由人决定。
- **loop 的出口是断的**：导出的数据没有进入训练，训练后也没有复评。
- 所以严格说，这是一个**自动化的数据生产流水线**，不是闭环。

**Q2. 哪些阶段仍然需要人工控制？**

| 阶段 | 人工程度 | 具体 |
|---|---|---|
| 数据源选择 | **完全人工** | 放弃 MuMA 的决定来自人工判断（`reports/video_pool_audit.md` §7 明确"本报告不做决定"） |
| 目标能力设定 | **完全人工** | T3 停用是人工决定 |
| 预算 | **人工** | 每批上限、总上限、额度底线 |
| 数据划分 | **未做，需人工** | 70/15/15 按对话切分 |
| 人工抽检 | **必须人工，当前为 0** | `human_spot_check = not_done` ×117 |
| `training_eligible` 翻转 | **必须人工** | 全 `false` |
| 训练与复评 | **未做** | — |

**Q3. 当前数据生成是否已经能根据模型错误动态调整生成策略？**

**不能。** 这是最需要说清楚的一点。
- 数据源的选择**是**由错误分析驱动的（"neon 归因显示 20.8% 是音频问题、MuMA 没音频，所以换 MIntRec2.0"）——这是一个真实的、由诊断驱动的策略变更。
- 但**每一批内部的生成**不看错误。V2 的 `assign_targets()` 只看对话的 T1/T2 准入分数，不看任何缺陷画像。
- 缺陷类型（option_shortcut 117、audio 66…）只体现在**质检规则的权重**上（`shortcut:question_options_only` 成为最硬的规则），而不是**生成什么题**上。
- 没有"上一批失败 → 下一批换策略"的代码路径。batch_01 与 batch_02 用的是同一份 Prompt、同一套参数。

**Q4. 生成的数据是否经过独立验证？**

**部分验证，独立性存疑。**
- 程序上：六项检查每次都是**新请求**，用不同 Prompt、不同输入条件（有的无视频、有的无台词、选项打乱），且核验请求的 `item_id` 经过盲化（`blind_id(PROTO, iid, n)`，不含 `source`/`group`）。
- 实质上：所有核验器与生成器**是同一个模型**（gemini-3.8-flash）。这不是独立验证，是"同源多视角复核"。
- 人工验证：0 条完成。5 个审核站点已建好（8773 中文 bad case、8774 TQA 审核、8775 校准），累计记录 <20 条。
- 独立于 Teacher 的验证（Student 侧 pass@k、模态消融）**需要 GPU，未做**。

**Q5. 训练后是否已经建立重新评测和错误反馈机制？**

**没有。** 训练本身没开始。`reports/rsi_rl_training_plan_v1.md` §9 设计了评测方案（full / blind / transcript-only 三种条件下的准确率与 video-gain），但全部是"设想"。

**Q6. 当前系统距离真正的 autonomous RSI 还有哪些差距？**

按重要性排序：

| # | 差距 | 性质 |
|---|---|---|
| 1 | **没有训练与复评** | 闭环的右半边完全缺失 |
| 2 | **诊断未被验证，也未接入生成** | 有"缺陷驱动"的叙事，没有"缺陷驱动"的实现 |
| 3 | **没有答对的对照题** | 无法度量、无法归因 |
| 4 | **纯文本捷径未被解决** | 生成的数据在训练中可能强化而非削弱文本先验 |
| 5 | **人工审核为 0** | 自动判定的召回/精确率未知，所有阈值未标定 |
| 6 | **核验器与生成器同源** | 缺少独立验证 |
| 7 | **数据源受限**（池仅剩 194 段，117 题对 RL 偏少） | 规模不足 |
| 8 | **策略调整靠人** | 无人则停 |

### 14.2 成熟度分级

| 等级 | 定义 | 本项目 |
|---|---|---|
| L0 手工 | 全部人工 | — |
| L1 脚本化 | 单步骤可重跑 | — |
| **L2 半自动流水线** | **多阶段自动 + 人在关键节点决策** | **← 当前** |
| L3 自动闭环 | 训练/复评也自动化，人只审异常 | — |
| L4 RSI | 生成策略由新的错误自动更新 | — |

**结论：当前处于 L2，且左侧（发现→诊断→构造）比右侧（训练→复评→反馈）成熟得多。** 把这条流水线称为 "RSI" 在叙事上可以，在工程上不成立。

---

## 15. Next-stage Research Roadmap

### 15.1 优先级最高的三件事（详见汇报）

#### P1. 完成人工抽检并把数据推进到可训练状态（1–2 天，$0）

这是唯一能立刻消除"数据能否用"这个不确定性的动作。

- 对 117 道题做**分层抽检**：strict 与 standard 各抽 15 道，覆盖三个剧目与两类目标。
- 复用已有的 8775 三阶段审核页（先只看题干选项 → 再看视频 → 最后给判定），统计：
  - 人工答案与预设答案的一致率（若 <90%，全部重审）；
  - 是否需要视频（`modality_dependency`）；
  - 干扰项质量、剧集知识依赖。
- **按结果翻转 `training_eligible`**，并把 `quality_tier` 的语义写进训练配置（strict 主用，standard 只做对照）。

**必要性**：不通过这一关，训练结果无法解释——如果 RL 后没提升，说不清是算法问题还是数据问题。

#### P2. 补数据划分 + 路径适配 + 泄漏复核（0.5 天，$0）

- 按 `dialogue_id` 切 70/15/15（117 题 → 约 82/17/18 题，同对话不跨集）。106 段对话足够切；11 段双题的对话整体进同一侧。
- 把 `media.video` 改成包根相对路径；在训练侧补 `line_index`（从 `videos/dXXX.json` 的 `segments` 生成）。
- 逐题复核 44 条 n-gram 命中（预期全部是模板短语，但需要留痕）。
- **把 `no_overlap_found_partial` 的语义在数据里显式写成 `clip_coverage`，避免被读成"已排除"。**

#### P3. 解决 Q-only 捷径：把"生成后筛"改成"生成前约束"（3–5 天，约 $5–8 list）

这是唯一能实质提升数据质量的动作，也是本报告最核心的技术建议。

当前做法是"出题后拿 Q-only 测，中了就改写"。问题是改写不改事实基础，成功率 29–46%。**应当前移**：

1. **在出题前用纯文本标注算出"文本会怎么读"**，并要求生成的正确答案**不是**文本先验的首选——这一步在 V2 里已有素材（`alternatives` / `settled_by_later_line`），但没有变成硬约束。
2. **提高每题的场景事实密度要求**：T1 要求证据卡至少有 5 条可核实的 `in_scene_facts`，否则不出题（当前是 4–12 条条目，但没有下限硬约束）。
3. **只在"文字读法与音视频读法相反"的时刻出题**——即 `text_reading_check = points_elsewhere`。当前允许 `leaves_open`，而 `leaves_open` 大量退化为"文字也说得通"。
4. **选项先验对称化**：把四个选项都在**另一个对话**的场景里做过 Q-only 探针，凡是"单独看就很像正确答案"的选项一律重写（参照 VCR 的 Adversarial Matching）。

预期效果：Q-only 硬淘汰率从当前的 39%（98/251）降到 20% 以下，同时把"标准档"占比从 37% 压到 15% 以内。

### 15.2 中期路线（数据规模与信度）

| 任务 | 做法 | 成本估计 | 依赖 |
|---|---|---|---|
| 扩量到 300–500 题 | 现有池只剩 194 段，需评估扩源：①放宽粗筛（6–30 句、缺口 ≤20 s）②引入 MIntRec2.0 dev 划分（125 段，但会降低留出量）③评估 SocialIQ-2 训练集（**需先解决与 IntentBench 的视频重叠**） | 每 100 段约 $13 list | P1 通过 |
| 核验器异源化 | 用另一个模型家族（本地开源 LLM 或不同厂商）做 Q-only 面板，2–3 个模型各打乱 2 次 | 本地 GPU，$0 | 有可用的本地模型 |
| 人工标定核验规则 | 从 needs_review + rejected 中分层抽 40 题人工标注，算每条规则的精确率/召回率与 κ | 人工 4–6 h | P1 完成后 |
| 建立"答对的对照题" | 重跑 IntentBench SocialIQ 全量 2,356 题，保留答对样本 | GPU 推理，1–2 GPU·h | GPU 可达 |

### 15.3 训练侧（P1/P2 完成后）

| 步骤 | 内容 | 参考 |
|---|---|---|
| S0 环境 | 确认 4×H100 驱动 ≥580 / CUDA 13；`verl-omni` + `uv` 安装；gsm8k 冒烟 ≥10 步 | `reports/rsi_rl_training_plan_v1.md` §8.1 |
| S1 数据 | JSONL → parquet（仿 `nextqa.py`），含视频绝对路径与 16 kHz 音轨解码 | 同上 |
| S2 基线（只推理） | Qwen3-Omni 在 val/test 上对 5 种输入（完整 / 仅文字稿 / 仅题干选项 / 仅音频 / 黑屏静音）各采样 k=8，得 `p_full`、`p_blind` | §5 L1 |
| S3 过滤 | 只保留 `p_full > p_blind` 且 `0 < p_full < 1` | §5 L1 |
| S4 训练 | GSPO + LoRA r=32，`rollout.n=8`，lr 1e-6，≤3 epoch，`R = R_acc + 0.1·R_fmt` | §7 |
| S5 复评 | 每个 checkpoint 同时报 full / blind / transcript-only 准确率与 **video-gain = full − blind** | §9 |
| S6 消融 | R0 不训练 / R1 全量有效题 / R1a 只用 strict / R2 同等数量未过滤候选 | `reports/rlvr_qa_scaleup_plan_v1.md` §8 |

**算法选择**：GSPO（`loss_mode=gspo`）+ group-relative 优势（`adv_estimator=grpo`）+ LoRA。理由（[报告值]）：R3 论文报告 Qwen3-30B-A3B 上 GRPO 在 step 120 崩溃（48.84 vs 66.76），GSPO 的序列级重要性比率更稳；PPO 需要 critic，30B MoE 内存翻倍。

**奖励函数**（MVP）：
```python
R = R_acc + 0.1 * R_fmt
R_acc = 1 if <answer>X</answer> == gold else 0    # 严格抽取，格式不对记 0
R_fmt = 1 if 输出严格符合 <think>...</think><answer>[A-D]</answer> 且 think ∈ [20, 300] token
```
不使用 LLM 评审奖励，不使用 KL（先关，漂移再开 `kl_loss_coef=0.001`）。

**不要在本阶段声称 RL 有效。** 117 题只够"流水线打通 + 信号检测"，不够得出可泛化结论；3 epoch 以上的记忆风险很高。

### 15.4 长期：从半自动走向真正的 RSI

| 能力 | 当前 | 目标 | 关键改动 |
|---|---|---|---|
| 缺陷画像 → 生成目标 | 无映射 | `case_id → {子类型, 所需证据, 干扰项规则}` | 新建 `defect_hypotheses.json` + `generation_plan.json`，让 `assign_targets()` 读它 |
| 批次间策略调整 | 不调整 | 根据上一批的淘汰原因分布自动调 Prompt 权重 | 把 `stats.json` 的 `final_hard` 分布接进 `make_cfg()` |
| 难度自适应 | 无 | 用 Student pass@k 的 `p̂` 分层，只保留 `0<p̂<1` | S2/S3 的产物直接回写数据 |
| 独立验证 | 同源核验 | 异源模型面板 + 人工抽检 | §15.2 |
| 训练 → 复评 → 回流 | 无 | 每轮训练后重跑 IntentBench + MuMA，新错题自动进入下一轮诊断 | 需要把 §4 的 790 条流水线改造成可增量运行 |

**触发条件**：只有当①人工抽检通过率 >85%，②异源 Q-only 命中率 <20%，③完整跑通一轮"训练→复评→新错题"之后，才可以说这条流水线进入了 L3。

### 15.5 建议的下一步（一句话版）

**先花两天把 117 道题审掉并切成 train/val/test，再用一周做 P3（生成前约束）把下一批的 Q-only 命中率压到 20% 以下，然后才上 GPU。** 在数据不确定性消除之前开始训练，得到的结果无法解释。

---

## 附录 A：核心文件索引

| 类别 | 路径 |
|---|---|
| **最终数据** | `outputs/tqa_v2/export/rlvr_train.jsonl`（117 行） |
| **交付包** | `outputs/tqa_v2/rsi_rl_upload/{data,videos}/` |
| **主配置文件** | `configs/tqa_v2.yaml` |
| **主脚本** | `tools/tqa_v2.py`（1,026 行） |
| 基座 | `tools/gdqa_pilot.py`（766）、`tools/tqa_pilot.py`（760） |
| Teacher 客户端 | `src/rsi_mvp/teacher.py`（303） |
| 关键 Prompt | `prompts/{text_annot_v1,tqa_card_v1,tqa_generate_v2,tqa_rewrite_v2,student_blind_v2,gdqa_text_v1,gdqa_audit_v1}.md` |
| 关键 Schema | `schemas/{text_annot_v1,tqa_card_v1,tqa_qa_v1,gdqa_audit_v1,student_blind_v2,teacher_attribution_v2}.schema.json` |
| 诊断结果 | `outputs/teacher_diagnosis_neon_v1/summary_statistics.json` |
| 错题原始集 | `outputs/intentbench_defects_v2/diagnosis_records.jsonl`（790） |
| 漏斗统计 | `outputs/tqa_audit_v1/stage_funnel.json` |
| 捷径成因 | `outputs/tqa_audit_v1/shortcut_features.json`（156） |
| 成本审计 | `reports/api_cost_audit/00_cost_summary.md`、`01_module_cost_breakdown.md` |
| 训练方案 | `reports/rsi_rl_training_plan_v1.md` |
| 扩量方案 | `reports/rlvr_qa_scaleup_plan_v1.md` |
| MuMA 复盘 | `reports/rsi_v1_batch1_report.md`、`reports/qa_generation_postmortem.md` |
| 数据源调查 | `reports/video_pool_audit.md`、`reports/video_retrieval_mini_research.md` |
| SIV-Bench 协议 | `reports/benchmark_reference_v1.md`、`sivbench_reports/*.md` |

## 附录 B：本报告未能核实的事项清单

| # | 事项 | 原因 | 影响 |
|---|---|---|---|
| 1 | Base / SFT 在 IntentBench / SIV-Bench / MuMA 上的准确率 | 本地只有 790 条 `wrong` 子集，无完整评测结果文件 | 无法报告任何"提升" |
| 2 | SIV-Bench 的任何评测数字 | 只有协议适配代码与离线测试，无运行产物 | 该 benchmark 在本项目里只停留在"准备就绪" |
| 3 | 服务器端是否已收到 `rsi_rl_upload/` | SSH 10.208.57.207:2222 超时；无上传日志 | 上传状态未知 |
| 4 | 4×H100 的实际硬件规格 | 同上 | 训练可行性未验证 |
| 5 | 318 条归因标签的正确性 | 人工确认为 0 | 所有"缺陷画像"都是 Teacher 假设 |
| 6 | 人工抽检的任何比例 | 5 个审核站点累计记录 <20 条 | 自动判定的精确率/召回率未知 |
| 7 | MuMA 前景泄漏检查的最终结果 | `outputs/rsi_v1_leakcheck/fg/` 有提取产物但无比较/校准结果 | Batch 1 的 30 个视频泄漏状态未结 |
| 8 | MIntRec2.0 与 SIV-Bench 的重叠 | 本地无 SIV-Bench 视频 | 无法评估 |
| 9 | 44 条 n-gram 命中的真实风险 | 只做了字符串查看，未逐题人工复核 | 泄漏风险下界未知 |
| 10 | 本报告未列出的其他模型费用明细 | 共享 key 混用 | 只能给出 Gemini 侧的分项 |

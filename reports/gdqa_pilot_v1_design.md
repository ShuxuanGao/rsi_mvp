# Task A：Global 粗粒度归因驱动 QA 生成，对照试验方案

日期：2026-11-24。状态：**方案和配置已就绪，未调用 API，等待批准。**
所有产出一律标记 `teacher_hypothesis`、`human_review_status=pending`、`training_eligible=false`。

## 0. 结论先行

- **做什么：** 在同一批 MIntRec2.0 train 对话上，用同一个 Teacher、同一套核验规则，对比两组出题：
  - Baseline：自由出题。
  - Global：按 neon 诊断的 4 个粗类别定向出题。
- **规模：** 12 段对话 × 2 组 × 每组 4 题，最多 96 题。
- **费用：** 估计 $52 list（约 $13 实扣）。提议上限 $60 list。先跑 1 段 smoke，估计 $4.2 list，上限 $6。
- **需要你批准的事项：** 见 §8。

## 1. 输入（只读）

| 输入 | 路径 | 用途 |
|---|---|---|
| 粗粒度归因 | `outputs/teacher_diagnosis_neon_v1/`（318 条 student_error_candidate） | 只取类别、计数和一句话假设，写进 Global 的槽位说明 |
| 视频池 | `D:/dataset/MIntRec2.0`，`reports/pool_validation/candidates_30.jsonl`，`reports/pilot_review/prereview_notes.json` | 选对话；送入片段与台词 |
| 已有 Pipeline | `prompts/qa_generate_v3.md`、`verify_*_v3.md`、`tools/local_k5.py`、`src/rsi_mvp/teacher.py` | **只复用代码**（Caller、缓存、预算、计费核对），提示词和 schema 全部新建 |
| IntentBench | `D:/dataset/IntentBench/qa.json`，以及已有帧指纹 | **只用于泄漏检查**，不做生成输入 |

## 2. 依据的粗粒度类别 → Global 槽位

类别来自 neon 归因（Teacher 假设，**未经人工确认**）。每组 4 题，Global 组每个槽位对应 1 类：

| 槽位 | 目标类别 | 诊断依据（318 条中） | 构造规则（摘要） |
|---|---|---|---|
| 1 | answer_alignment | option_shortcut 117 条为主类 | 问 why / 信念 / 意图；至少 1 个 true_but_irrelevant 干扰项（场景中真实发生）和 1 个 surface_echo 干扰项（复用原台词）；正确项不得复用台词中的特征词 |
| 2 | audio_cue | audio_understanding 66 条为主类，计次类共 193 条 | 决定性证据在话语内容、语气、停顿或笑声中，画面本身不能决定；带一个 surface_reading 干扰项 |
| 3 | social_inference | social_reasoning 69 条为主类 | 线索容易感知，难点在推理；至少跨 2 句台词或 2 个人 |
| 4 | event_tracking | event_tracking 35 条为主类 | 锚定到某一句、某一人；带一个 wrong_speaker_or_moment 干扰项 |

**不纳入 visual_perception（22 条）。** 它占比最小，而且这个池里的视觉线索很难和语音分开。

**和 MuMA phase-1 范围的关系。** 记忆中 phase 1 是 MuMA-only、Intention + Belief、无音频。本任务明确要求用 MIntRec2.0，所以属于单独的 Task A 试验，**不并入 RSI V1 数据集**。Global 第 2 槽位需要音频，也只在这个试验里出现。

## 3. 选哪些对话（离线，可复现）

规则写在 `configs/gdqa_pilot_v1.yaml` 的 `select:` 中，由 `python tools/gdqa_pilot.py select` 重算并断言：
- 只用官方 train；
- 覆盖率 ≥ 0.5；
- 最长缺口 ≤ 15 s；
- 片段总长 ≤ 80 s，发言 ≤ 25 句，请求 ≤ 22 MB（整段对话一次送入，两组看到的内容完全相同）；
- 排除预审判为 C 档的对话。

结果在 30 段候选中**正好 12 段**，满足 10～20 段的要求：

| 剧 | 对话 | 预审档位 |
|---|---|---|
| BBT | d824、d826 | B、B |
| Friends | d1088、d1146 | A、B |
| Superstore | d729、d195、d185 | B、B、A |
| Superstore（未预审） | d302、d159、d405、d889、d122 | — |

**选择上的限制：**
- 12 段中有 5 段没有经过助手预审。
- 所有预审都**只看了台词，没有看片**。
- local K5 的核查结论是：MIntRec2.0 的讽刺大多是敌意性讽刺，而且常在台词里直接说破。因此预计 text_sufficient 和 explicit_statement 会成为主要拒绝原因。这本身就是试验要测量的结果。

## 4. 两组对照怎么保证公平

| 维度 | 两组是否相同 |
|---|---|
| 对话、片段、台词、送入顺序 | 相同 |
| Teacher（gemini-4-neon）、temperature 0.2、输出上限 | 相同 |
| 生成提示词 | 骨架相同（`gdqa_generate_v1.md`），只替换 `{arm_block}`：baseline 为 `gdqa_arm_baseline_v1.md`，global 为 `gdqa_arm_global_v1.md` 加 4 个槽位 |
| 通用规则（不写台词原话、≥2 条证据、干扰项角色标注、缺口规则） | 相同，**两组都写进骨架** |
| 题数 | 每组 4 个槽位；填不了的槽位进入 `skipped` 并说明原因 |
| 核验调用和判定代码 | 完全相同；核验器看不到所属组别和 target_category |

**一个有意的取舍。** 干扰项角色清单写在通用骨架里，所以 Baseline 也知道 surface_echo 这些角色。这样两组唯一的差别就是"是否按诊断类别定向"，比"有没有干扰项设计"更窄，也更公平。代价是两组差距可能偏小。

## 5. 核验（两组相同，每题 6 次调用）

| 检查 | 方法 | 硬拒绝条件 |
|---|---|---|
| V1a 只给题目和选项 | 文本，2 次，每次按种子打乱选项 | 任一次以 medium/high 置信度答对 |
| V1b 题目、选项加台词 | 文本，2 次，打乱选项 | 两次都以 medium/high 答对，而题目声称需要音频或视觉 |
| V2 盲答 | 全部片段加台词，不给答案 | 答案不同；存在其他可辩护选项；判为无法从片段作答 |
| V3–V5 审计 | 全部片段，逐条核对证据和干扰项角色，判定推理深度、能力、实际考察的类别 | 证据不成立；身份歧义；答案不唯一；依赖缺口；依赖剧集知识；推理深度不是 cross_utterance_tom；能力不符 |
| 代码检查 | — | 选项长度比 > 1.4；选项互为改写；证据 < 2 条或来源单一；自报依赖缺口；复述意图标签 |

**转人工复核（needs_review）的情况：** 正确项与某句台词高度重合；证据落在片段边缘、紧邻缺口；V1a 低置信答对；text_sufficient；审计判定干扰项角色不成立；核验调用失败；IntentBench n-gram 命中。

`cascade: false`：每道题都跑完所有检查，因此每个拒绝维度都有完整统计，代价是多花一些钱。

## 6. 记录哪些指标（`summary.json`，按组）

所需字段和对应位置如下：

| 要求 | 字段 |
|---|---|
| 目标能力 | `capability`、`target_category`，审计判定的 `probes_category`，以及 `target_hit_rate`（仅 Global：审计判定的考察类别是否等于目标类别） |
| 证据位置 | 每题的 `evidence_locations`（台词编号 / 模态 / 片段内时间）、`evidence_near_gap`，以及汇总的 `evidence_modalities` |
| 推理深度 | `depth_tests`（审计分 6 类）、`n_independent_evidence`、`n_evidence_lines`、`cot_steps`、`cross_utterance_tom_rate` |
| 正确性 | `blind_correct_rate`、answer_unique、证据核对结果 |
| 重复率 | `duplicate_rate`：同一对话、同一组内，题干加正确项的实词 Jaccard > 0.6 |
| 拒绝原因 | `hard_reasons`（逐条）、`hard_reason_dimension`（按维度：shortcut / modality / correctness / evidence / tom / gap / label / format / outside_knowledge），以及 `slots_skipped` 和 `skipped_slots.json` 中的跳过原因 |
| 文本捷径 | `text_qonly_any_correct_rate`、`text_transcript_all_correct_rate` |

**判断 Global 是否有效（提议的读法，不是门槛）：**
- Global 的 auto_accepted 数不低于 Baseline；
- Global 的 `target_hit_rate` 明显高于 Baseline 中同类题的自然占比；
- 两组拒绝原因的构成不同，例如 Global 的 audio_cue 槽位是否更少出现 text_sufficient；
- 每类槽位单独的成功率：哪类在 MIntRec2.0 上做不出来，比总数更有用。

12 段 × 4 题的样本很小，只能看方向，不能做显著性结论。

## 7. 授权、泄漏、模型配置与预算检查

| 项目 | 结果 | 状态 |
|---|---|---|
| MIntRec2.0 授权 | README 写 CC-BY-SA-4.0，但素材来自三部商业剧集（Superstore、BBT、Friends）。用它生成的训练数据能否使用，以及 ShareAlike 是否传递到派生数据，**未确认** | ⚠ 需要你或课题组确认。本试验产出都是 `training_eligible=false` |
| IntentBench 授权 | CC-BY-NC-ND-4.0。本方案只用它做泄漏比对，不生成、不改编 | ✓ |
| 不使用 IntentBench 题目和视频 | 生成和核验的输入只有 MIntRec2.0 片段和台词。Global 槽位文本是我自己写的类别说明和计数，不含任何 IntentBench 题干、选项、视频名或案例描述 | ✓（代码层面：生成输入里没有读取 IntentBench 的路径） |
| 视频重叠 | IntentBench 来源是 SocialIQ 300、MDPE 200、EMER 133 段视频，没有这三部剧。已对 12 段对话的全部片段做逐秒帧指纹比对 | 结果见 §7.1 |
| 文本泄漏 | 生成后，题干和选项与 IntentBench 全部题目做 6-gram 比对；命中即转人工 | 运行时自动执行 |
| 数据划分 | 只用 train；MIntRec2.0 官方划分没有按集隔离，这只影响将来用它的 dev/test 做评测 | ✓ |
| 模型调用配置 | gemini-4-neon，`/v1beta` 原生接口，temperature 0.2，输出上限 16384（生成 32768），3 次重试；原始片段 inline 送入，不重编码 | ✓ |
| API key | `RSI_TEACHER_API_KEY` 为空，会回退到 `ANTHROPIC_API_KEY`。这是和其他人共用的 key | ⚠ 请确认可以用这个 key |
| 预算 | 硬上限按 list 价：smoke $6、pilot $60；调用次数和 token 都有上限；MAX_TOKENS 截断的尝试也计费（沿用 NeonBudget）；计费核对比值超出 [0.8, 1.25] 就停；网关剩余额度低于 $300 就停 | ✓ 数值需要批准 |
| 不改原始 Pipeline | 新增 6 个 prompt、4 个 schema、1 个配置、1 个脚本；已有文件只读 | ✓ |

### 7.1 帧重叠检查结果

见 `outputs/gdqa_pilot_v1/leak_frames.json`。

- 12 段对话共 176 个片段：122 个做了逐秒帧指纹比对，与 627 个 IntentBench 视频**没有发现重叠**。
- 54 个片段短于 2 s，无法检查。
- 参数与 local K5 相同：dHash 汉明距离 ≤ 20/144，颜色 MAE ≤ 12，连续 ≥ 2 s。
- 限制：每秒只取 1 帧；重新编码或裁切过的副本可能漏检。
- 另外，IntentBench 的三个来源（SocialIQ、MDPE、EMER）都不包含这三部剧，所以视频重叠的先验风险本来就低。

## 8. 需要你批准的事项

1. **授权：** MIntRec2.0 的商业剧集素材，在本试验中仅作研究评估（不进训练集），是否可以？
2. **Key 和预算：** 使用共用的 `ANTHROPIC_API_KEY`。先跑 smoke（d185，上限 $6 list），看结果后再决定是否跑 pilot（12 段，上限 $60 list，约 $15 实扣）。
3. **设计取舍，任选其一保持或修改：**
   - 每组 4 题（任务允许 3～5 题）；
   - 不做 visual_perception 槽位；
   - 干扰项角色清单两组共用；
   - 核验不级联（每题 6 次调用都跑）。改成级联可以省约 30–40%，但拒绝统计会不完整。

批准后的命令：

```
python tools/gdqa_pilot.py run --run smoke --approved
python tools/gdqa_pilot.py run --run pilot --approved    # smoke 复核之后
```

## 9. 文件

| 文件 | 说明 |
|---|---|
| `configs/gdqa_pilot_v1.yaml` | 全部参数：选择规则、槽位、核验阈值、预算 |
| `tools/gdqa_pilot.py` | `select` / `leakcheck` / `estimate` / `selftest`（离线）；`run`（需要 `--approved`）；`score`（离线，可重跑） |
| `prompts/gdqa_generate_v1.md`、`gdqa_arm_baseline_v1.md`、`gdqa_arm_global_v1.md` | 生成骨架和两组的任务块 |
| `prompts/gdqa_text_v1.md`、`gdqa_blind_v1.md`、`gdqa_audit_v1.md` | 核验 |
| `schemas/gdqa_qa_v1`、`gdqa_text_v1`、`gdqa_blind_v1`、`gdqa_audit_v1` | 输出结构 |
| `outputs/gdqa_pilot_v1/selection.json` | 30 段候选逐段的入选或排除原因 |
| `outputs/gdqa_pilot_v1/estimate.json` | 费用估计及假设 |
| `outputs/gdqa_pilot_v1/mock_selftest/` | 模拟 Teacher 的端到端自检（数据无意义，只验证链路） |
| `outputs/gdqa_pilot_v1/leak_frames.json` | 帧重叠检查 |

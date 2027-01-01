# RSI 错误诊断与能力归因：实现、统计与真实案例复盘

> 复盘日期：2026-12-01  
> 核心运行：`outputs/teacher_diagnosis_neon_v1/`（790 条 Student bad cases；Teacher=`gemini-4-neon`）  
> 性质：离线读取现有代码、Prompt、配置、JSON/JSONL 和本地视频；未调用 API、未重新推理、未使用 GPU。  
> **重要口径**：全文将 attribution 称为 **Teacher 诊断假设**，不是已验证的 Student 内部失败机制；将 benchmark defect 称为“疑似”，不是已证实的数据错误。

## 0. 数据链路、版本与可核实范围

本报告以 2026-11-23 的 neon 重诊断为主，因为这是唯一完成 blind 790/790、text-only 790/790、attribution 318/318 的运行。主要来源：

- 原始错误记录：`outputs/intentbench_defects_v2/diagnosis_records.jsonl`（790 行）
- 运行配置：`configs/teacher_diagnosis_neon.yaml`；冻结副本信息：`outputs/teacher_diagnosis_neon_v1/run_config.json`
- 多模态盲答：`outputs/teacher_diagnosis_neon_v1/blind_answers.jsonl`（790 行）
- 纯文本盲答：`outputs/teacher_diagnosis_neon_v1/text_only_answers.jsonl`（790 行）
- 归因：`outputs/teacher_diagnosis_neon_v1/attribution_results.jsonl`（318 行）
- triage：`outputs/teacher_diagnosis_neon_v1/triage_results.jsonl`（790 行）
- 汇总：`outputs/teacher_diagnosis_neon_v1/summary_statistics.json`
- 请求元数据与原始响应：`requests.jsonl`、`raw_responses.jsonl`
- 主执行代码：`tools/teacher_diagnosis_neon.py`，复用 `tools/teacher_diagnosis_v2.py`

### 0.1 Student 输出有什么、没有什么

`source_record` 保留 `raw_output`，但它不是 chain-of-thought。790 条中 613 条长度为 1、172 条长度为 2，最长只有 `A, B, C, D`（10 字符）；典型值为 `"A"`、`"A."`。因此：

- 可核实：Student 最终选项 `prediction`、原始短输出 `raw_output`；
- **不可核实**：Student 看了哪些帧、听到了哪些词、实际推理步骤、内部注意力或因果机制；
- attribution Prompt 只收到 Student 的最终选择，不收到 Student reasoning（`tools/teacher_diagnosis_neon.py:278-282`）。

### 0.2 原始视频可访问性与关键帧

790 条记录的本地视频路径存在；neon manifest 也校验过文件 hash。为组会展示提取了六张已有视频帧（仅 CPU ffmpeg 解码；未重跑模型）：

- `reports/assets/failure_attribution_cases/AciwXaRfh3k_q1_3_031.0s.jpg`（场景辅助）
- `reports/assets/failure_attribution_cases/AciwXaRfh3k_q1_3_033.0s.jpg`（31–34.5s 证据窗内）
- `reports/assets/failure_attribution_cases/QHGeDg6XX6U_q3_0_024.0s.jpg`（场景辅助）
- `reports/assets/failure_attribution_cases/QHGeDg6XX6U_q3_0_047.0s.jpg`（42–54.5s scam 转述证据窗内）
- `reports/assets/failure_attribution_cases/mO8TK-QaIf8_q4_6_015.0s.jpg`（场景辅助）
- `reports/assets/failure_attribution_cases/mO8TK-QaIf8_q4_6_045.5s.jpg`（44–47.5s 困惑反应证据窗内）

注意：单帧只能辅助核对人物、姿态和场景，不能验证语气、台词或时序；时间戳应结合原视频播放。

---

## 1. 初始错误归因框架

### 1.1 设计目的与最初三层假设

项目技术报告把启动时的理论假设概括为递进三层（`reports/rsi_pipeline_technical_report_v1.md:173-177`）：

1. **Visual Perception / 视觉接收器**：是否看清表情、动作、人物、物体；受到分辨率、采样、遮挡、光照影响。
2. **Video Understanding / 视频理解**：是否理解人物、事件、动作、先后关系和人物对应。
3. **Social Reasoning / 社会心智推理**：在感知和事件理解基本正确后，是否正确推断 intention、belief、emotion、relationship、social norm。

但必须指出：仓库中没有找到一个把这三个英文名称写成可执行 enum 的初始 Prompt/Schema。它更像**研究设计假设**。最早可核实的实际 V1 Prompt 已经不是严格三类，而是五个主标签：

```text
visual_perception
 audio_understanding
 event_tracking
 social_reasoning
 unknown
```

来源：`prompts/teacher_diagnosis.md:6-11`；Schema：`schemas/teacher_diagnosis.schema.json` 的 `primary_category`。这意味着“后续从三类扩为六类”的准确版本史应写成：

> 理论叙事为三层；首个可运行 V1 已将中间层拆成 audio + event tracking，并加 unknown（五类）；blind/attribute V2 再加入 option_shortcut，形成最终六类。

V1 的 30-case pilot 又用一个**展示层分组**把 `visual_perception/audio_understanding/event_tracking` 合并为 `perception`，把 GT 不支持、unknown、uncertain 合并为 `gt_ambiguous_or_insufficient`（`tools/summarize_teacher_pilot.py:1-29`）。该 reading aid 容易被误读成“代码仍按三类运行”，实际上不是。

### 1.2 V1 Prompt 如何定义能力

`prompts/teacher_diagnosis.md:6-19` 的核心原文：

```text
- visual_perception: the Student misread something visible: facial expression,
  gesture, posture, who is on screen, an object, on-screen text.
- audio_understanding: the Student misheard or ignored speech content, tone of voice,
  prosody, laughter, music or other sounds that decide the answer.
- event_tracking: the Student lost track of what happened when: wrong time window,
  wrong order, wrong speaker/turn, confusing two moments or two people.
- social_reasoning: perception is adequate but the Student drew the wrong inference
  about intent, emotion, belief, relationship or social norm.
- unknown: the video does not let you tell which ... caused the error, or the GT is
  not supported so the "error" may not be a Student error.
```

同时要求：证据必须带时间窗；observation 与 interpretation 分开；如果 GT 错误/歧义，通常应选 unknown；诊断只是 human-review hypothesis，高置信度仅用于“证据本身决定类别”的情况（`prompts/teacher_diagnosis.md:13-19`）。

V1 直接把**视频、GT、Student prediction、Student raw output**同时交给 Teacher（`prompts/teacher_diagnosis.md:23-45`），还写了“先独立判断再看 GT”，但字段已经在同一请求中，无法技术上保证 Teacher 真正先盲答。这导致 GT anchoring 风险；30-case v2 go/no-go 报告记录 V1 与 GT 一致 22/30，而真正 blind 只一致 18/30（`reports/teacher_diagnosis_v2_go_nogo.md:12-17`）。这正是后续拆分 blind 与 attribution 的原因。

### 1.3 为什么形成最终六类

可从版本差分确认两次结构变化：

1. 初始三层中的“Video Understanding”太粗，实际错误需要区分：
   - 声音/台词/语气：`audio_understanding`；
   - 时间窗、顺序、说话人和人物错配：`event_tracking`。
2. V1 pilot 的真实理由反复出现“选了视频中真实出现、但不回答题目”的现象。例如 pilot review 文本描述 Student 因字面主题词、可见动作或某句台词而选了不回答 why/how 的选项。V2 遂加入 `option_shortcut`。`reports/teacher_diagnosis_v2_go_nogo.md:25` 还指出：对 GT 问题样本做 attribution 会产生误导性的 option_shortcut，因此 full run 只归因 triage 后的 Student-error candidates。
3. 无法从 frozen evidence 区分时保留 `unknown`，避免强制归因。

因此，六类不是互斥的“人类能力本体论”，而是对当前 MCQ 错误现象的 operational taxonomy。

### 1.4 最终六类：定义、判定条件与区分标准

最终原文位于 `prompts/teacher_attribution_v2.md:6-18`，Schema 位于 `schemas/teacher_attribution_v2.schema.json`：

| 主标签 | Prompt 定义 | 操作性判定 | 与邻类区分 |
|---|---|---|---|
| `visual_perception` | misread visible expression/gesture/gaze/posture/person/object | 决定性差异是可见事实，Student 选项与冻结视觉证据冲突 | 若“看到了表情但误推情绪”更偏 social；若看错时间段更偏 event |
| `audio_understanding` | missed/misheard speech, tone, laughter, sound | 关键台词、说话方式或声音事件决定答案 | “听懂台词但误推意图”更偏 social；错说话人/轮次更偏 event |
| `event_tracking` | wrong window/order/speaker/turn; confused moments/people | Student 选项对应另一个真实时刻、人物或事件 | 它不是一般“视频理解”或动作识别；必须有时间/实体绑定错误假设 |
| `social_reasoning` | perception adequate, wrong inference re intent/emotion/belief/relationship/norm | frozen observations基本足够，但从事实到心智/规范结论的映射错 | 感知证据本身遗漏应标 visual/audio；时段错标 event |
| `option_shortcut` | picked surface words/topic summary/visible action that does not answer question | Student 选项与场景局部事实或题面字词高度重合，但答非所问 | 与 text-only shortcut 不同：这里是对 Student **错误选项**的机制假设 |
| `unknown` | frozen evidence does not decide between categories | 至少两个机制同样合理，或冻结 evidence 没覆盖需要核查的时段 | 不是“无错误”，而是 attribution 不可识别 |

Schema 约束：`primary_category` 恰好一个；`secondary_categories` 可多选但不能含 unknown，且验证器禁止重复 primary（`tools/teacher_diagnosis_v2.py:257-270`）。除 unknown 外必须至少一个 `evidence_ref`；引用必须落在 blind evidence 数组范围内。

### 1.5 五类 fine-grained capability

Prompt 只给出标签名称，没有更详细的形式化定义（`prompts/teacher_attribution_v2.md:17`）；以下是根据 Prompt 语义和实际案例归纳的**操作释义**，不是额外代码规则：

| 标签 | 操作释义 | 本报告真实案例 |
|---|---|---|
| `belief` | 推断人物认为何事为真、是否相信/信任某人或说法 | `QHGeDg6XX6U_q3_0`（是否信任公司老板）；`mO8TK-QaIf8_q4_6` |
| `knowledge` | 推断人物知道/不知道什么、信息是否被掌握 | `0djStqAuc_E_q6_0`（司机是否预先知道安排）；`mO8TK-QaIf8_q4_6` |
| `intention` | 推断动作/表达的即时目的 | `EC77tcJZIdU_q3_0`（高音为了让节目更有趣）；`VNM7Z7hir_I_q5_9` |
| `emotion` | 推断情绪或态度 | `AciwXaRfh3k_q1_3`（frustrated）；`B5ltukfhtw8_q6_0` |
| `social_goal` | 更高层互动目标，如娱乐观众、维持关系、合作/阻碍 | `EC77tcJZIdU_q3_0` |

标签是 optional、可为空、可多选；318 条中 236 条至少一个，计数为 emotion 144、intention 82、belief 45、social_goal 29、knowledge 13。它们同样是 Teacher tags，未经过独立机制验证。

### 1.6 局限性

- 理论三层的原始设计文档在仓库中无法进一步核实；能核实的是后来的技术报告和最早可执行五类 Prompt。
- 类别之间并非可观测的互斥变量；同一输出可以有多种解释，primary 只是 Teacher 排序。
- Student 没有 reasoning，故“misheard”“latched onto”“failed to infer”等都是反事实诊断语言，不是内部状态观测。
- fine-grained 标签没有独立 schema-level 定义、判定阈值或人工标注指南。


---

## 2. 错误诊断流程

## 2.1 Multimodal Blind Answer

### 设计目的

把 GT 和 Student 信息从第一次判断中物理移除，减少答案锚定；让 Teacher 先独立判断视频支持哪个选项，并冻结可引用的时序证据。该阶段不是“解释 Student”，而是建立后续 triage 的第三方参照。

### 实际输入与视频传入

`do_blind()` 明确只填入 `video_id`、duration、question、options 和 JSON schema；注释写明“no GT, no Student, no old Teacher output”（`tools/teacher_diagnosis_neon.py:215-242`）。请求附带：

```python
[Media("video", vinfo["sent_path"], "video/mp4")]
```

配置 `inline_limit_mb: 30`，最大输入视频约 28 MB，所以 neon 全部 790 条均发送原始 MP4、`media.derived=false`，没有由本地代码重编码。`run_config.json` 冻结说明为：original IntentBench MP4 (H.264 + AAC) inline base64；**包含音频**；本地未抽帧、未指定 fps 或 mediaResolution，视频采样由 API 默认处理（写入逻辑 `tools/teacher_diagnosis_neon.py:590-596`；超限时才由 `tools/teacher_diagnosis_v2.py:168-185` 缩到 480p 并保留 AAC）。

### 实际 Prompt 核心内容

完整 Prompt：`prompts/teacher_blind_answer_v3.md:1-27`。核心原文：

```text
You answer ... by watching and listening to the full video (visual frames and audio track).
You have no answer key. Judge every option against the video on its own merits.

1. Every evidence item cites a time window ... states only what is directly seen or heard.
2. Mark observability honestly: clear / partial / unclear. Do not invent content.
3. Assess every option: supported / partially_supported / contradicted / not_addressed.
4. answer is the single best option letter. Use "none" ... "multiple" ...
6. answer_confidence: "high" only if the cited evidence alone rules out every other option.
8. evidence holds only direct observations. Put inferences ... in reasoning,
   mark each inferential step as "inference:"; cite evidence by index.
9. uncertainty states what you could not perceive or what could change the answer.
```

### 代码逻辑与校验

- 填 Prompt、挂视频：`tools/teacher_diagnosis_neon.py:215-242`
- 若模型返回 option text 而非字母，`letter_of()`/`normalise_options()` 可归一化（`:50-89`）；本次 790 条实际 `option_labels_normalised_cases=0`。
- `blind_validator()` 检查 schema、时间戳范围、合法 answer、answer 必须在 defensible_options、option assessment 必须覆盖全部选项（`tools/teacher_diagnosis_v2.py:229-248`）。
- 原始模型字符串和解析结构均保留为 `raw_output`/`blind`；请求日志保存媒体 hash、tokens、finish_reason，但不重复保存整个 Prompt 文本（模板+输入记录可重建）。

### 输出结构

Schema：`schemas/teacher_blind_answer_v3.schema.json`。九个必填字段：

```json
{
  "question_moment": {"start_s": 0, "end_s": 0, "description": "..."},
  "evidence": [{
    "start_s": 0, "end_s": 0,
    "modality": "visual|audio|visual+audio",
    "observation": "direct observation",
    "observability": "clear|partial|unclear",
    "relevant_options": ["A"]
  }],
  "option_assessment": [{"option":"A", "verdict":"supported|...", "reason":"..."}],
  "answer": "A|none|multiple",
  "defensible_options": ["A"],
  "answer_confidence": "low|medium|high",
  "option_defects": [{"type":"duplicate_options|non_answer_option|wrong_entity|unclear_question|other", "options":["A"], "detail":"..."}],
  "reasoning": "...",
  "uncertainty": "..."
}
```

### 真实案例 1：`mO8TK-QaIf8_q4_6`（完整输入/输出摘要）

原始路径：输入 `diagnosis_records.jsonl:550`；blind `blind_answers.jsonl:626`；原视频 `D:\dataset\IntentBench\videos\mO8TK-QaIf8_trimmed-out.mp4`。

**输入**：

- Q: `Why does the guy in the grey sweatshirt seem confused?`
- A. Because he does not understand how or why people become transgender.
- B. He seems to be a little bewildered.
- C. No, his expressions show that he is puzzled.
- D. He is confused by the question
- blind 请求中不含 GT=A、Student=D。

**输出**：Teacher=A，defensible=[A]，high。冻结证据：

- 31.0–41.0s visual+audio：男生提出“跨性别来自成长环境”的解释；
- 41.0–44.0s audio：采访者指出 Jenner 并非如此成长——这是反驳陈述，不是问题；
- 44.0–47.5s visual+audio：男生睁大眼、前倾并说 `That just confuses the crap out of me`；
- 47.5–52.5s：同伴说她也不知道答案。

reasoning 判断 A 给出困惑的**原因**，D 把反驳陈述错说成“问题”，B/C 只复述困惑。option defects 标记 B/C 为 `non_answer_option`。关键帧：`reports/assets/failure_attribution_cases/mO8TK-QaIf8_q4_6_015.0s.jpg` 仅展示人物/场景；决定性证据实际在 31–52.5s，组会应直接播放该时间段。

### 真实案例 2：`AciwXaRfh3k_q1_3`

路径：输入 `diagnosis_records.jsonl:126`；blind `blind_answers.jsonl:141`；视频 `AciwXaRfh3k_trimmed-out.mp4`。

**输入**：Q=`How does the man in the green tie feel?`；A 是一整段“他在找借口、把投票归因于刚进参议院”，B=`He feels frustrated.`，C confident，D happy。GT/Student 对 blind 隐藏。

**输出**：Teacher=B，defensible=[B]，medium。证据包括 9–15.5s 男子反复说自己刚进 Senate；26.5–31s 被打断后举手、抿嘴；31–34.5s 提高语调说 `I think you're being a little rough`。reasoning 同时承认 A 描述了真实行为，但 A 不回答 feeling。uncertainty 说明更精确的情绪也可能是 defensive/flustered/annoyed。截图：`reports/assets/failure_attribution_cases/AciwXaRfh3k_q1_3_031.0s.jpg`；由于 31s 镜头切到主持人，单帧不足以核查目标人物，正好说明时间窗需播放而非只截帧。

### 局限性

- “blind”只意味着无 GT/Student，不意味着 Teacher 独立于模型预训练知识或选项写作偏差。
- 时间戳、observability、confidence 都是同一 Teacher 自报；本次没有逐条人工验证。
- API 内部视频采样不可见；“发送完整视频”不等于模型逐帧无损处理。
- Teacher 盲答错时，后续 triage/attribution 会继承该错误。

## 2.2 Text-only Answer

### 设计目的与实际输入

只输入原始 question、按原顺序拼接的 options、schema；无视频、无音频、无 GT、无 Student（`tools/teacher_diagnosis_neon.py:245-266`）。**没有打乱选项**；因此可能利用位置、长度、措辞、语法、模板和答案生成痕迹。

Prompt 全文极短（`prompts/teacher_text_only.md:1-12`）：

```text
You answer a multiple-choice question about a video you cannot see or hear.
Use only the wording of the question and options.
This measures how much the options alone give away.
```

输出 Schema（`schemas/teacher_text_only.schema.json`）：

```json
{"answer":"A", "confidence":"low|medium|high", "reason":"..."}
```

validator 只校验 JSON schema 和合法选项字母（`tools/teacher_diagnosis_v2.py:251-254`）。因此这里的“正确”严格说是 `text_only_answer == GT`，不是经视频验证的 correctness。

### 代码如何标 shortcut risk

report 阶段定义（`tools/teacher_diagnosis_neon.py:474-479`）：

```python
text_only_eq_gt = (text_only_answer == ground_truth)
language_shortcut_risk = text_only_eq_gt and confidence in ("medium", "high")
```

这是风险信号，不证明题目泄漏，更不证明 Student 使用同一捷径。

### 真实案例：仅题干和选项即可对上 GT

`mO8TK-QaIf8_q4_6`：GT=A，text-only=A/high。理由原文：A 以 `Because` 直接回答 why，并给出具体原因；B/C 仅复述困惑，D 是 tautological/generic。这里 Q-only 成功明显来自答案语法与完整性。路径：`text_only_answers.jsonl:622`。

另一个更强的模板痕迹例：`wu9D9hdwOQ8_q7_3`，Q=`Describe the tone ... at 0:07`，GT=B，text-only=B/high；理由指出 B 唯一重复 subject 和 timestamp，D 还有性别错误，A/C 近义。路径：`text_only_answers.jsonl:759`。

### 真实案例：题干和选项不足以正确作答

`AciwXaRfh3k_q1_3`：GT=B，但 text-only=A/high。模型认为 A “异常长且超具体、像人工写的正确项”；实际 blind 判 A 虽贴合视频却答非所问，B 才回答 feeling。路径：`text_only_answers.jsonl:138`。

`QHGeDg6XX6U_q3_0`：GT=D，但 text-only=C/medium。模型因 C 唯一完整复述 question 的人物与公司老板、且负面语义突出而猜 C；视频台词中“老板让他打破管道”“I think they're scamming you”更支持 distrust/bad intentions（D）。路径：`text_only_answers.jsonl:347`。

### option_shortcut 与 Q-only shortcut 不是同一问题

- **Student `option_shortcut`**：attribution Prompt 根据 Student 已经选错的选项，假设其抓住了 surface words/topic summary/visible action，但没有回答所问。它需要 frozen video evidence 作对照。
- **Teacher Q-only 正确**：Teacher 在完全无视频时，凭问题/选项写作痕迹与 GT 恰好一致；代码命名为 `language_shortcut_risk`。它不直接归因 Student。

两者可能共现，也可能相反。例如 Aciw：Student 与 Q-only Teacher 都选 A，但 A 实际是“视频中真实、却答非所问”；而候选中 `option_shortcut` 117 条只有 100 条 Q-only=GT，说明标签和 Q-only probe 不等价。

### 局限性

- 未打乱选项，因此不能分离内容捷径与位置偏差。
- 同一 Teacher 既做 video blind 又做 Q-only；两者相关误差不是独立评审。
- confidence 只是模型自报。
- Q-only=GT 可能是常识推断、合理语言理解、选项质量差或偶然命中；不能自动称为 leakage。


## 2.3 Failure Attribution

### 设计目的与实际输入

只对 triage=`student_error_candidate` 的样本运行。它不重新看视频，而接收：

- question、完整 options；
- blind answer、defensible options、question moment；
- blind 的 frozen evidence（索引、时间窗、modality、observability、observation）；
- 对每个选项的 blind assessment；
- GT 与 Student prediction。

它**不接收** Student reasoning，也不接收 text-only answer；代码见 `tools/teacher_diagnosis_neon.py:269-293`。请求日志中 attribution 的 `media=[]`，例如 `mO8TK...` 的 `requests.jsonl:1033`。

### 实际 Prompt

`prompts/teacher_attribution_v2.md:1-40` 核心：

```text
An independent Teacher pass has already watched the video WITHOUT seeing the answer key
and produced frozen evidence and a blind answer. You do not see the video.
Use only the frozen evidence; do not add new observations.
If the frozen evidence is not enough to decide, choose "unknown".

1. Cite frozen evidence by its index in evidence_refs.
2. Your output is a hypothesis for human review. Use confidence "high" only if
   the cited evidence alone decides the category.
3. fine_grained_capabilities ... add belief, knowledge, intention, emotion or social_goal
   only when the cited evidence shows the question hinges on that mental state.
4. List concrete checks a human reviewer should perform, with time windows ...
```

### 输出 Schema 与代码记录

Schema：`schemas/teacher_attribution_v2.schema.json`：

```json
{
  "primary_category": "one of six",
  "secondary_categories": ["zero or more non-unknown categories"],
  "evidence_refs": [0, 1],
  "student_error_hypothesis": "...",
  "confidence": "low|medium|high",
  "human_verification_items": [{"check":"...", "start_s":0, "end_s":1}],
  "fine_grained_capabilities": ["belief|knowledge|intention|emotion|social_goal"]
}
```

外层记录强制加入：

```json
{"teacher_status":"teacher_hypothesis",
 "human_review_status":"pending",
 "confirmed":false}
```

见 `tools/teacher_diagnosis_neon.py:286-293`。`attr_validator()` 检查 evidence ref 范围、非 unknown 必须引用证据、primary 不得重复于 secondary、人审时间戳合法（`tools/teacher_diagnosis_v2.py:257-270`）。

### 如何从错误答案推断能力缺陷

实际并没有因果干预或读取模型内部状态。Teacher 做的是**最佳解释式推断**：比较 GT 与 Student 选项分别对应 frozen evidence 的哪一部分，然后根据差异类型选主类；其他可能机制放 secondary；无法区分则 unknown；最后列出需人工核查的时间窗。

例 `mO8TK-QaIf8_q4_6`：primary=`audio_understanding`，secondary=`social_reasoning, option_shortcut`，fine=`knowledge, belief`，confidence=medium。假设是 Student 没处理 31–47.5s 的完整语音链，尤其把 audio-only 的反驳陈述错当“question”，于是选 D。这里“missed speech”仍是**假设**；Student 也可能听到了但语言推理失败。

### 真实 attribution 案例：`AciwXaRfh3k_q1_3`

- GT=B；Student=A；blind=B/medium，唯一 defensible B。
- primary=`option_shortcut`；secondary=`social_reasoning`；fine=`emotion`；refs=[1,2,3,4]；confidence=high。
- hypothesis：A 精确复述男子反复说“刚进 Senate”的内容，是 topic/action summary，却不回答 `How ... feel?`；B 由抿嘴、打断、举手和 `being a little rough` 支持。
- 人审检查窗：9–15.5s（A 的表层匹配）、26.5–31s（表情/手势）、31–34.5s（语调和抱怨）。
- 原始 attribution：`attribution_results.jsonl:54`。

但历史人工审核（`outputs/badcase_review_zh_v1/human_review.jsonl`）对这个样本 blind 选 A/high，标 `other_option_defensible=[A]`、`student_choice_defensible=yes`。这直接显示 Teacher high-confidence attribution 并非定论。

### 真实 attribution 案例：`o7Ax6SRTGks_q4_6`

- Q：女孩如何反应手上的染料；GT=C brush it off；Student=A（觉得另一女人挣扎很好笑）；blind=C/high。
- frozen evidence：29–30s 一秒手部特写和 calm `Oh`；30–32s 继续揉材料并说 `It's for art`。
- primary=`unknown`；secondary=`event_tracking,audio_understanding,visual_perception`；fine=`emotion`；confidence=low。
- hypothesis 明确承认：冻结证据只能说明 A 无关，无法判断 Student 是看错时段、漏掉一秒特写、漏听台词还是任意选择。
- 路径：输入 `diagnosis_records.jsonl:583`；blind `:658`；attribution `:265`。

这是实现上最诚实的一类输出，也说明 attribution 不等于 mechanism verification。

### 究竟是“验证真实失败机制”还是“Teacher 诊断假设”？

结论：**目前只是受证据约束的 Teacher 诊断假设。** 理由：

1. 代码显式写 `teacher_hypothesis / confirmed=false / pending`。
2. 无 Student reasoning、activations、attention、逐模态干预或 counterfactual rerun。
3. attribution 不重新看视频，只继承同一 Teacher 的 frozen evidence。
4. primary/secondary 是语言模型对错误现象的解释，不是对 Student 内部过程的测量。
5. 部分历史人工审核与 Teacher 相冲突。

它验证的最强命题是：“在 Teacher 盲答与证据被接受的前提下，Student 最终选择与某类错误模式相容。”若要升级为机制证据，需要 Student 侧 text-only/audio-only/video-only、时间窗遮蔽、选项改写/重排、说话人或关键证据 knockout，以及答对题对照组。

## 2.4 Triage

### 设计目的

先判断一条 benchmark-level mismatch 是否足以进入 Student attribution，避免把 GT 歧义、题目缺陷或 Teacher 不确定性强行归因给 Student。Teacher 产生 blind 字段；最终 verdict 是**离线确定性代码规则**，不是 Teacher 直接输出。

### 六类规则与优先级

源码：`tools/teacher_diagnosis_neon.py:101-123`。等价决策树：

```text
if blind result missing:
    api_or_parse_failure                 # 本次最终 0 条；不属于用户列出的六类
elif Student prediction 不是单一字母:
    needs_human_review
elif blind.option_defects 中 GT option 被标为
     duplicate_options/non_answer_option/wrong_entity:
    benchmark_defect_suspected
elif blind.answer == none OR blind confidence == low:
    evidence_insufficient
elif GT not in blind.defensible_options:
    teacher_gt_disagree
elif Student prediction in blind.defensible_options:
    gt_ambiguous
elif blind.answer == multiple OR len(defensible_options) > 1:
    gt_ambiguous
else:
    student_error_candidate
```

**重要优先级细节**：代码实际先检查多字母 Student，再检查 GT option defect，再检查 low confidence。因此即使 Teacher 给出具体答案，只要 confidence=low，也进入 evidence_insufficient；而 GT option 命中三种 defect 会优先于 low confidence。`unclear_question` 和 `other` 本身不会触发 benchmark defect；只有三种硬 defect 且 `options` 包含 GT 才触发。

### 哪些由 Teacher、哪些由代码完成

- Teacher：blind answer、defensible options、confidence、option defects、evidence、reasoning。
- 代码：Student 是否单字母；GT/Student 是否属于 defensible；按上述顺序输出 triage 与理由。
- attribution Teacher：只对代码已判 `student_error_candidate` 的 318 条调用。

### 三方关系

- Teacher 唯一支持 GT、Student 不可辩护 → candidate。
- Teacher 同时接受 GT 与 Student → ambiguous。
- Teacher 不接受 GT → disagree（但不代表 GT 已错）。
- Teacher 低置信/none → insufficient。
- 题面 hard defect 命中 GT → suspected benchmark defect。
- Student 输出不是单选 → human review，无论其是否含 GT。

### 六类真实案例

1. **`student_error_candidate` — `mO8TK-QaIf8_q4_6`**  
   GT=A，Student=D，Teacher=A/high、defensible=[A]；故进入 candidate。路径：`triage_results.jsonl:628`。如上，Teacher 认为 D 把“反驳陈述”误作问题。

2. **`gt_ambiguous` — `-QQ0Lv4_--4_q13_0`**  
   Q：男人对女人初步评价的反应；GT=B surprised and disappointed，Student=D surprised but not angered。Teacher=D/medium、defensible=[D,B]：短暂笑容消失可支持 mild disappointment，但平静点头和 `Okay, cool` 也支持 not angered。代码因为 Student D 在 defensible 中判 ambiguous。路径：输入 `diagnosis_records.jsonl:5`；blind `:6`；triage `:6`。

3. **`teacher_gt_disagree` — `-Lp96hoSUC8_q2_0`**  
   GT=B “heavily offending”，Student=D sarcastic；Teacher=D/medium、defensible=[D]，认为是 affectionate roasting，不支持 GT。代码只说明 Teacher 与 GT 分歧，**不能推出 GT 错**。路径：triage `:2`。

4. **`benchmark_defect_suspected` — `-Lp96hoSUC8_q1_0`**  
   Q 错把“希望某个经纪人没有打电话向助理套节目内容”泛化为“不想让 people call him”；Teacher 虽勉强选 D/low，但把全体 options 标 wrong_entity，GT D 也在其中。hard defect 优先，故 suspected。路径：blind `:1`；triage `:1`。

5. **`evidence_insufficient` — `-Lp96hoSUC8_q3_9`**  
   Q 问戴眼镜男人是否觉得另一男人 enjoyable；A amusing、B hilarious、C humorous 近义，Teacher=`multiple`/low、defensible=[A,B,C]，并标 duplicate。因为 duplicate defect 没包含 GT D，未触发 benchmark defect；随后 low confidence 触发 insufficient。路径：triage `:3`。这也暴露规则边界：题目明显有选项质量问题，却因 defect 未挂到 GT 而归 insufficient。

6. **`needs_human_review` — `6kYu7-5EyU8_q2_0`**  
   GT=D、Teacher=D/high，但 Student raw=`B, C, D`，不是单字母；第一项规则判 human review。路径：输入 `:95`；blind `:101`；triage `:106`。

### 局限性

- `teacher_gt_disagree` 是分歧，不是数据错误。
- `benchmark_defect_suspected` 依赖 Teacher 自己的 option_defects，仍需人工复核。
- 固定优先级使单一样本只能有一个 verdict，可能隐藏同时存在的歧义与题面缺陷。
- `needs_human_review` 本次 5 条全部源于多字母 Student output，不是笼统的 Teacher uncertainty。
- 历史 v2 规则没有 `teacher_gt_disagree/evidence_insufficient/needs_human_review`；neon v3 才细分。不可把旧报告中的 `gt_not_supported_by_blind` 与新六类直接同名比较。


---

## 3. 790 条错误样本与 318 条候选：统计复核

### 3.1 数据完整性与统计代码

独立读取四个 JSONL 后按 `case_id` 取最后一条：blind 790/790、text-only 790/790、attribution 318/318、triage 790/790，均无缺失或重复 case。官方汇总代码位于 `tools/teacher_diagnosis_neon.py:440-579`：`:505-510` 的 `dist()` 记录 denominator；`:512-515` 定义 completed/candidate/attribution；`:522-550` 计算 rate；`:576-577` 明确 labels 是 hypothesis。

可复现的核心伪代码：

```python
triage_counts = Counter(r["triage"] for r in triage_rows)
candidates = [r for r in triage_rows if r["triage"] == "student_error_candidate"]
qonly_eq_gt = sum(r["text_only_answer"] == r["gt"] for r in triage_rows)
qonly_risk = sum(r["text_only_answer"] == r["gt"] and
                 text[r["case_id"]]["confidence"] in {"medium", "high"}
                 for r in triage_rows)
```

### 3.2 40.3% 模型缺陷候选

- 分子：`student_error_candidate` 318。
- 分母：所有 790 条 Student 行为层错题。
- `318 / 790 = 0.4025316`，显示为 **40.3%**。
- 数据：`triage_results.jsonl`；官方 `summary_statistics.json -> triage_v3`。

**能说明**：在接受 neon Teacher blind 输出与确定性 triage 规则的前提下，318 条满足“Teacher 唯一支持 GT、Student 选择不可辩护且无优先缺陷/低置信”的候选标准。  
**不能说明**：Student 在总体 benchmark 的能力错误率为 40.3%；分母只包含预先筛出的 790 条错题；也不能说明这 318 条归因主类正确。

### 3.3 53.7% 涉及 GT/Teacher/benchmark 问题

- `gt_ambiguous` 184
- `teacher_gt_disagree` 131
- `benchmark_defect_suspected` 109
- 分子 `184+131+109=424`
- `424 / 790 = 0.5367089` → **53.7%**。

这三个 verdict 互斥是因为代码只输出一个最终 verdict。**能说明**：424 条进入上述三种 Teacher/规则风险桶。**不能说明**：424 条都是错误 GT 或 benchmark defects；其中 131 条只是 Teacher 不接受 GT，184 条也可能是 Teacher 过度宽容，109 条 defect 仍是 Teacher 自报。

剩余 48 条为 evidence_insufficient 43 + needs_human_review 5；因此“非 candidate 472/790=59.7%”不能等同“benchmark 有问题 53.7%”。

### 3.4 51.9% Q-only “正确率”

- 分子：text-only answer 与 GT 相等 410。
- 分母：text-only 完成的 790。
- `410/790 = 0.5189873` → **51.9%**。

严格称呼应为 **Q-only–GT agreement**。它高于四选一均匀随机 25%，提示题干/选项包含强统计线索；但不能证明每题泄漏，也不能证明 Teacher 真正知道视频答案。实际 confidence 分解：high 217 对/92 错，medium 172 对/242 错，low 21 对/46 错。

### 3.5 候选中的 65.7%：两种统计口径必须区分

历史报告写：“among candidates 209/318 (65.7%)”。实际代码字段是：

```python
language_shortcut_risk = (text_only_answer == GT and confidence in {medium, high})
```

因此：

- **原始 Q-only=GT**：216/318 = **67.9%**；
- **medium/high-confidence shortcut-risk flag**：209/318 = **65.7%**；
- 差 7 条是 text-only=GT 但 confidence=low。

官方汇总键名 `language_shortcut_risk_among_candidates` 是准确的；如果历史文字将 65.7%直接称为“Q-only正确率”，则与代码不一致，应改为“带中高置信门槛的 Q-only shortcut-risk rate”。

按 attribution primary 的 raw Q-only=GT：option_shortcut 100/117、social_reasoning 42/69、audio 35/66、event 23/35、visual 13/22、unknown 3/9。这里 option_shortcut 的高比例也可能反映答案格式，而非同一 Student 机制。

### 3.6 其他复核统计

- blind answer=GT：409/790=51.8%；GT 在 defensible 中：585/790=74.1%。
- primary 分布：option_shortcut 117、social_reasoning 69、audio_understanding 66、event_tracking 35、visual_perception 22、unknown 9。
- attribution confidence：high 51、medium 255、low 12。
- audio 主类或次类共 193/318；不是 193 个 audio primary（primary 只有 66）。
- 所有 attribution 外层字段均 `confirmed=false`、`teacher_status=teacher_hypothesis`。

### 3.7 历史报告与实际产物的不一致/易误读点

1. **65.7% 口径**：是中高置信 risk flag，不是 raw Q-only agreement；raw 是 67.9%。
2. 技术报告有一句“Teacher 在 58.7% 样本上不认同 Student 的错误”；这个措辞不够严格。`student_error_candidate` 是 40.3%，其补集是 59.7%；58.7%对应旧 v2-rule candidate 41.3%的补集，或混用了旧规则。应直接列 verdict，不使用该概括。
3. 53.7% 不等于“已证实 benchmark 缺陷”；只是三个风险 verdict 的并集。
4. 原始理论“三层”不是最终可执行 enum；最早可核实 Prompt 已是五类。
5. `teacher_gt_disagree` 的报告释义若写“GT本身可辩护”并不由规则保证：规则恰好是 `GT not in defensible_options`。它只表示 Teacher 不支持 GT。


---

## 4. 六类模型能力缺陷：12 个真实案例

> 以下全部属于 318 条 `student_error_candidate`，但类别仍为 Teacher hypothesis。Student Reasoning 均为“无记录；raw_output 只有选项”。每类两例。

## 4.1 `option_shortcut`

### OS-1：`AciwXaRfh3k_q1_3`

- **Video/证据**：`AciwXaRfh3k_trimmed-out.mp4`；9–26.5s 男子反复解释“刚进入 Senate”；26.5–34.5s 被打断，举手、抿嘴并抱怨 `you're being a little rough`。
- **Q**：How does the man in the green tie feel?
- **Options**：A. 长段描述他找借口、把决定归因于刚进参议院；B. He feels frustrated.；C. confident；D. happy。
- **GT / Student**：B / A；Student raw=`A.`，无 reasoning。
- **Teacher MM / Q-only**：B/medium，唯一 defensible B；Q-only=A/high（“超长、超具体，像人工正确项”）。
- **Attribution**：primary option_shortcut；secondary social_reasoning；fine emotion；confidence high；refs 1–4。
- **为什么**：A 与视频台词高度匹配却不回答 feeling；B 才是情绪答案。
- **替代解释/人工分歧**：历史人审反而 blind 选 A/high，并标 Student A defensible=yes；可能是 GT 对 feeling 的窄化，而非 Student shortcut。
- **路径**：输入 `diagnosis_records.jsonl:126`；blind `blind_answers.jsonl:141`；text `text_only_answers.jsonl:138`；attr `attribution_results.jsonl:54`；triage `triage_results.jsonl:142`；截图 `Aciw...031.0s.jpg`。

### OS-2：`EC77tcJZIdU_q3_0`

- **Video/证据**：`EC77tcJZIdU_trimmed-out.mp4`；0–8.8s 一人戴独角兽帽并开玩笑；14–34.5s 两人面对镜头用高音说 `Cage-free!`、`shaky-shake`；35–57s 没有扮演独角兽。
- **Q**：Why are the women using high-pitched voices?
- **Options**：A pretending to be unicorns；B want to seem more fun；C imitate cartoon character；D appear more feminine。
- **GT/Student**：B/A；raw=`A`；无 reasoning。
- **Teacher MM/Q-only**：B/medium；Q-only=A/medium（unicorn 过度具体，像视频 grounding）。
- **Attribution**：option_shortcut；secondary social_reasoning；fine social_goal+intention；refs 0–3；medium。
- **为什么**：可能抓独角兽服饰/台词，却没把持续高音与面对观众的娱乐目标连接。
- **替代解释/人审**：人审选 B、GT reasonable，但认为 Student partly defensible，并候选 audio_understanding；高音意图并未被人物明说。
- **路径**：输入 `:180`；blind `:196`；text `:192`；attr `:74`；triage `:196`。

## 4.2 `social_reasoning`

### SR-1：`0djStqAuc_E_q6_0`

- **Video/证据**：`0djStqAuc_E_trimmed-out.mp4`；35–45s Kimmel 说明已安排出租车、司机和迷你节目；51–57.49s 键盘手上车，司机佩戴麦克风/耳返，先短暂注视后热情微笑，键盘未演奏/提及。
- **Q**：What did the taxi driver feel when the two people entered his car with a keyboard?
- **Options**：A amazed by playing；B excited to hear keyboard；C confused why keyboard；D happy to meet them, willing to take them around city。
- **GT/Student**：D/C；raw=`C`；无 reasoning。
- **Teacher MM/Q-only**：D/medium；Q-only=C/medium。
- **Attribution**：social_reasoning；secondary audio_understanding+option_shortcut；fine emotion+knowledge；refs 0–4；medium。
- **为什么**：可能放大短暂 quizzical look 和“键盘”常识，没整合预先安排/麦克风和随后友善互动。
- **替代解释/人审**：视频在司机说姓名处截断；后续若问键盘会支持 C。不过历史人审选 D/high、Student not defensible。
- **路径**：输入 `:22`；blind `:33`；text `:29`；attr `:12`；triage `:31`。

### SR-2：`QHGeDg6XX6U_q3_0`

- **Video/证据**：`QHGeDg6XX6U_trimmed-out.mp4`；老板让新工人用 jackhammer 打破业主管道；工人警告 `I think they're scamming you`，第一天也是最后一天，语气平静。
- **Q**：How does the man in the black baseball cap feel about his owner of the plumbing company?
- **Options**：A satisfied but concerned；B happy hired；C frustrated；D does not trust owner because bad intentions。
- **GT/Student**：D/C；raw=`C`；无 reasoning。
- **Teacher MM/Q-only**：D/medium；Q-only=C/medium。
- **Attribution**：social_reasoning；secondary audio_understanding；fine belief+intention+emotion；refs 0,2,3,4；medium。
- **为什么**：可能从“辞职/不停打电话”推 generic frustration，未从 scam 警告推断 distrust 和 bad intentions。
- **替代解释/人工分歧**：历史人审第一阶段选 C/medium，同时认为 GT reasonable、Student partly defensible；feel 可同时包含 frustration 与 distrust。
- **路径**：输入 `:309`；blind `:353`；text `:347`；attr `:155`；triage `:353`；截图 `QHGe...024.0s.jpg`。

## 4.3 `audio_understanding`

### AU-1：`3xdQIW24aj0_q6_0`

- **Video/证据**：`3xdQIW24aj0_trimmed-out.mp4`；27–31.5s 对方模仿爱尔兰口音，蓝衣男子笑说 `That was English`；32–36.5s 板脸说 `we hate the English`、`800 years of oppression`，随后恢复笑容。
- **Q**：Why does the man in blue get serious?
- **Options**：A remembers meeting；B confused by man in black；C left oven on；D does not like the English。
- **GT/Student**：D/B；raw=`B`；无 reasoning。
- **Teacher MM/Q-only**：D/high；Q-only=D/medium。
- **Attribution**：audio_understanding；secondary visual_perception；fine=[]；refs 0–2；high。
- **为什么**：台词直接决定 D；只看突然板脸可能误读为困惑。
- **替代解释**：deadpan comedy 说历史压迫，D 的 does not like 过于字面；也可能是社会语用而非听觉失败。
- **路径**：输入 `:68`；blind `:76`；text `:75`；attr `:26`；triage `:77`。

### AU-2：`wu9D9hdwOQ8_q7_3`

- **Video/证据**：`wu9D9hdwOQ8_trimmed-out.mp4`；2–12s 秃头男子均匀语速/音量说明调职、明天最后一天，承诺以后留意机会；无道歉/结巴。
- **Q**：Describe the tone of the bald's man speech at 0:07
- **Options**：A nervous and regretful；B impartial tone；C remorseful/apologizing；D She is affectionate。
- **GT/Student**：B/A；raw=`A`；无 reasoning。
- **Teacher MM/Q-only**：B/high；Q-only=B/high（B 唯一复刻 subject+timestamp）。
- **Attribution**：audio_understanding；secondary social_reasoning；fine emotion；refs 0–2；medium。
- **为什么**：区别由语速、音量、无停顿等 cue 决定；Student 或从坏消息和女人反应推 regret。
- **替代解释**：impartial 并非明确声学量；Q-only 格式极强，Teacher 命中不证明视频理解。
- **路径**：输入 `:661`；blind `:754`；text `:759`；attr `:299`；triage `:757`。


## 4.4 `event_tracking`

### ET-1：`ALbnaCezgdM_q5_9`

- **Video/证据**：`ALbnaCezgdM_trimmed-out.mp4`；0–7.5s host 承认假新闻是编的，短暂笑声；9–16.5s 说 election is `[bleep] insane`；16.5–25s 观众大笑、欢呼、持续鼓掌。
- **Q**：What does the audiences laughing and cheering at 0:17 signal about their opinions?
- **Options**：A think speaker lying；B find statement unbelievable；C happy false info believed；D opinions align with man's。
- **GT/Student**：D/A；raw=`A`；无 reasoning。
- **Teacher MM/Q-only**：D/high；Q-only=D/high。
- **Attribution**：event_tracking；secondary social_reasoning+option_shortcut；fine belief；refs 0–2；medium。
- **为什么**：可能把 0:17 欢呼错绑定到 earlier fake-headline reveal，而非紧邻的政治观点。
- **替代解释**：也可能定位正确但误解观众反应；social_reasoning 同样合理。
- **路径**：输入 `:122`；blind `:139`；text `:137`；attr `:59`；triage `:141`。

### ET-2：`VNM7Z7hir_I_q5_9`

- **Video/证据**：`VNM7Z7hir_I_trimmed-out.mp4`；13.5–24.5s 是 sidewalk 上与黑衣女人的玩笑；32–49s Conan/Kevin Hart/Ice Cube 获准装摄像机，上车问司机 weed spots；50–59.5s 继续喜剧式提问。
- **Q**：Are they joking when they ask about good weed spots?
- **Options**：A No because hugs earlier；B trying to be funny... woman in black doesn't know；C Yes, because they are all actors；D honored to drive。
- **GT/Student**：C/B；raw=`B`；无 reasoning。
- **Teacher MM/Q-only**：C/medium；Q-only=B/high。
- **Attribution**：event_tracking；secondary option_shortcut；fine intention；refs 0,1,3,4,5；medium。
- **为什么**：B 描述 earlier sidewalk scene，不是车内问题；同时 B 的 joke/laughing 字词强匹配题面。
- **替代解释**：C 的 “all actors” 不精确，B 至少正确说是在开玩笑；可能主要是坏选项/GT，而非 tracking。
- **路径**：输入 `:357`；blind `:411`；text `:404`；attr `:166`；triage `:410`。

## 4.5 `visual_perception`

### VP-1：`PjBxYw4SJVg_q2_0`

- **Video/证据**：`PjBxYw4SJVg_trimmed-out.mp4`；被问 `Are you trouble?` 后 21–22.5s 面无表情、侧看、拖长 `Um...`；22.5–26s 缓慢断续回答，无明显点头或微笑。
- **Q**：How does the woman act when he asks her if she is trouble?
- **Options**：A hesitates and drags out answer；B hesitates before nodding and smiling；C hesitates before nodding；D answers。
- **GT/Student**：A/B；raw=`B`；无 reasoning。
- **Teacher MM/Q-only**：A/high；Q-only=B/low。
- **Attribution**：visual_perception；secondary audio_understanding；fine=[]；refs 1,2；medium。
- **为什么**：Student 抓到了 hesitation，却加入视频中没有的 nod/smile；也可能漏掉拖长 Um 和慢速回答。
- **替代解释**：细微点头可能因 API 采样遗漏，blind uncertainty 也承认无法完全排除。
- **路径**：输入 `:304`；blind `:343`；text `:339`；attr `:138`；triage `:344`。

### VP-2：`B5ltukfhtw8_q6_0`

- **Video/证据**：`B5ltukfhtw8_trimmed-out.mp4`；0–22s 女人自己讲话时活跃微笑；29–56.5s 听男人长答时笑容消失、略后仰/下看，保持眼神但表情平、无点头。
- **Q**：Is the woman wearing the button down shirt interested?
- **Options**：A very interested；B Yes, very interested（A/B近重复）；C A little, but also bored；D audience finds speech boring。
- **GT/Student**：C/A；raw=`A.`；无 reasoning。
- **Teacher MM/Q-only**：C/medium；Q-only=C/high（识别 A/B 重复和 D 答非所问）。
- **Attribution**：visual_perception；secondary event_tracking+social_reasoning；fine emotion；refs 0–4；low。
- **为什么**：可能漏看 listening 时段的细微 disengagement，或锚定她自己讲话的早期时段。
- **替代解释**：正式访谈中的中性表情可能只是礼貌专注；A/B 重复提示 defect，但因没命中 GT C 仍通过 triage。
- **路径**：输入 `:130`；blind `:155`；text `:146`；attr `:67`；triage `:151`。

## 4.6 `unknown`

### UN-1：`o7Ax6SRTGks_q4_6`

- **Video/Q/options**：`o7Ax6SRTGks_trimmed-out.mp4`；Q 问女孩如何反应手上染料；A 觉得另一女人挣扎很好笑；B 惊叹糖霜颜色；C brush it off；D excited。
- **GT/Student**：C/A；raw=`A.`；无 reasoning。
- **Teacher MM/Q-only**：C/high；Q-only=C/medium。
- **Attribution**：unknown；secondary event_tracking+audio_understanding+visual_perception；fine emotion；refs 0–2；low。
- **为什么**：C 证据清楚，但 Student A 的来源不在 frozen moment，无法区分错时段、漏一秒手部特写、漏听或猜测。
- **替代解释**：若全视频另有 A 对应事件，event tracking 更强；Prompt 禁止 attribution 自行回看，所以保持 unknown。
- **路径**：输入 `:583`；blind `:658`；text `:656`；attr `:265`；triage `:663`。

### UN-2：`wu9D9hdwOQ8_q14_0`

- **Video/证据**：38–58.68s 黑毛衣男子问能否谈谈并道歉，女人轻声 `Sure`，随后无笑但安静注视。
- **Q**：How does the woman interact with the man in the black sweater?
- **Options**：A friendly；B dismissive tone；C confrontational；D calm。
- **GT/Student**：D/C；raw=`C`；无 reasoning。
- **Teacher MM/Q-only**：D/medium；Q-only=B/low。
- **Attribution**：unknown；secondary event_tracking+audio_understanding+social_reasoning；fine emotion；refs 0–3；low。
- **为什么**：无法判断 Student 是把 `what happened earlier` 所指前段冲突混入、漏听安静语气，还是把冷淡无笑推为 confrontational。
- **替代解释**：视频在女人回应道歉前结束；B/D 都有一定可辩护性，GT 未必唯一。
- **路径**：输入 `:665`；blind `:750`；text `:745`；attr `:303`；triage `:751`。

### 4.7 fine-grained 标签的作用与限制

这些标签不是独立标注任务，而是 attribution 中的可选附加字段。例如 `QHGe...` 同时含 belief（不信任老板）、intention（老板坏意图）、emotion；`EC77...` 同时含 intention（高音目的）与 social_goal（让节目更有趣）。它们没有单独 confidence、独立 evidence refs 或人工 adjudication，不能据计数直接建立“Student emotion 能力错误率”；较稳妥用途是人审和干预实验的分层变量。


---

## 5. 三个端到端案例串联

## 5.1 `mO8TK-QaIf8_q4_6`：音频链 + Q-only 格式捷径

### 原始 benchmark → Student

- Video：`mO8TK-QaIf8_trimmed-out.mp4`
- Q：Why does the guy in the grey sweatshirt seem confused?
- A. Because he does not understand how or why people become transgender.
- B. He seems to be a little bewildered.
- C. No, his expressions show that he is puzzled.
- D. He is confused by the question
- GT=A；Student=D；raw=`D`；无 Student reasoning。

### Teacher 多模态 blind

无 GT/Student 输入。Teacher=A/high、defensible=[A]。31–41s 男生给 upbringing explanation；41–44s interviewer 做 Jenner counterstatement；44–47.5s 男生说 counterexample 让他困惑；47.5–52.5s 同伴说也不知道。B/C 不回答 why，D 把 statement 错说成 question。

### Teacher text-only

A/high：唯一用 Because 正面回答 why 且给出具体原因；B/C 只重述 confused，D tautological。即使无视频也能命中 GT，是典型 Q-only 结构信号。

### Triage → attribution

Teacher 唯一支持 GT，Student D 不可辩护 → `student_error_candidate`。Attribution：primary audio_understanding；secondary social_reasoning+option_shortcut；fine knowledge+belief；medium。机制假设是漏掉/误处理完整对话链，尤其 audio-only 反驳陈述。

### 应如何在组会上表述

这不是“证明 Student 听不懂音频”。更稳妥的说法：**最终错误与漏用关键语音链相容，但 A 本身存在强 Q-only 可识别结构；需要 audio knockout、字幕条件、选项改写后再测。** 路径：输入 `:550`、blind `:626`、text `:622`、attr `:251`、triage `:628`。

## 5.2 `AciwXaRfh3k_q1_3`：Teacher option_shortcut 与人审冲突

### 原始 benchmark → Student

Q 问绿领带男子 feeling；A 是视频中真实的找借口行为，B 是 frustrated，C confident，D happy。GT=B，Student=A。

### blind → text-only

- MM blind：B/medium；A 被判 `non_answer_option`，但 uncertainty 明确承认 A accurately describes excuse-making。
- Q-only：A/high，因为长、具体、有 Senate 细节，像人工答案。

### Triage → attribution

唯一 defensible B → candidate。Teacher attribution high-confidence `option_shortcut`：Student 可能抓到真实台词主题，却没回答 emotion；secondary social_reasoning，fine emotion。

### 人工审核反证

历史人工审核第一阶段却选 A/high，第二阶段标 A 为 other defensible，第三阶段标 Student choice defensible=yes。也就是说，**Teacher 最自信的 shortcut 案例之一，在有限人审中并未获确认**。

### 组会结论

该例同时展示两种 shortcut：Student 错误被 Teacher 假设为“视频表层事实答非所问”；Q-only Teacher 则被长选项格式吸引。二者表现上都选 A，但不是同一因果证据。它也说明 triage 依赖 blind Teacher，不能把 318 自动当干净模型缺陷。截图和路径见 §4.1。

## 5.3 `ALbnaCezgdM_q5_9`：事件时间绑定错误

### 原始 benchmark → Student

Q 问 0:17 观众笑和欢呼表示什么；GT=D opinions align，Student=A think speaker lying。

### blind → text-only

MM blind D/high：早期 0–7.5s 才是 host 承认假新闻；0:17 反应紧跟 `this election is [bleep] insane`，持续欢呼鼓掌指向赞同。Q-only 也选 D/high，因为 cheering 通常指支持且 D 唯一直接回答 opinions。

### Triage → attribution

唯一支持 GT → candidate。Attribution primary event_tracking、secondary social_reasoning+option_shortcut、fine belief、medium：Student 可能把两个观众反应时刻混淆。

### 组会结论

此例比纯表情题更像可验证机制假设：可以做时间窗裁剪，只保留 9–25s 与只保留 0–8s，观察 Student 是否随窗口改变选择。但当前运行未做该干预，所以仍只能称 tracking hypothesis。路径见 §4.4。

---

## 6. 总结：目前 Pipeline 真正做到了什么

1. **行为层筛选**：790 条 Student prediction ≠ GT，确定无疑。
2. **独立 blind 参照**：Teacher 在无 GT/Student 时给答案、defensible options、时序证据、置信度和题面 defects；这是流程最关键的去锚定改进。
3. **离线 triage**：代码按固定优先级把 790 条拆成六类，只有 318 条进入 attribution。
4. **Q-only probe**：检测题干/选项在无视频条件下可预测 GT 的程度，但不是 Student mechanism test。
5. **attribution**：在 frozen evidence 上产生 primary/secondary/fine-grained hypothesis 和人审检查表；代码明确未确认。

最重要的汇报措辞建议：

> “318 条是通过 Teacher-based triage 的模型缺陷候选，不是已证实缺陷；六类标签是与 frozen evidence 相容的诊断假设，不是 Student 内部机制观测。790 条中 410 条 Q-only 与 GT 一致；候选中 raw agreement 为 216/318，带中高置信门槛的风险标志为 209/318。53.7% 是歧义/分歧/疑似缺陷三个风险桶之和，绝不能说 53.7% benchmark 已错。”

下一步若追求“能力归因”而不只是“错误叙事”，应优先做：

- Student 同题的 video-only/audio-only/text-only/字幕条件；
- 关键时间窗裁剪与遮蔽；
- options 重排、同义改写、长度/语法去偏；
- 关键台词、表情或人物身份 knockout；
- 与答对样本匹配的对照组；
- 分层人工复核，尤其 Teacher high-confidence 与人审冲突样本。

## 7. 路径速查

- Prompts：`prompts/teacher_blind_answer_v3.md`、`teacher_text_only.md`、`teacher_attribution_v2.md`
- Schemas：`schemas/teacher_blind_answer_v3.schema.json`、`teacher_text_only.schema.json`、`teacher_attribution_v2.schema.json`
- 执行与 triage：`tools/teacher_diagnosis_neon.py:50-123,215-293,440-579`
- validators/media：`tools/teacher_diagnosis_v2.py:168-185,229-270,307-368`
- 运行配置：`configs/teacher_diagnosis_neon.yaml`、`outputs/teacher_diagnosis_neon_v1/run_config.json`
- 历史 V1：`prompts/teacher_diagnosis.md`、`schemas/teacher_diagnosis.schema.json`、`outputs/teacher_diagnosis_pilot_v1/`
- 人工审核（仅部分完成，10 个 unique cases、31 stage records）：`outputs/badcase_review_zh_v1/human_review.jsonl`


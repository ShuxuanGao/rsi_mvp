# 定向检索与 QA 生成：执行细则（2026-11-29）

本文件是 `targeted_retrieval_qa_plan_v1.md` 的落地版。没有调用 API，没有改代码。

**示例的来源要分清：**
- 原始标注和音视频证据卡是真实数据。证据卡来自 V1 的 `outputs/smqa_v1/v1/cards.jsonl`，由 gemini-3.8-flash 生成。
- 纯文本标注的输出示例和 QA 示例是我按 Prompt 规则手写的，**不是模型输出**，用来说明期望格式和判断逻辑。

## 1. 原始标注长什么样

来源是 `D:/dataset/MIntRec2.0/reports/annotation_audit/merged_annotations.csv`，每句一行，主要字段有：
- `Dialogue_id`、`Utterance_id`、`Source`（剧名）、`speaker_name`、`Label`（意图，30 类加 UNK）、`Text`；
- 剧集时间戳、`video_file`、`video_dur_s`。

标注中没有情绪、语气、表情、指代或心理状态。以 d894（BBT，第 36–42 句）为例：

| 句 | 说话人 | 意图标签 | 剧集时间 | 时长 s | 台词 |
|---|---|---|---|---|---|
| 36 | Leonard | Doubt | 03:05.685–03:06.810 | 1.3 | leslie? |
| 37 | Leonard | Oppose | 03:06.978–03:09.271 | 2.5 | no, no. what, are you kidding? |
| 38 | Sheldon | UNK | 03:09.439–03:12.441 | 3.2 | he asked her out once. it was an embarrassing failure. |
| 39 | Leonard | Taunt | 03:12.775–03:13.817 | 1.3 | thank you, sheldon. |
| 40 | Sheldon | Apologise | 03:13.985–03:16.153 | 2.4 | i'm sorry. was that supposed to be a secret? |
| 41 | Penny | Leave | 03:17.363–03:20.115 | 3.0 | that's too bad. you guys would make a cute couple. |
| 42 | Rajesh | UNK | 03:29.083–03:32.461 | 3.6 | nevertheless, this will be reflected in her tip. |

每句是一个独立片段，平均约 2.5 s。句与句之间可能有缺口，例如 41→42 之间有 9 s。

## 2. 候选对话：从 871 段到 60 段

1. **规则粗筛（离线、可复现，已实测）。** 条件如下：
   - 来自 train 划分；
   - 6–25 句；
   - 说话人 ≥2；
   - 句间缺口都 ≤15 s；
   - 片段总时长 ≤80 s；
   - 排除已经用过的 17 段：gdqa 的 12 段，以及 M2 和 V1 的 69、157、161、894、109。

   结果剩 **564 段**：Superstore 409、Friends 90、BBT 65。其中说话人 ≥3 的有 285 段。
2. **分层随机抽 60 段。** 按剧集比例分配，即 Superstore 43、Friends 10、BBT 7，固定随机种子。不按意图标签挑选，因为 S0 已经证明标签与目标条件对不上。
3. **IntentBench 指纹比对。** 60 段全部用现有工具 `tools/local_k5_overlap.py` 比对，有重叠的剔除后补抽。
4. **纯文本标注。** 60 段各调用一次（见第 3 节）。
5. **按目标打分、排序（见第 4 节）。** 每类取前 6 段做定向组；T1、T2 的随机组从剩余对话中按剧集分层各抽 6 段。一段对话只能分给一个组。合计 30 段进入音视频证据卡。

## 3. 纯文本标注

**输入：** 台词、说话人、意图标签和缺口，不提供视频。

**Schema 要点**（新文件 `schemas/text_annot_v1.schema.json`，尚未创建）：

```json
{"lines": [{"utt": 0, "text_reading": "说话人此刻的心理状态（只依据文字）",
            "confidence": "high|medium|low", "alternatives": ["同样能从文字读出的其他解释"],
            "settled_by_later_line": null}],
 "dependencies": [{"from_utt": 40, "to_utt": 38, "type": "reply|reference|cause|knowledge_update|reaction",
                   "what": "line 40 apologises for what line 38 revealed", "speakers": ["S40", "S38"]}],
 "events": [{"utt": 0, "fact": "可从台词确认的事件或陈述，不含心理推断", "actor": "speaker of line 0"}],
 "flags": {"show_knowledge_needed": false, "laugh_track_only_cue": false, "sarcasm_spelled_out_at": []}}
```

**Prompt**（拟存为 `prompts/text_annot_v1.md`）：

```
# SYSTEM
You annotate a TV-dialogue transcript WITHOUT seeing or hearing it. You get each line's number, speaker, intent label (from human annotators who watched the video) and the gap before it. Your output is used to find moments that need audio-visual evidence, so be honest about what the words alone tell you.

1. lines: for every line, text_reading = the speaker's most likely mental state (belief, intention, emotion or social goal) from the words alone; confidence = how sure a reader without video would be; alternatives = other readings a careful reader could defend from the words alone (empty if none). settled_by_later_line = the number of a later line that spells the state out (e.g. names the jealousy, calls the remark sarcastic), else null. Do not use the intent label to decide text_reading; you may mention a conflict with it in alternatives.
2. dependencies: pairs of lines where understanding one needs the other: reply (answers it), reference (a pronoun or "that" points to it), cause (one makes the other happen), knowledge_update (someone learns something), reaction (an emotional response). Only pairs at least 2 lines apart or between different speakers. Give what in one plain sentence.
3. events: facts the transcript establishes (who did or said what), without interpretation. One per distinct fact.
4. flags: show_knowledge_needed if understanding needs knowledge of the show; laugh_track_only_cue if the only sign of a joke would be audience laughter; sarcasm_spelled_out_at = lines that explicitly reveal a non-literal meaning.
Refer to people as "speaker of line N"; never use character names in text_reading, what or fact. Do not guess about gaps.
Output one JSON object conforming exactly to the schema. No prose, no code fences.
# USER
dialogue: {dialogue_id}
Transcript (line | gap before | speaker | intent label | text):
{transcript}
JSON schema:
{schema}
```

**输出示例**（d894，手写示意，只列部分条目）：

```json
{"lines": [
  {"utt": 37, "text_reading": "rejects the suggestion as absurd", "confidence": "medium",
   "alternatives": ["embarrassed and covering up", "amused"], "settled_by_later_line": 38},
  {"utt": 39, "text_reading": "annoyed at the speaker of line 38 for revealing it", "confidence": "high",
   "alternatives": [], "settled_by_later_line": null},
  {"utt": 40, "text_reading": "did not know it was a secret", "confidence": "high", "alternatives": ["mock-innocent"],
   "settled_by_later_line": null}],
 "dependencies": [
  {"from_utt": 38, "to_utt": 36, "type": "reference", "what": "'her' in line 38 is the woman named in line 36", "speakers": ["S38", "S36"]},
  {"from_utt": 40, "to_utt": 38, "type": "reaction", "what": "line 40 apologises for revealing the failed date of line 38", "speakers": ["S40", "S39"]},
  {"from_utt": 41, "to_utt": 38, "type": "knowledge_update", "what": "the speaker of line 41 now knows about the failed date", "speakers": ["S41", "S38"]}],
 "events": [
  {"utt": 36, "fact": "the speaker of line 36 repeats a woman's name as a question", "actor": "speaker of line 36"},
  {"utt": 38, "fact": "the speaker of line 38 says his friend once asked that woman out and failed", "actor": "speaker of line 38"},
  {"utt": 41, "fact": "the speaker of line 41 says the two would make a cute couple and leaves", "actor": "speaker of line 41"},
  {"utt": 42, "fact": "the speaker of line 42 says this will affect her tip", "actor": "speaker of line 42"}],
 "flags": {"show_knowledge_needed": false, "laugh_track_only_cue": false, "sarcasm_spelled_out_at": []}}
```

**成本估计：** 输入约 1.5k token/段，输出约 1.5k token/段，60 段约 $0.4 list。这是按单价推算的，未实测。

## 4. 检索条件、打分与排序

所有打分都由代码根据纯文本标注计算，不再调用模型。

| | T1 选项对齐 | T2 跨轮对话理解 | T3 社会心智（探索） |
|---|---|---|---|
| 准入条件 | 事件数 ≥4；涉及 ≥2 个说话人；`show_knowledge_needed=false` | 至少 2 条依赖，依赖跨度 ≥2 句，或发生在不同说话人之间；`show_knowledge_needed=false` | 至少 1 个开放时刻：`confidence≠high`、`alternatives` 至少 1 条、`settled_by_later_line=null`，且该句不在 `sarcasm_spelled_out_at` 中 |
| 打分 | min(事件数, 8) + 2×[说话人 ≥3] + [有 cause 依赖] | Σ 依赖权重（reference/cause/knowledge_update 记 2 分，reply/reaction 记 1 分）+ [涉及 ≥3 人] | 开放时刻数 × 2 + Σ alternatives 数（上限 4）− 2×[`laugh_track_only_cue`] |
| 平分时 | 句数少的优先，片段越短视频成本越低 | 同左 | 同左 |
| 送入证据卡的提示 | events 列表 | dependencies 列表 | 开放时刻的 utt、text_reading 和 alternatives |

按 d894 的示例标注计算：
- T1：4 个事件、4 个说话人，有 cause 依赖，得 4+2+1=7 分，达到准入。
- T2：3 条依赖（reference、reaction、knowledge_update），得 2+1+2=5 分，加上涉及 ≥3 人的 1 分，共 6 分，达到准入。
- T3：37 句的 `settled_by_later_line=38`，40 句的 `confidence=high`，所以没有开放时刻，**不进入 T3**。

## 5. 音视频证据卡

- **基础 Prompt：** 复用现有 `prompts/smqa_card_v1.md`，视频按句切片输入。输出字段沿用 `smqa_card_v1`：observations 与 inferred_state 分开，并列出竞争性解释和 transcript_alone。
- **输入新增：** 纯文本标注中与目标有关的那部分。
- **输出新增两个字段：**
  - `in_scene_facts`：从画面和声音核实的场景事实，每条带句号、时间和 `verified: true/false`，供 T1、T2 做干扰项；
  - `text_reading_check`：对第 4 节送入的每个开放时刻判定 `confirmed_open` 或 `actually_settled`，并说明理由。

在 SYSTEM 部分末尾增加：

```
You also get a transcript-only annotation written by a model that did NOT see the video. Treat it as a list of hypotheses.
- in_scene_facts: verify each listed event against the clips (verified true/false, line, time), and add other visible or audible facts that matter socially (who looks at whom, who leaves, who laughs). Facts only.
- text_reading_check: for each open moment given, say whether the clips really separate its alternatives (confirmed_open) or the words already settle it (actually_settled), with the deciding observation.
- For dependencies given, confirm or reject each one from the clips.
```

**V1 证据卡的真实输出片段**（d894 第 39 句）：
- observations：prosody 0.4 s "dry, clipped, flat cadence"；face 0.6 s "tight, unamused frown"；gesture 0.5 s "arms tightly crossed"。
- inferred_state：emotion "irritated and resentful … sarcastic displeasure"，置信度 high。
- 竞争解释："genuinely grateful"，`plausible_from_transcript=true`，被语气和表情排除。
- `transcript_alone=points_elsewhere`。但后来 V1 的台词盲答 2/2 高置信答对，说明 Teacher 自评的这一项不可靠，这正是第 3 节要把台词判断前置的原因。

## 6. QA 生成

- **公共部分：** 复用 `prompts/smqa_generate_v1.md` 的规则 1–8：
  - 用角色描述代替人名；
  - 题干中性，禁用 actually、really、tone 等词；
  - 4 个选项句式平行、长度相近；
  - 每个干扰项写明 `ruled_out_by`；
  - 证据不少于 2 条，并带时间戳。
- **按目标区分：** 用下面三段文字替换该 Prompt 中的规则 3 和规则 5。

**T1 选项对齐**

```
Target T1 (answer alignment). Ask WHY a person did or said something at one moment, or what they wanted by it. The correct option must answer that why.
Distractors: at least two must be TRUE facts from in_scene_facts (verified=true) written as if they were the reason, e.g. "Because the other woman was hiding a box" when that really happened but is not why. One may be a competing motive from the card. Every option must read as a reason of the same kind (all motives, or all causes); no option may be a bare action description.
The transcript may contain the answer; that is allowed for T1, but the correct option must not reuse the distinctive words of any line.
```

**T2 跨轮对话理解**

```
Target T2 (cross-turn dialogue understanding). Ask about a link between two or more lines from the dependencies list: what a reply responds to, who or what a pronoun refers to, what someone has just learned, or why a reaction happens. The answer must need at least two lines spoken by different people.
Distractors: swap the person (true of another speaker), swap the moment (true of an earlier or later line), or swap the referent (another thing mentioned in the scene). Each must be a real element of the scene. Do not quote the target line in a way that names the answer; anchor by line number and role.
```

**T3 社会心智推理**

```
Target T3 (social-mind reading). Use only moments marked confirmed_open in text_reading_check. Ask what the person feels, believes or wants at that moment. One distractor must be the transcript-only reading from the annotation; one must be a competing interpretation that the clips rule out; the rest in_scene_other_person or in_scene_other_moment. If no confirmed_open moment exists, skip with the reason.
```

**核验：** 核验器保持不变，即两次只给题干选项、两次给台词、一次音视频盲答、一次审计。各目标的判定规则如下：

| 检查 | T1 | T2 | T3 |
|---|---|---|---|
| 只给题干选项，两次都高或中置信答对 | 淘汰 | 淘汰 | 淘汰 |
| 给台词后两次都高置信答对 | 只记标签 | 只记标签 | 淘汰 |
| 审计判为 single_utterance_inference | 需人工复核 | **淘汰**（T2 必须跨句） | 需人工复核 |
| 证据数少于 2 条，或审计判为 explicit_statement | 淘汰 | 淘汰 | 淘汰 |
| 音视频盲答与答案不一致，或存在其他可辩护选项 | 淘汰 | 淘汰 | 淘汰 |
| 干扰项角色不成立（`in_scene_*` 不是真实发生的事） | 淘汰 | 淘汰 | 需人工复核 |

T1、T2 放宽"台词足够"这一项，依据是 Student 听音频、并不拿到台词文本。这是待验证的假设，需要用 Student 的实际作答来检验。

## 7. 三个完整示例

### 示例 A：T1，d185（Superstore，第 0–11 句）

1. **原始标注**：
   - 0 Kelly（Plan）："okay, i'm gonna go hide it so nobody else buys it before we can."
   - 2 Garrett（Praise）："pretty steamy weekend you guys got planned."
   - 6 Jonah："randy's coming over."
   - 7 Jonah（Praise）："cool."
   - 8 Garrett（Doubt）："…and you're jealous of randy?"
   - 10 Jonah（Explain）："i just didn't know he was gonna come over…"
   - 11 Jonah（Leave）："cool."
2. **检索**：12 句、4 人，events 约 7 条，T1 得分 7+2+1=10，进入 T1 定向组。T3 不合格：8 句点破了第 7 句的状态，示例标注应写 `settled_by_later_line=8`。这与 V1 证据卡 `skip` 的理由一致。
3. **证据卡（V1 真实）**：
   - c5：第 10 句，"attempting to save face by minimizing his reaction as mere surprise"。观察：0.8 s 摆手，2.4 s 语速快而带防御，4.5 s 侧过脸。
   - c6：第 11 句，"seeking to terminate the awkward conversation"。观察：0.8 s 转身快步离开柜台。
   - in_scene_facts 可取：女店员去藏拼图盒；同事揶揄周末计划；有人宣布 Randy 要来；说话者离开柜台。
4. **QA（手写示意）**：

> 第 11 句时，穿蓝色背心的男子说完 "cool" 后为什么立刻离开柜台？
> A. 因为他想尽快结束一场让他尴尬的对话【正确】
> B. 因为同事要去把拼图盒藏起来，他得跟过去帮忙【in_scene 真实事件，ruled_out_by：c6 显示他独自走开，藏盒子发生在第 0 句】
> C. 因为他刚得知 Randy 要来，需要回去收拾房间【in_scene 真实事件改写成理由，ruled_out_by：没有任何收拾或准备的迹象，第 10 句他在否认】
> D. 因为柜台的工作做完了，他准备去下一个岗位【竞争解释，ruled_out_by：c5 中他的防御姿态和侧脸，以及离开时机紧接被揶揄之后】

5. **预期核验**：
   - 只给题干选项：四项都是合理的离开理由，预计难以靠选项本身猜中。这正是要实测的。
   - 给台词：可能答对，T1 只记标签。
   - 审计：需要跨第 8–11 句，预期判为 cross_utterance_tom。

### 示例 B：T2，d894（BBT，第 36–42 句）

1. **原始标注**：见第 1 节。
2. **检索**：T2 得分 6（见第 4 节），进入 T2 定向组。
3. **证据卡（V1 真实）**：
   - c3：第 38 句，"provide direct factual background about the past rejection, oblivious to his friend's embarrassment"，语气平淡。
   - c5：第 40 句，"genuinely did not know … meant to be kept confidential"，眼神困惑。
   - c6：第 41 句，"polite, light conversational sympathy … before exiting"，边说边拿着菜单走开。
4. **QA（手写示意）**：

> 第 40 句中，坐在桌边、穿条纹长袖的男子在为什么道歉？
> A. 为他刚刚说出朋友曾约那位女士出去被拒的事【正确，依赖 38→40、36→38】
> B. 为他刚刚提议朋友和那位女士约会【换人：提议约会的是另一位说话人】
> C. 为他打断了女服务员点单【换时刻/场景元素：女服务员在场，但第 40 句并非回应她】
> D. 为他说那位女士的小费会受影响【换时刻：这是第 42 句另一个人说的】

5. **预期核验**：
   - 只给题干选项：四项都是可能的道歉理由。
   - 给台词：大概率答对，T2 只记标签。
   - 审计：需要第 36、38、39、40 句共同决定，判为 cross_utterance_tom，T2 的跨句条件成立。
   - 风险：B 中"谁提议的"取决于第 36 句之前的内容，可能落在窗口外。核验时如果审计判 `requires_gap_info`，这道题会被淘汰。

### 示例 C：T3，d161（Superstore，第 9–15 句）。这条展示的是被拦截的路径。

1. **原始标注**：
   - 9 Dina（Complain）："oh, it's just getting sad at this point."
   - 12 Amy（Taunt）："oh, i'm so sad that i don't get a spot in your little masturbation jail."
   - 13 Dina（Emphasize）："all jails are masturbation jails."
   - 15 Dina（Oppose）："no, you can't prepare for everything, but i can and i always do."
2. **检索**：纯文本标注预计会这样读第 13 句："defensive literal rebuttal"，置信度 medium，alternatives 为 ["deadpan joke"]。这会算作一个开放时刻，T3 得 2+1=3 分，可以进入候选。
3. **证据卡（V1 真实）**：c5，第 13 句，"treating the insult as a literal challenge to be refuted"。观察：0.6 s 皱眉怒视，0.7 s 大声、毫无笑意。竞争解释为 "deadpan comedic joke"，被语气和表情排除。
4. **V1 实际结果**：针对这一时刻出的 d161 q2，两次台词盲答都高置信答对，最终被淘汰。
5. **新流程的拦截点**：证据卡的 `text_reading_check` 会判断，字面读法 "literal rebuttal" 本身就是正确答案。也就是说，台词读法与音视频读法一致，没有需要视频才能排除的解释，应判为 `actually_settled`，于是跳过，不出题。

   如果要保留这一时刻，题目只能改成 T1 或 T2 的形式，例如问"第 13 句在回应谁的哪句话"。

   这说明 T3 在这批情景喜剧中能找到的合格时刻很少，所以只作为探索组。

## 8. 执行顺序（等你决定）

| 步骤 | 费用 | 状态 |
|---|---|---|
| 粗筛、分层抽 60 段、指纹比对 | 0 | 规则已定，未执行 |
| 纯文本标注 60 段 | 约 $0.4 list（估） | 需要新建 prompt、schema 和脚本 |
| 打分排序，分组 30 段 | 0 | — |
| 证据卡、出题、核验（30 段） | 约 $2.4 list（按 V1 实测外推） | 需要改 V1 脚本：加两个输出字段和三套目标规则 |

# RSI 多模态社会心智数据构造 Pipeline：实现细节、统计与真实案例

> 复盘日期：2026-12-01  
> 范围：MIntRec2.0 → TQA V1 pilot/scale → TQA V2 production；仅离线读取代码、Prompt、Schema、配置、JSON/JSONL 和本地视频。未调用模型 API，未重跑实验，未使用 GPU。  
> 原则：以实际代码和历史产物为准；Prompt 中声明但没有代码/实验验证的机制将单独标注。

## 0. 结论先行与数据来源

核心代码与产物：

- V1 driver：`tools/tqa_pilot.py`
- V2 driver：`tools/tqa_v2.py`；共享 verifier：`tools/gdqa_pilot.py`
- 配置：`configs/tqa_pilot_v1.yaml`、`configs/tqa_scale_v1.yaml`、`configs/tqa_v2.yaml`
- Prompts：`prompts/text_annot_v1.md`、`tqa_card_v1.md`、`tqa_generate_v1.md`、`tqa_generate_v2.md`、V2 rewrite/blind/audit prompts
- Schemas：`schemas/text_annot_v1.schema.json`、`tqa_card_v1.schema.json`、`tqa_qa_v1.schema.json`
- V1 pilot：`outputs/tqa_pilot_v1/`
- V1 scale batch：`outputs/tqa_scale_v1/batch_01/`
- V2：`outputs/tqa_v2/batch_01/`、`batch_02/`、`history/`、`export/`
- MIntRec 审计：`D:/dataset/MIntRec2.0/reports/annotation_audit/`

最重要的实现事实：

1. V1 实际顺序是 `select → annotate → rank → cards → generate → verify → score`（`tools/tqa_pilot.py:1-17`）。
2. **定向打分发生在 text annotation 之后**；`scores()` 的 event/dependency/open moment 都来自 Teacher text annotation。
3. Evidence Card 阶段接收**逐句独立 MP4**，不是连续场景；每段含原音轨。原时间缺口不在卡片视频中，Prompt 明示 gaps unavailable。
4. V1 使用 T1/T2 targeted vs random + T3 targeted；V2 取消 targeted/random 和 T3，只按 T1/T2 eligibility 后近似 50/50 平衡分配。
5. V2 为 Student 条件另行拼接单个 640×360、25fps、AAC 视频，中间插入 0.5s 黑场静音；这只用于 blind verification/export，不改变 card/generation 仍使用逐句 clips。
6. 当前定向检索**没有直接使用 318 条 attribution 记录**。TQA 使用人工设计的 T1/T2/T3 和 text annotation 的结构特征；318 只影响早期设计叙事/规则，未作为 per-case retrieval features。
7. V1+scale+V2 新批次实际 cards 为 `30+70+83+81=264`，264 个 unique dialogue，全部 `scene_verdict=usable`，`skip=0`。历史“265”无法由现存主产物复现。
8. V2 最终导出 117 条：T1 66、T2 51（由 stats 的各 run target_valid 相加）；不含 T3。

---

## 1. 整体数据生产流程

### 1.1 V1 实际流程图

```text
MIntRec six TSV + 15,040 utterance MP4
  │
  ├─ [确定性] merge/audit → merged_annotations.csv
  │
  ├─ [确定性] select
  │    train-only + 6–25 lines + ≥2 speakers + max gap≤15s
  │    + sum clip duration≤80s + aggregate request≤22MB
  │    + IntentBench visual fingerprint exclusion
  │    → pool_coarse.json / selection_60.json / intent_labels_withheld.json
  │
  ├─ [Teacher, text-only] annotate
  │    full dialogue transcript with line/speaker/gap; no video/labels
  │    → text_annot.jsonl
  │
  ├─ [确定性] rank
  │    scores(annotation, metadata); T3→T2→T1 scarce-first
  │    + T1/T2 random controls
  │    → ranking.json
  │
  ├─ [Teacher, multimodal] cards
  │    all independent utterance clips + transcript + events/deps/open moments
  │    → cards.jsonl
  │
  ├─ [Teacher, multimodal] generate
  │    same clips + transcript + card + target block
  │    → generated.jsonl
  │
  ├─ [Teacher ensemble-like repeated checks] verify
  │    Q-only ×2 + transcript-only ×2 + blind AV + AV audit
  │    → verified.jsonl
  │
  └─ [确定性] score
       format/gap/shortcut/correctness/evidence/ToM rules
       → scored_questions.jsonl / summary.json / valid_qa_tiers*.jsonl
```

V1 stage functions：`cmd_select` (`tools/tqa_pilot.py:186`)、`cmd_annotate` (`:254`)、`cmd_rank` (`:313`)、`cmd_cards` (`:399`)、`cmd_generate` (`:498`)、`cmd_verify` (`:549`)、`cmd_score` (`:623`)。

### 1.2 V2 实际流程图

```text
排除 V1 已用 dialogue → V1 select/annotate 复用
  → [确定性] assign_targets: T1/T2 eligibility + balance; no T3/control
  → V1 evidence cards 复用
  → [Teacher] tqa_generate_v2 (natural video locator; no line refs in visible QA)
  → [确定性] precheck (internal ids / names / lexical asymmetry)
  → [确定性 ffmpeg] concatenate utterance clips + 0.5s black gaps
  → [Teacher] Q-only×2 + Student-condition blind video + AV audit
  → [确定性] decide → rejected / valid_standard / valid_strict
  → [Teacher] repairable failures rewrite → full re-verification
  → [确定性] global dedup / answer balancing / export
```

代码：`assign_targets()` `tools/tqa_v2.py:602-625`；`generate_v2()` `:626-667`；拼接 `video()` `:202-236`；决策 `decide()` `:365-400`；repair `:400-516`；export `:866-926`。

### 1.3 V1 → V2 主要变化

| 方面 | V1 | V2 |
|---|---|---|
| visible locator | line number/role 描述 | 禁止 line/id/timestamp/name；自然可视定位 |
| targets | T1/T2 targeted+random；T3 targeted | 仅 T1/T2 eligibility，约 50/50 |
| Student view | verifier 看独立 clips，且 blind 有 transcript | 单个拼接视频+声音+Q/options，无 transcript |
| repair | 无 | 根据失败原因有限 rewrite，再全量复验 |
| valid tier | auto accepted/review/rejected；后处理 tier | explicit `valid_strict`（Q-only 两次均无中高置信命中）/standard/rejected |
| production result | 40 个 V1 valid 后待修复；T3 paused | history 修复+2 new batches，最终 117 条 |

### 1.4 哪些是 Teacher，哪些是代码

- **Teacher**：text annotation、evidence card、QA generation、Q-only probe、blind video answer、evidence/ToM audit、V2 rewrite。
- **确定性代码**：数据合并、coarse rules、fingerprint、scores/eligibility、group assignment、schema validators、视频拼接、format/shortcut/correctness verdict、dedup/export。
- **混合边界**：`scene_verdict` 是 Teacher 输出；代码只做弱 gate。`option role`、`modality_requirement` 等先由 generator 自报，再由 audit/规则部分核验。

### 1.5 实际效果概览

- V1 pilot：30 dialogue cards、47 questions；T1/T2 非自动拒绝 21，T3 0/10。
- V1 scale batch01：70 cards、115 questions；T1/T2 有效 tier 21；T3 27 全标 `excluded_T3_paused`，虽旧 summary 中有 5 needs_review。
- V2：batch01 41 valid（30 strict）；batch02 47 valid（25 strict）；history 29 valid（19 strict）；总 117，导出 117，无 dedup collision。来源：`outputs/tqa_v2/stats.json`、`export/export_summary.json`。


---

## 2. 视频筛选与检索（Video Retrieval）

## 2.1 原始数据组织

### 设计目的与实际存储

MIntRec2.0 本地包含 6 个 TSV：`annotations/{in-scope,out-of-scope}_text_data/{train,dev,test}.tsv`。每行 8 个原字段：

```text
Dialogue_id, Utterance_id, Text, Label,
Start_timestamp, End_timestamp, Source, speaker_name
```

对应视频是逐 utterance 独立 MP4：`data/dia{Dialogue_id}_utt{Utterance_id}.mp4` 或 `data01/...`。审计合并产物 `merged_annotations.csv` 增加 split、scope、start_s/end_s、video_file/dirs、ffprobe duration、has_audio、issues、provenance。15,040 行与 15,040 个视频一一对应，0 缺视频、0 无音轨（`annotation_audit.md:§1-2`；`audit_stats.json`）。

- `Label` 是 utterance-level intent；in-scope 有 30 类，out-of-scope 为 `UNK`。
- `Dialogue_id` 聚合同一对话；`Utterance_id` 排序，时间戳也基本单调。
- 代码 `mintrec_by_dialogue()` 只取 `split=train`，按 Dialogue_id group、Utterance_id sort（`tools/tqa_pilot.py:104-113`）。
- `gdqa_pilot.dialogue()` 建立 clip 字段、相邻 gap、episode timestamp、带标签的 Media；但 text annot 输入另由 `transcript_no_labels()` 构造，不含 Label（`tools/gdqa_pilot.py:56-88`；`tools/tqa_pilot.py:226-234`）。

### 视频是否拼接、是否保留音频、缺失区间如何处理

V1 card/generation 不拼成连续视频：把每个 utterance MP4 作为独立 `Media("video", ..., "video/mp4")`，label 标 line/speaker/time。原 MP4 有音轨。对话时间跨度中位只有 56.5% 被 utterance clips 覆盖；缺失区间（沉默、反应镜头、未标台词）**不补齐、不猜测**，Prompt 明示 clips not continuous、nothing in a gap is available。

V2 Student-condition video 才离线拼接：每段归一化 640×360/25fps/H.264/AAC 96k，片段之间插 0.5s 黑场+静音（`tools/tqa_v2.py:202-236`）。它不是按原真实 gap 长度恢复完整剧集。

### 真实原始对话：Dialogue 102

来源：`merged_annotations.csv`；视频 `data/dia102_utt0.mp4` ... `utt6.mp4`。完整记录：

| utt | speaker | episode time | text | original intent |
|---:|---|---|---|---|
| 0 | Glenn | 00:19:59.165–20:03.836 | so, i guess that's it then. | UNK |
| 1 | Nico | 20:03.870–20:06.839 | there's no martin nestle! | UNK |
| 2 | Nico | 20:08.207–20:12.178 | i made them all up, but i am sorry. | Apologise |
| 3 | Glenn | 20:12.211–20:14.881 | that, i find difficult to believe. | UNK |
| 4 | Nico | 20:14.914–20:18.117 | okay, what can i do to show you that i mean it? | Asking for opinions |
| 5 | Glenn | 20:18.150–20:20.186 | well... | Acknowledge |
| 6 | Glenn | 20:22.221–20:24.323 | let me just make a quick call. | UNK |

TQA 对话共 7 clips、21.78s、7.18MB，最大原时间 gap 2.04s。intent labels 被写入 `intent_labels_withheld.json`，不传给 text annotator。

### 局限性

没有 episode ID、受话人、连续场景边界或缺失区间内容；speaker_name 仍会传给 Teacher，虽然 Prompt 要输出时改称 speaker of line N。因此“隐藏人物姓名”是**输出规范**，不是输入匿名化。

## 2.2 规则粗筛

配置：`configs/tqa_pilot_v1.yaml:select`；实现：`coarse_pool()` `tools/tqa_pilot.py:115-137`。

| 规则 | 代码实现 | 作用 |
|---|---|---|
| Train only | `if r["split"] == "train"` | 不消费 dev/test QA 素材 |
| 6–25句 | `min_lines <= len(v) <= max_lines` | 太短缺跨轮结构；太长成本/上下文大 |
| ≥2 speakers | unique `speaker_name` | 排除单人段落 |
| max adjacent gap ≤15s | `max(start[i+1]-end[i])` | 降低缺失剧情依赖 |
| sum clip duration ≤80s | sum ffprobe video duration | 控制视频 tokens/成本 |
| aggregate request ≤22MB | sum file sizes / 1e6 | 控制 inline request |
| exclude pre-used | 17 dialogue IDs | 避免前序实验重复 |
| visual fingerprint | 与 IntentBench 局部视频比对 | 命中则排除；短于阈值标 partial，不当作 cleared |

### 871 → 544 的复核

从 `merged_annotations.csv` 独立按代码重算：train 871，最终 coarse pass 544。因为同一对话可违反多条规则，淘汰原因不能直接相加：

- 多标签命中数：gap 220、line count 101、size 34、duration/missing 28、pre-used 17、speakers 1。
- 按代码检查顺序归为首个淘汰原因：gap 186、lines 99、size 20、pre-used 17、duration/missing 4、speakers 1；合计 327，`871-327=544`。

历史 `pool_coarse.json` 正式记录 544；规则不记录每个 rejected dialogue，故上述 attrition 是按同一源码离线复算。

### 真实通过与排除案例

- **通过 Dialogue 102**：7 lines、2 speakers、max gap 2.04s、21.78s、7.18MB，全部通过；后续产生 strict T1。
- **排除 Dialogue 0**：9 lines、5 speakers、37.77s、17.47MB，其他规则通过，但 max gap 17.98s >15s，故被排除。原始 clips 仍存在，但没有进入 TQA。

## 2.3 定向筛选与任务分配

### 发生顺序

先 text annotation，后 `scores(annotation, meta)`；不是先按原 intent label 或 318 diagnosis 筛视频。`cmd_rank()` 读取 `text_annot.jsonl` 后计算（`tools/tqa_pilot.py:289-350`）。

### T1/T2/T3 准入与公式

```python
T1 eligible = events >= 4 and distinct event actors >= 2 and not show_knowledge_needed
T1 score = min(events,8) + 2*(n_speakers>=3) + any(cause dependency)

long_deps = dependency where distance>=2 OR type in reply/reaction/reference
T2 eligible = len(long_deps)>=2 and not show_knowledge_needed
T2 score = Σ weight(type) + (n_speakers>=3)
weights: reference/cause/knowledge_update=2; reply/reaction=1

open_moment = mental-state line, confidence != high, alternatives nonempty,
              not later-settled, not sarcasm-spelled-out, not prior-context-dependent
T3 eligible = open_moments>=1 and not show_knowledge_needed
T3 score = 2*open_count + min(4,total alternatives) - 2*laugh_track_only_cue
```

来源：`tools/tqa_pilot.py:289-311`。同一 dialogue 可以同时 eligible 多任务，但 V1 assignment 用 taken set，最终只进入一个 group。按 T3→T2→T1 scarce-first，每类取 top 6；T1/T2 random controls 从剩余 dialogue 按 source 分层随机取 6（`:313-350`）。

### V1 targeted/random 与 V2 变化

V1：targeted 是按任务 score 排序；random controls 不要求对应 eligibility，仅从剩余池按节目来源匹配。这比较“结构定向检索”与随机抽样，但 group size 很小。

V2：`assign_targets()` 对全部 annotation 重新算 eligibility；同时符合 T1/T2 时按 `t2_share=0.5` 平衡，单一 eligible 则进入对应任务；不使用 score 排序、不设 control、不设 T3。ranking note 明写：`no T3, no targeted/random split; T1/T2 by eligibility, balanced`（`tools/tqa_v2.py:602-625`）。

### 真实打分案例

- **Dialogue 102**：5 events、2 speakers、T1 score=5 eligible；5 long dependencies，按权重合计 T2=6 eligible；open utt=[6]，T3 score=3 eligible。V2 随平衡分配到 `T1_v2`。
- **Dialogue 800**：7 events、3 speakers、含 cause，使 T1=`7+2+1=10`；2 long deps，T2 score=4；无 open moment，T3 ineligible。最终 `T2_v2`（平衡策略可把双 eligible 分给 T2）。
- **V1 Dialogue 13**：events=6 → T1 score 6；T2 8 个 long deps、score 10；open [0,5,7]、alternatives bonus 3 → T3 score 9；scarce-first 分到 `T3_targeted`。

### 是否真正使用 318 条错误归因检索

**没有。** TQA `scores()` 不读取 neon attribution。`configs/gdqa_pilot_v1.yaml` 的旧 Global arm 曾读取 `diagnosis_source` 的 aggregate counts，并把 option_shortcut/audio/social/event 转成人工 slots；但 TQA 的实际 per-dialogue retrieval 只用 Teacher annotation 的 events/dependencies/open moments 和 speaker count。不存在 `case_id → MIntRec dialogue` 或 318-case embedding/retrieval 映射。因此当前更准确称为**人工任务类型驱动 + 对话结构驱动**，不是 per-failure defect-driven retrieval。


---

## 3. 纯文本预标注（Text Annotation）

### 3.1 设计目的与实际输入

目的：在不看视频时结构化“文字已经确定什么、仍开放什么”，为检索和 AV 对照提供 baseline。`cmd_annotate()`（`tools/tqa_pilot.py:254-287`）发送：

```text
dialogue: {id} ({n_lines} lines)
Transcript (line | gap before | speaker | text):
0 |  | Glenn | ...
1 | +0.0s | Nico | ...
JSON schema: {...}
```

- 输入完整 dialogue，不做窗口切分；有 line、speaker_name、相邻 gap；无绝对 timestamp。
- 无视频/音频。Label 单独写 `intent_labels_withheld.json`，代码 assert 防 label 泄漏。
- **人物姓名没有真正隐藏**：输入仍有 Glenn/Nico；Source/show 名不直接写，但名字可能泄露节目知识。Prompt 仅要求输出改称 speaker of line N。
- 模型配置覆盖为 `gemini-3.8-flash`（实际返回常为 `gemini-3.8-flash-n`），temperature 0.2；annot max output 16,384；workers 4。

### 3.2 Prompt 与字段逻辑

完整 Prompt：`prompts/text_annot_v1.md`；Schema：`schemas/text_annot_v1.schema.json`。核心：

```text
text_reading: most likely mental state ... from words alone
state_type: belief / knowledge / intention / emotion / social_goal / none
confidence; alternatives; settled_by_later_line; needs_prior_context
dependencies: reply/reference/cause/knowledge_update/reaction
events: facts ... without interpretation of feelings
flags: show_knowledge_needed / laugh_track_only_cue / sarcasm_spelled_out_at
```

- 客观事件放 events；主观状态放 lines.text_reading。
- confidence=high 表示文字较确定；medium/low+alternatives 表示开放。`open_moments()` 只收非 high、有 alternatives、未 later-settled、无需 prior context 的 mental state。
- `settled_by_later_line` 指向后续明说状态的行；validator 只查引用存在，未硬检查必须更晚。
- dependencies 由 Teacher 输出；代码只查 line 存在，不验证关系真伪；card 再做 dependency_check。
- show knowledge 令全部任务 ineligible；sarcasm spelled out 排除 open moment；laugh-track-only 使 T3 score -2。

### 3.3 真实案例 A：Dialogue 102（后续 strict T1）

实际 Teacher 输入就是 §2.1 七行 transcript，不含 labels。完整 annotation：`outputs/tqa_v2/batch_01/text_annot.jsonl` dialogue 102。

- line 1：Martin Nestle 不存在，knowledge/high；
- line 2：承认编造并 remorse，emotion/high；alternative=seeks forgiveness；
- line 3：不相信 confession/apology，belief/high；
- line 4：想证明 sincerity/regain trust，social_goal/high；
- line 5 `well...`：state_type=none、medium；alternative=准备提出条件；
- line 6 quick call：intention/medium；alternatives=`verify/arrange test` vs `consult someone before accepting apology`。
- 5 dependencies：1→0 reaction、3→1 reference、3→2 reply、4→3 reply、6→4 reply；5 events；flags 全 false。

`open_moments()` 最终仅 line 6。scores：T1 events=5 score 5；T2 deps score 6；T3 open=[6] score 3。V2 平衡分到 T1。

### 3.4 真实案例 B：Dialogue 800（后续 strict T2）

完整 annotation：`outputs/tqa_v2/batch_01/text_annot.jsonl` dialogue 800。

Lines 0–6 全 high-confidence：Glenn remorse/sick/observes crying/nosebleeds；Garrett realizes nosebleed；Dina believes toxic event、intends evacuation。events=7；dependencies 只有 3→4 reaction、3→5 cause；无 open moments。T1 eligible score 10；T2 eligible score 4；T3 ineligible。V2 平衡分到 T2。

Annotation 已写 Garrett line 4 “realizes own nose bleeding”，说明完整 transcript 跨 line 3+4 可推断答案；但单句 `what? oh.` 不够。

### 3.5 真实案例 C：Dialogue 13（失败 T3）

路径：`outputs/tqa_pilot_v1/text_annot.jsonl` dialogue 13。line 0 `obsessed with gym` 标 social_goal/medium，reading=impress/flirt，alternative=普通 fitness hobby；line 5 `oh` emotion/medium，alternatives=disappointed vs neutral；line 7 trailing departure intention/medium。三者为 open moments；另有 8 dependencies、6 events，T3 score 9，分入 `T3_targeted`。

### 3.6 实际效果与局限

Annotation **确实影响** eligibility/score/group，并把 events/deps/open moments传入 card。但 generation 接收完整 transcript+card，annotation 的影响经过 card 重写。限制：speaker name 未匿名；relations 无硬事实验证；high confidence 可能挡掉可用非语言点；low/alternatives 也可能只是 Teacher 不确定。


---

## 4. 多模态证据卡（Evidence Card）

### 4.1 实际输入与 Prompt

`cmd_cards()`（`tools/tqa_pilot.py:399-448`）发送：按 utterance 排序的**独立 MP4 clips**（原音轨）、完整 transcript（line/episode time/gap/speaker/text）、annotation events、全部 dependencies、open moments。所有任务用同一个 `tqa_card_v1`；代码注释 `same card inputs for every group (no target leak)`。

Prompt `prompts/tqa_card_v1.md`：

```text
Clips are NOT continuous ... nothing in a gap is available.
observations: what can be seen or heard ... Facts only, no interpretation.
inferred_state: interpretation ... hypothesis, not ground truth.
competing_interpretations ... which observation rules it out (or not excluded).
Treat transcript-only annotation as hypotheses to check, not facts.
```

Validator 只查 line、clip_time、ids、open moment coverage，不验证 observation 内容真伪（`card_check()` `tools/tqa_pilot.py:367-393`）。

### 4.2 证据卡字段

Schema：`schemas/tqa_card_v1.schema.json`。

- `observations`：speech_content/prosody/face/gesture_body/scene_context/other_people_reaction/laughter + clip-relative time + fact。
- `inferred_state`：五类 mental state；与客观观察分开。
- `competing_interpretations`：替代状态、文本是否支持、何 observation 排除。
- `transcript_alone`：entry 级 `decides_it/leaves_open/points_elsewhere`。
- `in_scene_facts`：核实 annotation events 或新增 clips facts；`verified` bool。
- `text_reading_check.verdict`：open-moment 级 `confirmed_open/actually_settled/not_a_mental_state`；不要与 transcript_alone 混用。
- `kind`：contextual/nonverbal/both/none。
- `dependency_check.holds`：yes/no/unclear。
- `candidate_points`：建议用于出题的 entry ids。
- `scene_verdict`：usable/skip。

### 4.3 准入机制的真实代码使用

T3 Prompt 要求只用 confirmed_open 或合格 candidate point，但 `gen_check()` 没有硬验证 T3 anchor 对应 confirmed_open。生成前实际 gate：

```python
if scene_verdict != "usable" and not any(f["verified"] for f in in_scene_facts): skip
```

所以 Teacher 即使判 skip，只要有任一 verified fact，仍会生成。Evidence Card 不是严格筛选器（`tools/tqa_pilot.py:515-522`）。

### 4.4 数量复核：264 vs 265 与 zero skip

正式 cards：pilot 30、scale 70、V2 batch01 83、batch02 81，合计 **264 行/264 unique dialogues**；全部 `usable`，skip=0。mock 30 不计生产。历史 265 无法由当前正式产物复现，可能是口误/旧重试计数。

Prompt 的 skip 条件非常苛刻：必须 candidate、非 trivial verified fact、holds dependency 三者都没有；完整对话通常至少有 transcript event 可核实。再加代码 weak gate，几乎不 skip 并不等于 264 段都含优质多模态心智点。

### 4.5 真实 Card：Dialogue 102

纯文本 line 6 只知道 quick call 可能 verify/test，也可能 consult advice。AV card（`outputs/tqa_v2/batch_01/cards.jsonl` dialogue 102）增加：

- c2 line 3：wide grin/chuckle、playful pointing、jovial teasing → 排除 grave skepticism；`points_elsewhere`。
- c4 line 6：mischievous satisfied smile looking toward phone + cheerful/confident delivery → intends to exploit offer/set up favor；排除 serious consultation；`leaves_open`。
- line 6 text check=`confirmed_open`, kind=both。
- 8 facts：新增 f05 driver laughs/points、f08 sly smile/look down；5 dependencies 全 yes。
- scene usable；candidate c1,c2,c4。

AV 将文字的“consult/verify”开放解释具体化为 playful self-serving task，但仍是 Teacher inference，后续 blind verification才提供第二次支持。

### 4.6 真实 Card：Dialogue 800

- c1：`I feel terrible` 的 guilt alternative 被 watery eyes、next-line sick、nosebleed 排除；confirmed_open/both。
- c2：Garrett relaxed/smirking，尚未意识危险；confirmed_open/nonverbal。
- c3：line 4 触摸鼻子、睁眼、surprised `What? Oh` → 此前不知道流鼻血；entry transcript_alone=`points_elsewhere`，text check=`actually_settled/both`（不同粒度）。
- c4 evacuation intent，transcript decides_it。
- dependency 3→4 yes；3→5 cause unclear，因为 Dina 也可能由可见烟雾触发。
- 新增 f08：雾气和捂嘴顾客；为场景事实/干扰项素材。

### 4.7 真实 Card：Dialogue 13

Card 将 line 0 普通 gym talk 改读为 flirt（前倾微笑+playful vocal fry），line 5 neutral `oh` 改读为 disappointment（smile drops+flat prosody），line 7 trailing acknowledgment 改读为立即离开（转身走开），均 confirmed_open。它还新增 f6/f7（walk away / exasperated hands）。但后续 audit 判 line 0 “hands behind back” claim **contradicted**（实际在身前），说明 Card 自身会产生视觉错误，不能当 ground truth。

### 4.8 关键帧与播放建议

关键帧保存于 `reports/assets/data_construction_cases/`。建议播放：Dialogue 102 utt3/4/6；Dialogue 800 utt3–5；Dialogue 13 utt0/5/7–8。单帧仅能核对脸、动作、烟雾，不能验证 prosody、跨轮关系或语气变化。


---

## 5. 定向问答生成（QA Generation）

### 5.0 公共实现、Prompt 与 Schema

V1 `cmd_generate()`：同一组独立 clips+完整 transcript+完整 card+任务 `TARGET_BLOCKS`，调用 `tqa_generate_v1`；V2 改用 `tqa_generate_v2`（`tools/tqa_pilot.py:436-542`；`tools/tqa_v2.py:626-667`）。Schema 共用 `schemas/tqa_qa_v1.schema.json`。

V2 核心增补：最终 Student 只有 scene video+sound+Q/options，无 transcript/line/time/name；stem 必须用 visible appearance/action/order 自然定位；正确项和 distractors 同 semantic depth；Q/options-only reader 不应能偏好正确项（`prompts/tqa_generate_v2.md:4-28`）。

代码 schema validation 真正硬查：slots 完整、A-D 顺序、唯一 correct role=answer、target 合法、evidence line/time、CoT refs、每个 distractor ruled_out_by、fact/card ids、anchor lines、gap_dependency=false。它不自动验证英文语义或 evidence claim 真伪；后续 Teacher audit 负责。

### 5.1 T1：Answer Alignment

**目标**：问某人在一个时刻为何做/说某事或想达到什么；correct 必须回答 why。`TARGET_BLOCKS["T1"]` 要至少两个 distractor 来自 `verified=true` 的 in_scene_facts，角色为 `true_fact_wrong_reason`/`wrong_cause`；所有选项同为 motive/cause；correct 不复用台词特征词；不得 Q-only 可答。

它对应早期 `option_shortcut/answer_alignment` 人工设计目标，但 TQA 不读取具体 318 case。

#### 真实 strict T1-1：Dialogue 102 q1

完整生成记录：`outputs/tqa_v2/batch_01/generated.jsonl` dialogue 102；最终 attempt：`attempts.jsonl`, iid=`n-batch_01-102-q1`。

**Question**: At the end of the scene, why does the driver say that he needs to make a quick call?

- A. To arrange a task for the passenger to carry out as compensation **[correct]**
- B. To verify whether the person the passenger named actually exists **[true_fact_wrong_reason, f02]**
- C. To consult a colleague for advice on whether to accept the apology **[wrong_mind]**
- D. To report to someone that he finds the confession hard to believe **[true_fact_wrong_reason, f04]**

Answer=A；capability=intention；modality=audio_visual；anchor=[6]。Evidence：line3 grin/laugh+point；line4 asks how prove sincerity；line6 mischievous smile+confident prosody。CoT 由 passenger offer → driver teasing → line6 smug cue → arrange favor。B/D 将场景中真实 confession facts 错绑为 call reason；C 是 card 中 transcript-plausible competing interpretation。

最终 `valid_strict`：Q-only 没有中高置信正确命中；Student blind 唯一定位并答 A；audit claims supported/answer unique。说明 card 的竞争解释和事实在此题确实被使用。

#### 真实 strict T1-2：Dialogue 150 q1

路径：`outputs/tqa_v2/batch_01/attempts.jsonl` iid `n-batch_01-150-q1`。最终题：`Near the end of the scene, why does the standing woman say, 'Oh! See?'`；target=T1、strict，经过一次 repair。完整四选项、证据、roles 均保存在该 attempt。正文不复制第二个长 JSON，以原记录为准；它证明 V2 T1 strict 不只单一案例。

### 5.2 T2：Cross-turn Understanding

**目标**：回答必须依赖至少两句/不同说话人，优先 dependency_check holds=yes；问 reply 响应什么、代词指什么、刚学到什么、reaction 原因。distractors 用 wrong_person/wrong_time/wrong_cause/true_fact_wrong_reason；单句不得足够（`TARGET_BLOCKS["T2"]`）。代码还硬检查 T2 anchor+evidence 至少两 lines，否则 `T2:single_line_evidence`；audit 可判 `T2_cross_turn:single_utterance`。

#### 真实 strict T2-1：Dialogue 800 q1（repair 后）

**Question**: Near the middle of the scene, what prompts the man in the blue vest to react with surprise?

- A. He is alarmed to notice that blood is dripping from the other man's nose. **[wrong_person, f05]**
- B. He realizes that his own nose is bleeding after the other man points it out. **[correct]**
- C. He is alarmed after hearing the other man announce that he feels sick. **[wrong_time, f01/f03]**
- D. He is startled to hear an emergency broadcast ordering people to evacuate. **[wrong_time, f07/f09]**

Answer=B；capability=knowledge；visual_needed；anchor=[3,4]。Evidence：line3 verbal pointer；line4 touch own nose；line5 announcement occurs later。初稿 stem 写了 `touches his face and gasps`，Q-only 2/2 猜中；V2 rewrite 删除泄漏动作，改为 `react with surprise`。修复后 Q-only 两次都错，Student blind 在拼接视频 12s 唯一定位、B/high，audit 三 claims supported、所有 role holds、answer unique；最终 `valid_strict`，仅 review `gap:evidence_at_clip_edge`。

#### 真实 strict T2-2：Dialogue 75 q1

路径：`outputs/tqa_v2/batch_01/attempts.jsonl` iid `n-batch_01-75-q1`。最终题：`Near the end of the scene, what prompts the woman in the red coat to introduce the man on her right?`；target=T2、strict。完整 options/evidence/roles 在原行。与 Dialogue 800 一样通过 Student-condition blind 和 Q-only gate。

### 5.3 T3：Social Mind

Prompt 定义：只用 card `confirmed_open` 或 transcript-plausible competing interpretation；T3a 由多 lines/people contextual resolution，不能单句明说；T3b 由 prosody/face/gesture/timing 解开，文字本身应指向别的 reading，并必须有 `transcript_reading` distractor。capability 五类沿用 schema：belief/knowledge/intention/emotion/social_goal。

#### V1 实际结果与失败原因

- Pilot：T3 generated 10（T3b 9、T3a 1），**0 passed/review**，全部 auto_rejected。9/10 transcript suffices，9 modality misclaim，6 Q-only shortcut，另有 claim unsupported 1、blind disagrees 1。
- Scale batch01：T3 generated 27（24 T3b、3 T3a）；旧 summary 有 5 needs_review，但最终 tiers 全部 27 标 `excluded_T3_paused`，0 纳入有效集。主要 hard：T3 transcript suffices 20、modality misclaim 20、Q-only 10，另有 ambiguity/explicit/unsupported。
- V2 `assign_targets()` 只建 T1_v2/T2_v2，T3 完全停用。

失败不是单一原因：素材确有非语言时刻，但生成器常把正确项写成“唯一更深、更社会化”的答案，Q-only 即可猜；完整 transcript 常已足以推断；card claim 偶有错；T3b hard 标准要求 text runs 两次中高置信都正确即淘汰，确实严格，但问题也真实存在。

#### 失败 T3-1：Dialogue 13 q1

Q: When the man in the blue vest speaks in line 0, what is his primary social goal?

- A Flirting ... drawing playful attention to his physique **correct**
- B casual small talk about workout habits **transcript_reading**
- C genuine self-consciousness **wrong_mind**
- D deflecting after supervisor reprimand **wrong_time**

证据仅 line0 posture + playful vocal fry；audio_visual。失败：Q-only 两次 medium 都猜 A，transcript 两次 high 猜 A；audit 还判 e1“hands behind back” contradicted，D 的 wrong_time role 不成立，实际场景没有 reprimand。hard=`T3b:transcript_suffices`, `evidence:claim_unsupported`, modality misclaim, Q-only shortcut。

#### 失败 T3-2：Dialogue 13 q2

Q: When the man in the orange safety vest says "oh" in line 5, what does his reaction reveal about his attitude?

A empathy；B disappointment/loss of interest after denied bathroom **correct**；C neutral acknowledgment **transcript_reading**；D persistent amusement from workout compliment。Q-only 两次 medium 都猜 B，transcript亦可由前文拒绝直接得出；hard 为 transcript_suffices + modality misclaim + shortcut。非语言 cue 确实加强 B，但不是必要条件。

另一个不同错误机制见 Dialogue 250 q2：Teacher blind disagree + Q-only shortcut（`generated.jsonl` dialogue 250；`scored_questions.jsonl` uid 250:q2），说明 T3 也有答案正确性问题。

### 5.4 QA 完整输出结构与字段来源

`schemas/tqa_qa_v1.schema.json` 的真实结构：

- Teacher 新生成：question/options/answer/target_category/capability/evidence/cot/modality fields/speakers/gap/card refs/anchors。
- 继承引用：`card_entries`、option `fact_ids` 指 card IDs；anchor/evidence line 指上游 dialogue。
- option fields：label/text/role/ruled_out_by/fact_ids。
- evidence：id/utt/modality/clip_time/observation；CoT 2+ steps 引 evidence ids。

真正参与下游硬/软核验：option length/paraphrase、evidence count/lines/modalities/times、Q-only、Student blind answer/other defensible/answerability、audit claim support/roles/identity/uniqueness/ToM depth/capability、gap edge、natural locator。`cot` 的引用完整性由 code 校验，但其逻辑正确性主要靠 audit，不是形式证明。

### 5.5 第二道真实 Strict T1/T2（完整选项）

**T1 — Dialogue 150 q1**（`outputs/tqa_v2/batch_01/attempts.jsonl`, `n-batch_01-150-q1`, attempt 1）：

> Near the end of the scene, why does the standing woman say, 'Oh! See?'
>
> A. To show that what she just observed confirms her suspicion about their coworker. **[correct]**  
> B. To show that what she just observed validates the explanation proposed by the man in the plaid shirt. **[wrong_cause, f7]**  
> C. To show that what she just observed confirms her suspicion that a customer is waiting at the counter. **[wrong_mind]**  
> D. To show that what she just observed confirms that the seated coworker finished sorting his items. **[true_fact_wrong_reason, f2]**

Answer=A；capability=social_goal；audio_visual。Evidence 是 line4 对 coworker strange 的判断、line6 eyes widen、line6 triumphant rising `Oh! See?`。最终 hard=[]、blind=A/high；Q-only 一次 A/low、一次错 B/medium，故仍为 `valid_strict`。

**T2 — Dialogue 75 q1**（同文件，`n-batch_01-75-q1`, attempt 0）：

> Near the end of the scene, what prompts the woman in the red coat to introduce the man on the porch to her companions?
>
> A. Being caught by the man while frantically trying to flee the house. **[correct]**  
> B. Her companion announcing that the electric cart's battery died. **[wrong_cause, f5]**  
> C. Her companion asking what the plan was after knocking on the door. **[wrong_time, f1]**  
> D. Her companion warning her that visiting the house would be a mess. **[wrong_person, f3]**

Answer=A；capability=social_goal；audio_visual。Evidence line11 porch man asks `Is that you?`、红衣女人蹲在逃跑用 cart 旁、line12 她迅速转身介绍。Q-only 两次都错选 B；blind=A/high；hard=[]，`valid_strict`。

---

## 6. 完整端到端真实案例

## 6.1 Case A — Dialogue 102：T1 Strict 完整链

### 阶段 1：原始 MIntRec2.0 对话与 clips

原始来源为 `D:/dataset/MIntRec2.0/reports/annotation_audit/merged_annotations.csv`；视频是 `data/dia102_utt0.mp4` 至 `utt6.mp4`。完整对话已列于 §2.1。它包含 confession/apology → driver disbelief → passenger asks how to prove sincerity → driver says quick call 的连续互动。

- 7 utterances，2 speakers；sum clips 21.78s；7.18MB；max episode gap 2.04s。
- 原 intent labels 存在，但 text annotator 不可见。
- 每个 clip 含音频；缺失 gap 未恢复。

### 阶段 2：规则粗筛

所有硬规则通过：train、7∈[6,25]、2 speakers、gap≤15s、duration≤80s、size≤22MB；fingerprint 状态记录在 `selection_60.json`。这一步只说明可安全送入 Teacher，不说明存在好题。

### 阶段 3：Text Annotation

路径：`outputs/tqa_v2/batch_01/text_annot.jsonl`，`dialogue_id=102`。关键新增信息：

1. 把 line 1–4 的 confession/doubt/prove-sincerity 关系结构化为 events 与 dependencies。
2. 把 line 6 `let me just make a quick call` 标 intention/medium，并保留两种 text-only alternatives：安排验证/测试，或咨询第三方是否接受道歉。
3. `6→4 reply` 明确 quick call 是对 passenger “what can I do” 的回答。

因此 annotation 不给最终答案，而是标出 line 6 是开放时刻。结构分数：T1 eligible/score 5，T2 eligible/score 6，T3 eligible/score 3。

### 阶段 4：任务分配

V2 不按最高 score，也不做 targeted/control；在双 eligible 对话中按全局 50% T2 share 平衡，Dialogue 102 最终进入 `T1_v2`。路径：`outputs/tqa_v2/batch_01/ranking.json`。

### 阶段 5：Evidence Card

路径：`outputs/tqa_v2/batch_01/cards.jsonl` dialogue 102。Card 用 AV 把文字开放性具体化：

- line 3 driver wide grin/chuckle、playful pointing、jovial tone，排除 grave skepticism；
- line 4 passenger vulnerable/earnest，确实想证明 sincerity；
- line 6 driver mischievous/satisfied smile + cheerful/confident prosody，支持“已经想到一个可让 passenger 执行的任务”，排除“认真咨询是否接受道歉”；
- line 6=`confirmed_open/both`；scene=`usable`；five dependencies 全 yes。

Card 相比 annotation 增加了 facial/prosodic evidence、竞争解释的排除依据和新增事实 IDs。

### 阶段 6：QA Generation

完整原始生成见 `outputs/tqa_v2/batch_01/generated.jsonl` dialogue 102：

> **Question:** At the end of the scene, why does the driver say that he needs to make a quick call?
>
> **A.** To arrange a task for the passenger to carry out as compensation  
> **B.** To verify whether the person the passenger named actually exists  
> **C.** To consult a colleague for advice on whether to accept the apology  
> **D.** To report to someone that he finds the confession hard to believe  
> **Answer: A**

Metadata：target=`T1_answer_alignment`；capability=`intention`；modality=`audio_visual`；anchor=[6]；card entries c2/c3/c4。

Distractor 设计：B 复用 f02（Martin Nestle 不存在），D 复用 f04（driver says difficult to believe），均为 `true_fact_wrong_reason`；C 是 Card 中 transcript-plausible `wrong_mind`。Evidence e1/e2 是 line3 laugh/point，e3 是 line4 prove-sincerity offer，e4/e5 是 line6 smirk/prosody。

### 阶段 7：自动核验与最终结果

最终 attempt：`outputs/tqa_v2/batch_01/attempts.jsonl`, iid=`n-batch_01-102-q1`, attempt 0。

- precheck：无 internal line/id/name 问题；
- Q-only ×2：未形成中高置信正确命中，因此无 shortcut hard failure；
- Student-condition blind：在拼接视频中唯一定位结尾时刻，答 A，无 other defensible，answerable=true；
- audit：核对 evidence claims、distractor roles、identity、answer uniqueness、capability；无 hard reason；
- final tier=`valid_strict`。

### 每阶段给下一阶段增加什么

粗筛提供可传输素材；annotation 给开放 intention 和跨轮 reply；Card 提供非语言 disambiguation 与 scene facts；generator 把真实事实错绑为 distractors；blind/audit 验证 Student 可定位且唯一作答；Q-only gate 排除选项格式捷径。

### 关键帧与播放范围

- `reports/assets/data_construction_cases/d102_u3_0.5s.jpg`：driver 对 confession 的表情；
- `reports/assets/data_construction_cases/d102_u6_1.0s.jpg`：quick-call 时刻。
- 建议依次播放 utt3（全 clip）、utt4（全 clip）、utt6（全 clip）。单帧不能验证 jovial/mischievous prosody，也不能单独证明 6→4 reply。


## 6.2 Case B — Dialogue 800：T2 Strict，Q-only 失败→rewrite→通过

### 阶段 1：原始对话与规则粗筛

原始七行见 §2.3：Glenn 从 apology/feeling sick，说两人哭、两人鼻子流血；Garrett 回 `What? Oh.`；Dina 宣布 code orange 并疏散。视频 `data/dia800_utt0.mp4`...`utt6.mp4`。

- 7 lines、3 speakers、16.90s、7.69MB、max gap 6.37s；全部 coarse rules 通过。
- dialogue 的关键是 Garrett 的 knowledge update 只能通过前一人指出鼻血 + 自己触摸鼻子的反应理解。

### 阶段 2：Text Annotation 与结构分配

路径：`outputs/tqa_v2/batch_01/text_annot.jsonl` dialogue 800。

- 7 objective events；3→4 reaction、3→5 cause 两个 long dependencies。
- text annotation 把 line4 标为“surprised realization own nose bleeding”；没有 open moments。
- T1 score=10（7 events+≥3 speakers+cause）；T2 score=4；T3 ineligible。
- V2 平衡分配为 `T2_v2`，说明 assignment 不等于选最高 score。

### 阶段 3：Evidence Card

Card 增加/核实：

- line2 Garrett smirk/relaxed，最初没意识到真实 hazard；
- line3 Glenn 指向双方鼻血；
- line4 Garrett 触摸自己鼻子、睁眼、surprised gasp → knowledge update；
- line5 可见 smoke，Dina 宣布 evacuation；
- 3→4 holds=yes；3→5 unclear（Dina 也可能由烟雾触发）。

scene usable。它为 T2 提供跨说话人 reaction 证据，并把别人的鼻血、先前 sick、后续 evacuation 变成 wrong_person/wrong_time distractor 素材。

### 阶段 4：初稿 QA

原始 generated q1：

> **When the man in the blue vest touches his face and gasps, what prompted his reaction?**
>
> A. He is alarmed to notice that blood is actively dripping from the other man's nose.  
> B. He realizes that his own nose is bleeding after the other man points it out. **[correct]**  
> C. He feels sudden nausea after hearing the other man announce that he feels sick.  
> D. He is startled to hear an emergency broadcast ordering people to evacuate.

roles：A wrong_person(f05)，C wrong_time(f01/f03)，D wrong_time(f07/f09)。Evidence line3 speech + line4 gesture + line5 later announcement；capability=knowledge，visual_needed，anchors=[3,4]。

### 阶段 5：初稿为什么被拒

`attempts.jsonl` iid `n-batch_01-800-q1`, attempt 0：Q-only 两次均从 stem 的 `touches his face and gasps` 直接联想到“发现自己鼻子流血”，2/2 正确并有 medium/high confidence，触发 `shortcut:question_options_only`。这不是视频证据不足，而是 stem 把决定性动作说出来了。

### 阶段 6：自动 rewrite

`feedback_for()` 把两次 Q-only reason 传给 `tqa_rewrite_v2`，要求删除可猜线索、保持 answer label 和 metadata。attempt 1 meta：

- mode=`stem_and_options`；
- locator types=`person_appearance, scene_position, visible_action`；
- rationale：删除“touches his face”，改用人物+场景中段+surprise，自然定位而不泄答案；平衡选项长度/可行性。

最终题：

> **Question:** Near the middle of the scene, what prompts the man in the blue vest to react with surprise?
>
> **A.** He is alarmed to notice that blood is dripping from the other man's nose.  
> **B.** He realizes that his own nose is bleeding after the other man points it out.  
> **C.** He is alarmed after hearing the other man announce that he feels sick.  
> **D.** He is startled to hear an emergency broadcast ordering people to evacuate.  
> **Answer: B**

Evidence/CoT/fact IDs/anchor metadata保持不变；只重写 visible wording。

### 阶段 7：rewrite 后完整复验

- Q-only run0 在 shuffled order 中选 A，错误；run1 也选 A，错误。shortcut 消失。
- Student blind：anchor=`unique`，拼接视频 12.0s；答 B/high；依赖 10s Glenn 指出 Garrett 鼻血 + 12s Garrett 擦鼻/发现血；无其他 defensible，answerable=true。
- audit：e1/e2/e3 全 supported；A wrong_person=yes，C/D wrong_time=yes；identity/unique answer 均 yes；tests=`cross_utterance_tom`；capability knowledge match；probes event_tracking。
- 决策：hard=[]；tier=`valid_strict`；仅 review=`gap:evidence_at_clip_edge`。locator anchor 映射到 utt3 且 on_target=true。

注意 metrics 中 `target_hit=false`，因为 audit probes_category 是 event_tracking，与某个旧 target mapping 不同；它不构成 hard failure。这说明 valid 并不等于所有自报类别完全一致。

### 关键帧与播放范围

- `d800_u4_0.4s.jpg`：Garrett 触摸鼻子/惊讶；
- `d800_u5_1.0s.jpg`：Dina/烟雾的后续时刻。
- 建议播放 utt3→utt4→utt5 全部。关键知识更新需要 line3 speech 与 line4 visual/prosody，单帧不够。


## 6.3 Case C — Dialogue 13：T3 失败、证据矛盾与 Q-only shortcut

### 阶段 1：原始对话与粗筛

视频：`data/dia13_utt0.mp4`...`utt8.mp4`。对话：Nico 说 obsessed with gym；另一男子称赞后索要 bathroom badge；Nico 因怕老板拒绝；对方 `oh` 后离开；Nico 追说还没交换 stretching tips。

- 9 lines、2 speakers、33.03s、14.74MB、max gap 7.67s；通过 coarse filter；fingerprint=`no_overlap_found_partial`。

### 阶段 2：Text Annotation 与 targeted assignment

- line0 social_goal/medium：flirt/impress vs ordinary hobby；
- line5 emotion/medium：disappointed/surprised vs neutral；
- line7 intention/medium：accept refusal and disengage vs neutral acknowledgment；
- open=[0,5,7]；events=6；dependencies=8；T3 score=9。

V1 按 T3 scarce-first/top-score 分入 `T3_targeted`。这里 retrieval 的确找到了文本开放、可由非语言解释的候选时刻。

### 阶段 3：Evidence Card

Card（`outputs/tqa_pilot_v1/cards.jsonl` dialogue 13）判：

- line0 前倾微笑、playful vocal fry → flirt，不是 casual hobby；
- line5 smile drops + flat `oh` → disappointment，不是 neutral empathy；
- line7 转身走开 → immediate disengagement；
- line8 Nico 举手/挫败 → 对对方离开不满。

text checks line0/5/7 均 confirmed_open；scene usable；candidate c0,c2,c3,c4。新增 f6 walk away、f7 exasperated hands。

但后续独立 audit 发现 card/generator claim e1 写“hands clasped behind his back”，实际 clip 中手在身前，判 `contradicted`。这说明 evidence card 的“事实”必须再审，不能因结构化就视为真值。

### 阶段 4：T3 q1 生成与失败

完整问题见 §5.3。Answer A=flirting；B=casual gym talk（transcript_reading）；C=self-conscious；D=after supervisor reprimand。

失败链：

1. **Q-only shortcut**：两次无视频均 A/medium。理由明确说 A 是“更深层 pragmatic/social intent”，而 B/C 是表面 fitness；正确项在心理深度上独特。
2. **Transcript suffices**：两次带 transcript 都 A/high；后续 `bad boy`、`stretching tips` 已明确 flirt，故 T3b 声称必须 AV 不成立。
3. **Evidence contradiction**：audit 判 e1 hands position contradicted。
4. **Distractor role 不成立**：D 声称 wrong_time，但 scene 中从无 supervisor reprimand，属于虚构，不是另一个真实时刻。
5. Audit 实际判断 tests=`single_utterance_inference`、independent evidence=1，深度不足。

最终 hard：`T3b:transcript_suffices`、`evidence:claim_unsupported`、`modality:claimed_av_but_transcript_suffices`、`shortcut:question_options_only`；auto_rejected。

### 阶段 5：T3 q2 生成与失败

Q 问 line5 `oh` 的 attitude；B disappointment after bathroom denial 为正确。Card 的 face/prosody cue 合理，但：

- Q-only 两次都 B/medium：stem+选项已经给出高度典型的“denied bathroom → deflated oh”叙事；
- transcript 两次中高置信正确：前一行明确拒绝 badge，因果无需视频；
- 因而 hard=`T3b:transcript_suffices`, modality misclaim, shortcut。

即非语言 cue **支持**答案，也不代表它是**必要**证据；T3b 的失败正是必要性标准未满足。

### 阶段 6：最终淘汰与意义

Pilot 10 个 T3 全自动拒绝；Dialogue 13 两题均未进入有效集。V2 最终直接不分配 T3。该案例说明 T3 failure 同时来自：

- 数据文本本身已经泄露心智答案；
- generator 把 correct 写得更“社会心理学”；
- distractor 不是都由真实场景事实构成；
- card observation 可能错误；
- verifier 的 T3b 必要性标准严格但合理。

### 关键帧与播放范围

- `d13_u0_1.0s.jpg`：开场 gym talk 姿态；可人工核对手在身前/身后争议；
- `d13_u5_0.5s.jpg`：`oh` 的表情；
- `d13_u7_1.0s.jpg`：转身离开。
- 建议播放 utt0、utt4–5、utt7–8。prosody 和跨轮因果不能用单帧验证。


---

## 7. 实际实现与设计目标的差距

### 7.1 Text Annotation 是否真正影响 generation？

**影响了 retrieval，但对生成的直接约束较弱。** `scores()` 完全依赖 annotation events/dependencies/open moments，决定 eligibility 和 V1 groups/V2 assignment；`card_inputs()` 将这些字段送给 card。但 generator 不接原 annotation JSON，只接 transcript+card。若 card 重述或偏离 annotation，代码没有 lineage consistency check。Dialogue 102/800 证明 dependencies 被实际利用；Dialogue 13 则证明 open moment 可能在 card/generation 后退化为 Q-only shortcut。

### 7.2 Evidence Card 是否真正筛选？

**主要是 evidence enrichment，不是有效 gate。** 264/264 cards usable，skip=0；代码即便 scene=skip，只要任何 verified fact=true 仍生成。Card 的 positive contribution 在 Dialogue 102（competing interpretation→C distractor）和 800（facts→wrong time/person）可见；negative evidence 是 Dialogue 13 card observation 后被 audit 推翻。

### 7.3 Generator 是否使用 competing interpretations 与 scene facts？

有使用，但不稳定：

- Dialogue 102 C 直接来自 card 的 consult-advice alternative，B/D 用 f02/f04 true facts；
- Dialogue 800 A/C/D 均绑定 f IDs；
- Dialogue 13 q1 B 来自 transcript alternative，但 D 虚构 supervisor reprimand，claimed wrong_time 不成立。

Schema 只保证 IDs 存在，不保证 option 文本忠实复用事实；Teacher audit 才发现 role failure。

### 7.4 T1/T2 是否真正多模态？

并不统一。T1/T2 Prompt 允许 transcript answer；V1 score 对非 T3 不把 transcript sufficiency hard reject。许多题实质 text-sufficient。V2 strict 只严格要求 Q/options-only 不可猜，并不硬要求 transcript-only 不可答；V2 Student blind 无 transcript，但能靠音视频中的 speech content。因此“多模态数据”成立，“必须视觉/语气”未必。Dialogue 800 需要视觉动作增强定位/knowledge update；Dialogue 102 用 nonverbal 区分意图；其他 valid 可能主要听台词即可。

### 7.5 证据能否排除所有错误选项？

只有经过 blind+audit 的个案有较强支持，且仍是同类 Teacher judge。Code 检查每个 distractor 有 `ruled_out_by` 字符串，却不解析其逻辑。Audit 的 `role_holds/answer_unique/claim verdict` 是关键二次检查；但没有人类 adjudication，也没有多模型独立验证。`gap:evidence_at_clip_edge` 在 V2 大量出现（batch01 71，batch02 68），提示 clip 边界证据仍需谨慎。

### 7.6 为什么 Q-only shortcut 是主要淘汰原因？

V2 first/final hard：batch01 shortcut 69→49；batch02 final 44；history final 5。原因在真实产物中包括：

- stem 复述决定性动作（Dialogue 800 初稿 touches face）；
- correct 唯一“深层、心理化、社会合理”（Dialogue 13 q1 flirting）；
- correct 唯一具体、语法完整或与问题自然搭配；
- distractors 用错人/错时过于荒谬，反衬 correct。

V2 rewrite 能修显式 locator leakage（Dialogue 800），但无法总修正选项语义层级或数据本身明显因果。

### 7.7 当前能否称为 defect-driven？

严格说只能称为 **defect-inspired / task-conditioned**：

- T1 对应 option shortcut/answer alignment；T2 对应 event/cross-turn；T3 对应 social mind；
- 但 retrieval 没读 318 attribution records，也没有按 defect case 的 evidence signature 找匹配视频；
- 生成目标是人工抽象任务，检索特征是 dialogue events/deps/open moments。

因此“缺陷驱动”是设计动机，不是实现上的 per-error data routing。

### 7.8 只存在于 Prompt、尚无硬验证的机制

- observations 与 inference 分离：schema 分字段，但 observation 是否含解释只能靠 audit；
- “合理竞争解释”：无代码语义检查；
- correct/distractors 同 semantic depth：V2 Prompt 强调，只有 Teacher audit/Q-only 间接检查；
- T1 至少两 fact-bound distractors：V1 只是 review flag，不总 hard reject；
- T2 真跨轮：有 line-count hard check和 audit，较强，但两行也可能只是 literal recall；
- T3 confirmed_open：Prompt 要求，generator validator 未硬绑定；
- no gap dependence：自报 true 会 hard reject，未声明的隐性 gap 只能靠 audit/edge rule；
- capability 标签：Teacher 自报+audit match，不是机制测试。

### 7.9 有实验支持 vs 尚未验证

**有历史实验支持**：coarse 871→544；V1 targeted/random 小样本产率；T3 Q-only/transcript failure；V2 natural locator+blind verification；rewrite 对部分 shortcut 有效；最终 117 valid、55 strict new batches +19 strict history（总 strict 74）。

**尚未完成验证**：117 条的人类正确率；Teacher evidence timestamp/claims 全量准确率；strict QA 对真实 Student/RL 训练的增益；T1/T2 对各模态的因果依赖；与 318 defects 的机制 predictive validity；训练后是否修复原 bad cases。

### 7.10 历史报告与真实实现的差异

1. Cards 是 264，不是 265（按现存正式 JSONL）。
2. Card skip 实际 0，不能叙述成强筛选。
3. V2 不再 targeted/random，也没有 T3。
4. V2 strict 的核心是 Q-only + blind/audit correctness，不等于“transcript 不可答”。
5. V2 拼接视频是人工 0.5s 黑场，不恢复原 gap。
6. 318 attribution 没进入 per-dialogue retrieval。
7. 原 intent label 虽 withheld from annotator，但 speaker names 未匿名；show/character leakage 并非完全消除。

---

## 8. 关键帧索引与使用说明

| 文件 | 对话/证据 | 建议配合播放 |
|---|---|---|
| `d102_u3_0.5s.jpg` | driver 对 confession 的笑/指向 | d102 utt3 |
| `d102_u6_1.0s.jpg` | quick-call 时的脸/手机方向 | d102 utt6 |
| `d800_u4_0.4s.jpg` | Garrett 摸鼻/惊讶 | d800 utt3→4 |
| `d800_u5_1.0s.jpg` | Dina 与烟雾后续 | d800 utt5 |
| `d13_u0_1.0s.jpg` | gym talk 姿态及 claim 冲突 | d13 utt0 |
| `d13_u5_0.5s.jpg` | flat `oh` 表情 | d13 utt4→5 |
| `d13_u7_1.0s.jpg` | 转身离开 | d13 utt7→8 |

目录：`reports/assets/data_construction_cases/`。所有图为原 utterance MP4 的 clip-relative 时间；不是 episode absolute timestamp。单帧不支持语气、说话内容、先后或跨轮因果结论。

## 9. 汇报用一句话总结

> 实际 Pipeline 先用 MIntRec train dialogue 的长度、人物、gap、时长和请求大小做确定性粗筛，再由 text-only Teacher 抽取 events/dependencies/open mental-state moments，代码按这些结构分配 T1/T2/T3；同一批逐句音视频由 Teacher 制成 evidence card 和 QA，最后经 Q-only、Student-condition blind video、evidence/role/ToM audit 与代码规则裁决。V2 的实质改进是自然视频定位、Q-only 失败驱动 rewrite 和单视频 blind verify；但 evidence card 几乎不做筛选，T3 因 transcript/Q-only 足够与证据错误被停用，检索也没有直接消费 318 条归因，因此当前是 task-conditioned、defect-inspired，而不是严格 per-defect-driven 的数据生产。


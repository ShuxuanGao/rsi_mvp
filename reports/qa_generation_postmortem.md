# QA 生成复盘（任务 1，离线分析）

日期：2026-11-23。本次只读取已有代码、Prompt、配置、日志和结果，没有调用 API，没有修改任何文件或实验结果。
标记约定：**[证据]** 指可以在文件中复现的事实；**[推断]** 指由证据推出、尚未人工确认的判断；**[假设]** 指目前没有证据支持或反驳的猜测。

主要依据：
- Batch 1：`tools/rsi_v1_batch1.py`、`configs/rsi_v1_batch1.yaml`、`outputs/rsi_v1_batch1/`（`qa_all.jsonl` 中的 6 道题，`videos.jsonl` 和 `videos/<id>/` 下 30 个视频的记录）
- 之前两轮：`outputs/synth_targeted_v1/`（8 道题）、`outputs/mvp_r1_840_qa_r1/`（2 道题）
- 诊断：`outputs/teacher_diagnosis_neon_v1/`

---

## 1. 现有 Pipeline 的真实实现（Batch 1，2026-11-20）

| 阶段 | 实际做法 | 实际结果 [证据] |
|---|---|---|
| 0 选视频 `cmd_select` | 用正则解析 annotation 动作串，打分层标签 S1–S4（`strata_tags`，第 71–89 行）；排除泄漏检查 v1 标记的视频；固定种子分层抽样 | 973 个视频中 803 个被泄漏 v1 标记排除。可选池：S1 22、S2 53、**S3 0**、S4 35。S3 的 4 个名额改由 S2 补，最终 S1 12 / S2 14 / S4 4 |
| 1 视频解析 `event_parser_v2` | Gemini 3.8 Flash 看视频（fps=2，默认低分辨率）。annotation 只作"提示"，需要自己对齐；输出事件和 `visible_evidence_intervals`。代码用 `usable_events_v2` 过滤出可用事件 | 每个视频的可用事件只有 1–6 个，3 个视频少于 2 个。annotation 的 99 个非 walk 动作中，解析出约 24 个物体交互（`human_review/parser_coverage.md`） |
| 2 证据抽取 `evidence_extract_v3` | 模型读取视频和可用事件，提议 episode（共 6 个子类型）；`gate_episode` 做代码门控：至少 2 个时间上分开的事实、揭示事实必须在目标时刻之后、需要竞争解释等 | **30 个视频一共只提议了 6 个 episode**（I3 4 个、I1 2 个），全部自评为 `supported`，**代码门控拒绝 0 个**。其余 21 个视频模型一个 episode 都没提，在 `rejected_subtypes` 中逐个子类型写了"不满足"。报告里的 stop 标签 `no_episode_passed_evidence_gate` 容易误读成"被门控拒绝"，实际情况是模型根本没有提议 |
| 3 出题 `qa_generate_v3` | 只给 episode 文本，不给视频；代码检查选项长度比、相似度、干扰项角色、能力用词、CoT 时间戳 | 6 道题，全部是 Intention |
| 4 核验 `verify` | 4 类独立请求：blind（看视频）、text-only ×2（打乱选项）、claim audit（逐条核对 CoT）、ToM 降级测试（截取从开头到"目标时刻 + 1.5 s"的片段，加上完整视频） | 每道题都跑了一遍 |
| 5 判定 `classify` | 按维度（证据、唯一性、捷径、ToM 匹配、格式）汇总，任一维度失败即拒绝 | 自动通过 2 道，拒绝 4 道。人工审核没有开始（`human_review_template.jsonl` 全部为空，`human_review.jsonl` 不存在） |

之前两轮的情况：
- `synth_targeted_v1`：16 个视频生成 8 道题，全部是"为什么走向/打开某处"。
- `mvp_r1_840`：2 道题，分别是事件排序和物体状态，不是 ToM。

---

## 2. 上一轮典型失败案例

6 道题的情况如下。"目标时刻→揭示事实"指题目问的时刻到揭示答案的那个后续动作之间隔了多久。

| QA | 子类型 | 题目问什么 → 正确答案 | 目标时刻→揭示事实 | 自动结果 | ToM 核验器的判断 |
|---|---|---|---|---|---|
| 3679 | I3 | 走过客厅时的目的 → 拿沙发上的杂志 | 4.0 → 6.5 s（2.5 s） | **通过** | intention，需要 2 个事件 |
| 3688 | I3 | 走进客厅时的目的 → 拿沙发上的玩具 | 3.0 → 6.5 s（3.5 s） | 拒绝：text-only 2/2 答对 | intention，需要 2 个事件 |
| 1850 | I3 | 走过厨房时的目的 → 打开冰箱 | 14.0 → 21.5 s | 拒绝：text-only 2/2 答对 | intention，需要 2 个事件 |
| 1662 | I3 | 拿着酒杯开柜时的目的 → 把酒杯放进去 | 40.5 → 41.5 s（1.0 s） | 拒绝：text-only 2/2，加降级窗口已足够 | intention，需要 2 个事件 |
| 1641 | I1 | 拿起文件夹时的目的 → 放到客厅书桌 | 4.0 → 20.5 s | **通过** | intention，需要 2 个事件 |
| 1603 | I1 | 同一模式（文件夹 → 书桌） | 10.0 → 18.0 s | 拒绝：timestamp_mismatch | intention，需要 2 个事件 |

**类型 A：意图等于下一个可见动作（3679、3688、1850）。** [证据]
- 题目问"走路时的目的"，答案就是几秒后发生的动作。
- 3679 和 3688 是同一个模板：走进客厅，然后从沙发拿东西。3688 被拒，只因为 text-only 猜中了；3679 通过，只因为 text-only 两次都以低置信度选了诱饵"坐沙发"。
- 两题在能力上没有区别，通过与否取决于文本猜测的偶然结果。

**类型 B：动作本身已经包含答案（1662）。** [证据]
- 她拿着酒杯打开柜子，而 4 个选项里只有 B 提到酒杯。
- 揭示事实只在 1.0 s 之后，属于同一条动作链。

**类型 C：跨房间的远期目标（1641、1603）。** [推断]
- 需要追踪约 8–17 秒，比类型 A 难，但仍然是"目标 = 最终结果"，属于物理目标推断。
- 两题都不涉及信念或社会动机（`reports/muma_tom_qa_construction_analysis.md` 第 160–167 行也是这个结论）。
- 1641 的干扰项 B"拿着它走出厨房"在视频里也确实发生了，答案唯一性存疑，但 blind 和 audit 都没有标出来。

**之前一轮（synth_targeted_v1）的 8 道题** [证据]：
- 选项接近同义反复，例如"Why does she walk to the cabinet? → She walks over to reach toward the wooden cabinet."。
- 干扰项的语法和题目不对应：问"why"，选项却是"She entered the kitchen..."，只看句式就能排除。

---

## 3. 问题归因及证据

### 3.1 视频本身不合适（数据层）

1. **MuMA 训练视频只有单人的取放和开关动作，没有音频。** [证据]
   - 训练集唯一的结构化标签是动作串，没有逐角色的目标、信念或社会意图（`muma_tom_qa_construction_analysis.md` §"已发布资产"）。
   - 在这类视频上，"意图"在操作层面只能定义为"后续可见动作揭示的目标"。这本身就接近动作预测。
2. **Belief 所需的材料在可用池里几乎没有。** [证据]
   - annotation 中"打开容器但没拿东西就关上"（真正的空搜索）只有 23 个视频，排除泄漏标记后剩 3 个。
   - 多容器（S3）视频共 181 个，排除后剩 2 个。
   - 未被泄漏标记的视频一共 170 个。
3. **解析覆盖率低。** 99 个非 walk 动作只解析出约 24 个物体交互。
   - [证据] 例如 777：annotation 是"拿酒杯 → 开洗碗机 → 放入 → 关上"，解析器把这几步都标为 `not_visible`。
   - [假设] 原因可能是 fps=2 加低分辨率导致漏检，也可能是 annotation 和画面不一致。人工看帧核对至今没有做，两种原因都没有被排除。

### 3.2 生成约束不足（Prompt 和规则层）

1. **子类型的定义本身就会引出动作预测。** [证据]
   - `evidence_extract_v3` 中，I3 的定义是"中间动作的目的只由后续动作揭示"，I1 是"最终放置位置就是揭示事实"。
   - 门控 `gate_episode` 要求揭示事实在目标时刻之后（`REVEAL_AFTER`）。
   - 这几条组合起来，最容易满足的就是"走路或开柜，然后下一个动作"。
   - Prompt 只禁止了纯动作识别（规则 3："she opened the fridge → to open the fridge"），没有禁止"目的 = 下一个可见动作"。
2. **竞争解释由生成器自己提出、自己排除。** [证据]
   - 例如 3679 的竞争解释是"坐下"和"看电视"，排除理由是"他没有坐下"。
   - 没有任何规则要求竞争解释和正确答案在后续可见行为上一致，也就是"同一物理结果下有多种心理解释"。MuMA 原题恰恰是这样构造的。
3. **"真实但非答案"干扰项被写成了形式不对的选项。** [证据]
   - 例如 "To step inside the living room area"、"To reach up with her hand toward the cabinet"。只看形式就能排除，没有起到对抗捷径的作用。
   - 代码里的相似度检查只比较字面，不判断语义是否也成立；1641 的 B 就是这种情况。
4. **缺陷假设只作为提示文字注入，没有约束生成。** [证据]
   - `defect_basis` 写在配置里，是旧 Teacher（3.8 Flash）关键词聚类的产物，仅以 `defect_note` 和 `defect_basis` 文本出现在 Prompt 中。
   - 选视频、选子类型和核验都不使用它。

### 3.3 验证机制失效（核验层）

1. **降级测试从结构上就拦不住动作预测。** [证据]
   - 片段截到目标时刻 + 1.5 s（`downgrade_post_s`）。只要揭示事实晚于 1.5 s，片段里就不可能出现答案，测试就会通过。
   - 6 道题中有 5 道的揭示事实落在片段之后，只有 1662（间隔 1.0 s）被这一项拦住。
   - 也就是说，这项测试检验的是"答案是否发生在之后"，而这正是动作预测的特征。
2. **ToM 核验器没有"动作预测"这个类别。** [证据]
   - `schemas/verify_tom_v3.schema.json` 中 `tests` 的取值只有 `action_recognition | intention | belief_knowledge | other`。
   - "看下一个动作就能知道目标"的题只能被归入 intention。6 道题全部被判为 `intention`、`declared_capability_matches=true`、`n_independent_events_needed=2`，这一项没有提供任何区分。
3. **真正起过滤作用的只有 text-only，而它衡量的是另一件事。** [证据]
   - 4 道 I3 中有 3 道被 text-only 拒绝。text-only 衡量的是常识能不能猜中，不衡量是否需要 ToM。3679 就是在这一项上侥幸通过的。
   - 设计文档 §6.2 的扩批门槛是"伪 ToM ≤ 10%"，但这个比例依赖人工审核，目前人工审核为 0。
4. **时间戳检查会误拒推理步骤。** [证据]
   - 1603 被拒的理由是 `timestamp_mismatch`。原因是 audit 在 14.0 s 核对了推理步骤 S3，而该步引用的时间点是 9.0/10.5/18.0/19.5 s，最近的也差 3.5 s，超过容差 2.0 s。
   - audit 对这一条的判定其实是 `supported`。代码（`classify` 第 430–434 行）把跨区间的推理步骤也按端点比较，所以这次拒绝属于误拒。
5. **证据门控实际上没有起作用。** [证据]
   - 代码门控 0 次拒绝，6 个 episode 全部自评 supported。过滤几乎完全依赖证据抽取模型是否愿意提议 episode。

### 3.4 选视频的规则有缺陷

- **S1"搜寻"层的标签规则有漏洞。** [证据]
  - `strata_tags` 只检查 open 和 close 之间有没有 `grab`，不检查 `putin` 或 `putback`。
  - 结果 Batch 1 的 12 个 S1 视频**全部**是"拿着东西开柜、放入、关上"的收纳序列，不是搜寻。在整个 annotation 中，被打上 S1 标签的 259 条里有 236 条属于这种情况。
  - 所以 B1/I2 所需的"空搜索"素材实际上没有进入 Batch 1。设计中以 S1 为 Belief 主力的前提不成立。

---

## 4. 可复用资源清单

| 资源 | 位置 | 判断 |
|---|---|---|
| API 调用、缓存、重试、原始日志、成本账本 | `src/rsi_mvp/teacher.py`、`cost.py`；`tools/teacher_diagnosis_neon.py` 中的 `NeonBudget` 和 `TruncationMeter` | **直接复用**。neon 版已修复截断计费漏记；Batch 1 的 `Caller` 还没有接入这个修复 |
| 事件解析 v2（可见区间、annotation 对齐、unknowns） | `src/rsi_mvp/parser_v2.py`、`prompts/event_parser_v2.md` | **可复用**，但覆盖率需要先人工核验（3.1.3） |
| 证据门控的代码规则 | `gate_episode` | **可复用**，但它只能拦住格式问题，拦不住"意图 = 下一动作" |
| 出题后的代码检查（长度比、最长选项、近重复、能力用词、CoT 时间戳） | `code_checks_qa` | **可复用**。近重复检查只看字面 |
| blind / text-only / audit 三个核验器 | `prompts/verify_{blind,text,audit}_v3.md` | **可复用**。text-only 是有效的捷径过滤器；blind 和 audit 在这 6 道题上全部给出"支持"和"唯一"，区分能力没有得到验证 |
| ToM 降级核验器 | `prompts/verify_tom_v3.md`、`schemas/verify_tom_v3.schema.json` | **有明确缺陷**（3.3.1、3.3.2）。不能直接作为 ToM 判据 |
| 维度化判定 | `classify` | 框架可复用；时间戳规则有误拒（3.3.4） |
| 选视频 | `strata_tags`、`cmd_select` | S1 规则有缺陷（3.4） |
| 人工审核工具 | `tools/build_batch1_review.py`、`batch1_review_server.py`、`outputs/rsi_v1_batch1/human_review/` | **可复用**，但审核本身还没开始 |
| 泄漏检查 | `tools/leak_check_v1.py`、`leak_check_fg.py`、`outputs/rsi_v1_leakcheck/` | v1 已完成（803 个风险候选，已知误报高）。前景特征已提取 973 个，但没有找到比较或校准的结果文件，状态按**未完成**处理 |
| MuMA 原题构造分析 | `reports/muma_tom_qa_construction_analysis.md` | 可直接作为"什么才算 ToM 题"的参照：在同一物理结果下比较多种心理解释 |

---

## 5. Bad Case 诊断与生成流程的衔接现状

**可以直接使用的字段（neon 结果，全部 `confirmed=false`，人工审核为 0）。** [证据]

| 文件 | 字段 |
|---|---|
| `attribution_results.jsonl` | `primary_category`、`secondary_categories`、`fine_grained_capabilities`、`student_error_hypothesis`、`evidence_refs`、`human_verification_items`（带时间窗）、`confidence` |
| `blind_answers.jsonl` | 带时间戳和模态的 `evidence`、`reasoning`、`uncertainty`、`option_assessment` |
| `triage_results.jsonl` | `triage`、`text_only_eq_gt`、`language_shortcut_risk` |

这些字段可以作为"缺陷画像"，也可以作为干扰项构造的参照，因为原题中 Student 选中的那个错误选项本身就是一个真实的诱饵样例。

**还没有建立从错因到生成目标的映射。** [证据]
- Batch 1 使用的 `defect_basis` 来自旧 Teacher（3.8 Flash），由 `outputs/synth_targeted_v1/targets.json` 对归因文字做关键词聚类得到。
- neon 的结果还没有接入任何生成配置。
- 目前不存在"case_id → 目标子类型、所需证据、干扰项规则"这样的结构化映射，设计里提到的 `defect_hypotheses.json` 和 `generation_plan.json` 也没有生成过。

**neon 缺陷和 MuMA 素材的匹配度很低。** [证据]
- 318 个候选里，归因引用的证据中有 1090/1211 条是 `visual+audio`。
- 主次类别都不含 audio 的只有 124 个；其中 text-only 又答错（也就是确实需要看视频）的只有 **20 个**；这 20 个里带 intention、belief 或 knowledge 标签的只有 8 个。
- [推断] 用 MuMA 这样的无声视频，最多只能覆盖 neon 缺陷画像里很小的一部分。这和当前"phase 1 只做 MuMA"的范围有冲突，需要你来决定。

---

## 6. 下一步优先解决的问题（按优先级）

1. **先定义并能检测"动作预测"，再谈生成。**
   - 证据：3.2.1、3.3.1、3.3.2；6 道题中 4 道是"目标 = 下一个动作"，而核验器有 5 道无法区分。
   - 需要回答：在本项目里，什么样的 Intention 题才算合格，要可操作、可判定。
   - 现有材料：MuMA 原题"同一物理结果下有竞争解释"这一构造（分析报告 §3），以及 Batch 1 这 6 道题，可以作为正例和反例。
2. **决定数据源范围。**
   - 证据：§5，318 个候选中只有 20 个既不依赖音频、又确实需要看视频；3.1.1–3.1.2，可用池只剩 170 个视频，其中空搜索 3 个、S3 2 个。
   - 如果继续只用 MuMA，Belief 基本没有可用素材，Intention 也只能做物理目标。
   - 这是范围决策，由你确定。
3. **建立 neon 诊断到生成目标的映射，并先做小规模人工确认。**
   - 证据：§5，映射不存在，`defect_basis` 还是旧 Teacher 的关键词聚类；318 条归因的人工审核为 0。
   - 没有映射，就无法回答"生成的数据针对的是哪个 Student 缺陷"。
4. **修复两个已确认的流程缺陷。** 二者都已有证据，改动范围小。
   - S1 选视频规则（3.4）：S1 实际全是收纳序列。
   - 时间戳误拒（3.3.4）：1603 被误拒。
5. **完成两项未结的人工核验，再决定是否扩批。**
   - 证据：3.1.3、§1。
   - 一是看帧确认解析器的漏检（99 个动作只解析出约 24 个）。
   - 二是人工审核 Batch 1 的 6 道题（模板为空）。
   - 另外，前景泄漏检查没有找到最终结果，扩大视频池之前需要先补上。

以上都是待你审查的问题清单，不是方案。本阶段没有修改任何代码、配置或 Prompt，任务 2 也还没有开始。

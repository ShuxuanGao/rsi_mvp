# video 840：第一轮真实 QA 实验报告

**Run：** `outputs/mvp_r1_840_qa_r1/`（新 run_id，没有覆盖任何已有结果）

**时间：** 2026-11-16 22:21–22:23

**事件解析：** 复用 `mvp_r1_20261116_191050` 的缓存。本次缓存命中 1 次，Event Parser 调用 0 次。只读复制了缓存文件，两份 md5 一致（`c3577b7a…`），原 run 目录没有改动。

**调用流程：** Feasibility（目标能力为 event_sequence 和 object_state_tracking）→ QA Generator → Independent Verifier → Data Filter。所有调用都是 gemini-3.8-flash，经 tokenkey 代理，视频以 inline mp4 方式传入。

**说明：** 本轮没有再调用 API。"你要求运行的 QA 生成"就是上面这次 run，执行于上一轮。为避免重复花费，本轮没有重跑。下面的人工核验是在本轮完成的。

## 1. 结果概览

| 项目 | 值 |
|---|---|
| 判为 supported 的目标能力 | event_sequence、object_state_tracking（审查见 `video_840_feasibility_review.md`） |
| 生成题数 | **2** |
| 通过验证与过滤 | **1**（muma840_q1） |
| 被拒绝 | **1**（muma840_q2） |
| API 调用 | 10 次，失败 0 次，重试 0 次，总耗时 127 s |
| Token | 输入 20,912，输出 2,974，思考 18,445 |
| 估算费用 | 标价约 $0.12，按 25% 实际扣费约 $0.03。单价未经证实，见 `rsi_mvp_plan.md` 第 8 节 |

**分步用量：**

| 步骤 | 调用次数 | 输入 | 输出 | 思考 | 耗时 |
|---|---|---|---|---|---|
| feasibility | 1 | 2,955 | 867 | 4,427 | 22.7 s |
| qa_generator | 1 | 3,648 | 1,279 | 8,915 | 35.0 s |
| verify_blind | 2 | 5,433 | 249 | 770 | 18.2 s |
| verify_text | 4 | 2,558 | 204 | 2,205 | 22.4 s |
| verify_audit | 2 | 6,318 | 375 | 2,128 | 29.1 s |

**原始文件：**
- Gemini 原始输出：`cache/<task>/<key>.json` 的 `raw_text` 字段
- 逐次调用记录：`requests.jsonl`
- 题目与验证结果：`generated_candidates.jsonl`、`verification.jsonl`、`verified_qa.jsonl`、`rejected_qa.jsonl`
- 证据帧：`videos/840/evidence_frames/`

---

## 2. muma840_q1：通过

| 字段 | 内容 |
|---|---|
| 能力 | event_sequence |
| 难度（生成器自评） | hard |
| 证据事件 | E1, E3, E5 |
| 证据时间戳 | 6.0 s、10.0 s、19.0 s |
| 证据帧 | `videos/840/evidence_frames/muma840_q1/t006.00s.jpg`、`t010.00s.jpg`、`t019.00s.jpg`，分别对应帧号 120、200、380 |

**题目：** Which of the following lists the events in the kitchen in the correct chronological order from earliest to latest?

- **A) The man in the light blue button-down shirt walks toward the back counter, then the woman in the green sleeveless top enters the kitchen, then the woman opens the refrigerator door.** ✅
- B) The woman in the green sleeveless top enters the kitchen, then the man in the light blue button-down shirt walks toward the back counter, then the woman opens the refrigerator door.
- C) The woman in the green sleeveless top enters the kitchen, then the woman opens the refrigerator door, then the man in the light blue button-down shirt walks toward the back counter.

**CoT（原文）：**
1. At approximately 5.0–9.5 s, the man in the light blue button-down shirt walks across the kitchen toward the back kitchen counter. (E1; t=6.0)
2. At approximately 8.0–12.0 s, the woman in the green sleeveless top enters the kitchen through the doorway. (E3; t=10.0)
3. Later, at approximately 17.0–19.5 s, the woman in the green sleeveless top opens the refrigerator door. (E5; t=19.0)
4. Comparing their onset times, the man walking toward the back counter occurs first (5.0 s), followed by the woman entering the kitchen (8.0 s), and finally the woman opening the refrigerator door (17.0 s), which matches option A. (E1, E3, E5)

**独立验证：**

| 检查 | 结果 |
|---|---|
| C1 盲答（看视频，不给答案和事件表） | A，置信度 high；依据时间 5.0、9.0、19.0 s；没有其他可辩护选项；判定可由视频回答 |
| C2 纯文本（不给视频，选项随机打乱，共 2 次） | 两次都是 cannot_determine，没有语言捷径 |
| C3 逐条审计 | S1–S4 全部 supported；身份一致、时间顺序正确、答案唯一、不需要看不见的信息，四项都是 yes/no 的合格值 |
| D 过滤 | 无拒绝原因 |

**人工核验（本轮完成，[可见] = 直接从帧图中看到）：**

| CoT 中的说法 | 人工核验 |
|---|---|
| 男性 5.0 s 开始走 | [可见] 5.0 s 出现在前景，6.0 s 走在餐桌之间，9.0 s 已到后方操作台 |
| 女性约 8–12 s 进入厨房 | [可见] 9.0 s 出现在左门口，10.0 s 全身进入厨房 |
| 约 17–19.5 s 打开冰箱 | [可见] 原分辨率裁剪：18.0 s 门还关着，18.5 s 已打开，冰箱内亮起 |

- 顺序"男性走动 → 女性进门 → 打开冰箱"成立。三者按开始时间相隔 4 s 和 9 s，A 唯一正确。
- **小问题一：** 第 4 步写女性"8.0 s 进门"，这是事件区间的起点，实际她 9.0 s 才出现在画面里。这不影响顺序，但时间写得不精确。
- **小问题二：** 男性走到操作台（约 9.0 s）和女性出现（9.0 s）几乎同时。如果把"男性走动"理解成以走到为准，A 和 B 会有一点模糊。不过男性比她早约 4 s 开始走，按"谁先开始"判断，B 很难成立。
- **人物描述：** 题目用衬衫颜色指代男性，避开了解析中错误的发型描述。

**结论：** 证据充分，答案可验证，独立验证和人工核验都通过。**这是本轮唯一合格的样本。**

---

## 3. muma840_q2：被拒绝

| 字段 | 内容 |
|---|---|
| 能力 | object_state_tracking |
| 难度（生成器自评） | medium |
| 证据事件 | E5, E7 |
| 证据时间戳 | 19.0 s、23.5 s |
| 证据帧 | `videos/840/evidence_frames/muma840_q2/t019.00s.jpg`、`t023.50s.jpg` |

**题目：** How does the state of the refrigerator door change during the woman in the green sleeveless top's interaction with it?

- A) It transitions from closed to open and remains open through the end of the video.
- **B) It transitions from closed to open and then returns to closed before the video ends.** ✅（生成器给的答案）
- C) It transitions from open to closed and remains closed through the end of the video.

**CoT（原文）：**
1. Between 17.0 s and 19.5 s, the woman in the green sleeveless top pulls open the refrigerator door, changing its state from closed to open. (E5; t=19.0)
2. Between 21.5 s and 24.5 s, the woman pushes the refrigerator door shut, changing its state from open to closed. (E7; t=23.5)
3. Thus, the refrigerator door changes from closed to open and then back to closed before the video ends, corresponding to option B. (E5, E7)

**独立验证：**

| 检查 | 结果 |
|---|---|
| C1 盲答 | B，置信度 high；依据时间 18、19、24、25 s。说明里写的是"at 00:25 … swings completely shut"，即 25 s 才完全关上，和 CoT 第 2 步的时间不一致 |
| C2 纯文本 | **两次都是 B**：一次选项未变，一次选项打乱后映射回来仍是 B。也就是说，不看视频也能猜对 |
| C3 逐条审计 | S1 supported；**S2 contradicted**，审计说明为 "The refrigerator door remains open at this time"（23.5 s 时门还开着）；S3 supported |
| D 过滤 | 拒绝原因：`text_only_shortcut:2/2`、`claims_not_supported:S2` |

**人工核验：**
- [可见] 测量冰箱区域每 0.1 s 的亮像素占比：18.5–25.5 s 一直在 3.63–3.66%，即门开着；25.6 s 降到 2.76%，即门关上。所以**门在 25.5–25.6 s 之间关上**，离视频结束只有约 0.3 s。
- 这说明审计判 S2 为 contradicted 是对的：23.5 s 时门确实还开着。
- 答案 B 本身是对的，门在视频结束前确实关上了。但支撑它的 CoT 第 2 步时间错了，这个错误来自 Parser 的 E7。

**被拒原因分析：**
1. **证据时间错误。** 时间错误来自 Parser。如果放行这道题，训练数据里会教模型"23.5 s 时门已关"，而这是错的。过滤器拦下它是正确的。
2. **语言捷径。** 这道题本来就有问题：家里的门"打开后又关上"是常识中最可能的情况，选项 B 可以凭先验猜中，不需要看视频。即使时间改对了，这道题也不合格。

---

## 4. 回答六个问题

1. **实际生成了几道题？** 2 道。
2. **每道题考查什么能力？** Q1 考 Event Sequence（跨两个人物的事件顺序）；Q2 考 Object State Tracking（冰箱门的开关状态）。
3. **视频证据是否充分？** Q1 充分，三个时间点都经人工核验确认。Q2 不充分：关门的证据时间错了约 2 s。
4. **独立验证是否通过？** Q1 全部通过；Q2 有一条 claim 被判为 contradicted，且存在纯文本捷径，未通过。
5. **哪些题被拒绝，为什么？** Q2 被拒，原因有二：一是证据时间错误，源头是 Parser E7；二是答案可以凭常识猜中。
6. **是否有真正的 ToM 训练价值？** **目前没有。**
   - Q1 考的是事件感知和排序，属于 ToM 的前置能力（知道谁在什么时候做了什么），但它不涉及任何人的信念、知识或目标。
   - Q2 即使改对，考的也只是物体状态，同样不涉及心理状态。
   - 两道题都只能当作感知和时序方面的辅助训练数据，**不能当作 ToM 训练数据**。
   - 840 这段视频里，两人一直在同一个开放厨房里，没有"某人不在场时发生变化"的结构，因此也无法从这段视频出信念类的题。

## 5. 这次实验证明了什么、没证明什么

**已证明（本次 1 条视频）：**
- 整条流程端到端能跑通。
- 每道题都能追溯到视频时间戳、证据帧和原始 Gemini 输出。
- 独立验证器抓住了 Parser 的真实时间错误（E7），而且结论和人工测量一致。
- 纯文本探针抓住了一道可凭常识猜中的题。
- 过滤器没有为了凑题数而放行有问题的题。

**未证明：**
- 1 条视频、2 道题，样本太小，算不出可靠的通过率或错误率。
- 验证器只抓住了 E7，Parser 的另外两处高估（E2、E6 的 `source=both`）验证器没有暴露出来，因为这两道题都没有用到它们。所以不能因此断定验证器能拦住所有照 annotation 补出的事件。
- 生成器和验证器用的是同一个模型，两者可能有相同的盲点。

## 6. 下一步建议

推荐的顺序是：**① → ③ → 再考虑 ②。**

### ① 先修 Parser 和 prompt（需要你批准改动，不需要调 API）

改动内容见 `video_840_parser_review.md` 第 6 节：
- 状态变化必须给出"变化前最后一帧"和"变化后第一帧"；
- 拿取、放入小物体这类看不清的动作，不能标为 `both`；
- 可用事件规则中排除 `object_source=annotation_only` 的拿取和放入事件；
- 修正 Information Visibility 判断的 prompt 和规则闸门。

### ② 改 QA 生成 prompt

- Object State Tracking 的题，必须让答案不能凭常识猜中。例如问"冰箱门打开时，绿衣女性站在哪里"，或者设置"门被打开 N 次"这类反常识选项，而不是问"开了又关"。
- 每道题生成后先跑一次纯文本探针，提前淘汰常识题。目前探针只在验证阶段运行。

### ③ 下一条视频：先找真正有信息不对称的视频，而不是继续在 840 这类视频上扩展

- 本次 840、上一轮审计的 140 和 2312，都没有"一个人离开、其间物体被移动"的结构。继续用这类视频出题，只会得到更多感知类题，得不到 ToM 题。
- **建议的做法：** 不调用 API，先用本地脚本扫描 973 条 annotation，按结构筛候选。例如，同一个物体在序列里先被放进容器、后又出现被拿取，或者同一个容器被开了两次（可能对应两个人的操作）。然后用帧图人工确认画面里是否有两个人、是否有一人离场。
- 选出 2–3 条后，再按本轮的流程各跑一次。

### 下一轮预计 API 用量（每条新视频）

| 项目 | 值 |
|---|---|
| 调用次数 | 最少 3 次（解析、可行性、生成，输出 0 道题时）；最多 11 次（2 道题，每道 4 次验证） |
| Token | 按本轮实测：解析约 9.7k，可行性约 8.2k，生成约 13.8k，每道题的验证约 10k（含思考 token）。一条视频最多约 52k token |
| 估算费用 | 标价约 $0.15，按 25% 实际扣费约 $0.04（单价未经证实） |
| 3 条视频合计 | 最多约 33 次调用、约 16 万 token，标价约 $0.45 |
| 可选的分辨率测试 | 再多 1–2 次解析调用（见 parser review 第 7 节） |

## 7. 明确结论

**当前 Pipeline 还不具备扩大 QA 生成规模的条件，原因如下。**

- **能做到的：** 能产出可追溯的题目，独立验证能拦住错误样本。
- **问题一：** Parser 有 3/7 的事件存在问题（一处时间错误、两处照 annotation 补全），而这三处都通过了"可用事件"规则。验证器只能拦住被题目用到的错误事件，这样会浪费调用，也有漏网的风险。
- **问题二：** 本轮唯一合格的题是感知、时序类题，不是 ToM 题。当前选用的视频缺少信息不对称的结构。

**可以进入的阶段是：** 先修改 Parser 的 prompt 和规则（①），找到有信息不对称结构的视频（③），然后对 2–3 条视频做小规模生成。

在此之前，**muma840_q1 只能作为一条合格的感知、时序样本保留，不能作为 ToM 训练数据。**

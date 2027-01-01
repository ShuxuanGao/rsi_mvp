# RSI V1 第一批实验设计（MuMA-ToM，Intention + Belief）

日期：2026-11-19。状态：**设计待确认，未调用任何生成 API。**
范围：只用 MuMA-ToM training_set 的 973 个视频，只做 Intention / Hidden Intent 和 Belief / Knowledge 两类能力。
目标：验证缺陷驱动的数据合成机制是否有效。本批不设数量目标。

---

## 0. 配置核验结果

### 0.1 Qwen3-Omni-30B-A3B-Instruct processor（从 HF 官方仓库下载，未下载权重）
文件位置：`outputs/_qwen3_omni_processor/`

| 项 | 值 | 来源 |
|---|---|---|
| processor_class | Qwen3OmniMoeProcessor | preprocessor_config.json |
| patch_size / merge_size / temporal_patch_size | 16 / 2 / 2，每个视觉 token 覆盖 32×32 像素 × 2 帧 | preprocessor_config.json、config.json |
| image min/max_pixels | 3136 / 12845056（图像默认值，不是视频值） | preprocessor_config.json |
| 视频默认 fps / VIDEO_MIN_PIXELS / VIDEO_MAX_PIXELS / FPS_MAX_FRAMES | 2.0 / 100352 / 602112 / 768 | `qwen_omni_utils` 0.0.8 源码常量（verl-omni 通过 `process_mm_info` 调用） |
| 文本 max_position_embeddings | 65536 | config.json |
| 音频 | 16 kHz Whisper 特征，`position_id_per_seconds=13` | config.json |

**Qwen2.5-Omni 和 Qwen3-Omni 的差异：** 两者的 patch 不同（14 和 16），image_mean/std 也不同，所以 token 计数不能互相替代。之前下载的 `outputs/_qwen_processor/`（2.5 版）本次不用。

### 0.2 实际训练配置：本机没有找到
- `D:\rsi_reuse\verl-omni` 只有官方 example 脚本。其中 `run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh` 设置为 `max_prompt_length=4096`、`max_response_length=12288`、`filter_overlong_prompts=true`，没有设置视频的 fps 和像素参数（即使用默认值）。
- **按这份 example，MuMA 视频样本会全部被过滤**（见 0.3）。所以 example 不能当作实际训练配置。
- 本机 transformers 4.53.1 不含 `qwen3_omni_moe`，无法直接调用真实 processor。0.3 的数字是按 `smart_resize` 和 `smart_nframes` 逻辑复现的估算，不是 processor 实测值。

**需要你们组提供：** 实际训练脚本中的 fps（或 nframes）、video_min/max_pixels、max_frames、max_prompt_length + max_response_length（或总窗口），以及 `use_audio_in_video` 的取值。MuMA 视频没有音轨，要确认数据加载器能否处理无声视频。

### 0.3 MuMA 视频 token 估算（973 个视频，全部为 1280×720、20 fps）
时长：P50 35.0 s，P90 53.1 s，最长 127.7 s。

| fps | video_max_pixels | 视觉 token P50 | P90 | 最大 | 超过 28K 的视频数 |
|---|---|---:|---:|---:|---:|
| 2 | 602112（默认） | 19,584 | 30,528 | 73,152 | 140 |
| 1 | 602112 | 9,792 | 14,976 | 36,288 | 2 |
| 2 | 301056 | 8,976 | 13,992 | 33,528 | 2 |
| 1 | 301056 | 4,488 | 6,864 | 16,632 | 0 |

音频 token 为 0（无音轨）。文本部分（system、问题、选项）约 300–600 token，目标输出（CoT + 答案）上限为 1,500 token。

**建议：** 确认训练配置之前，生成阶段先不依赖具体参数，正常执行；每条样本记录原始时长和关键证据区间。配置确认后，在独立 venv 中安装 transformers ≥ 4.57，用真实 processor 实测每条样本，结果写入 `token_budget` 字段。不能纳入当前窗口的样本先尝试裁剪到证据区间，同时保留必要的前序事件；仍然放不下的单独隔离。

### 0.4 隔离检查（已完成）
| 检查 | 结果 |
|---|---|
| MuMA train 与 MuMA benchmark（225 个视频）的 SHA-256 交集 | 0 |
| MuMA train 与 IntentBench（633 个视频）的 SHA-256 交集 | 0 |
| MuMA train 与 benchmark 的**视频 ID 交集** | **22 个**（144, 152, 153, 154, 161, 193, 223, 225, 389, 397, 404, 848, 857, 865, 871, 895, 910, 913, 1818, 1819, 2053, 2070） |
| 这 22 对的时长和帧指纹 | 多数时长不同、内容不同。848 的时长 25.6 s 对 24.8 s，三帧哈希距离都 ≤ 11，**疑似同一 episode**。389、865、871 各有一帧几乎相同 |
| 处理 | 22 个全部排除。另外，MuMA 场景共用同几套公寓，随机配对也会出现很低的帧距离（基线 5、16），所以帧哈希不足以证明不同。正式跑之前补两项检查：一是 766 × 225 的逐秒感知哈希序列比对，二是训练集 annotation 动作脚本与 benchmark texts.json 的文本比对 |

清单：`outputs/rsi_v1_design/{muma_train,muma_bench,intentbench}_sha256.txt`。

---

## 1. 上一轮失败的根因（synth_targeted_v1：16 个视频，8 道 QA，通过 3 道）

| 现象 | 数据 | 根因 | 本轮对策 |
|---|---|---|---|
| 视频解析失败 | 4/16，**全部是 event_parser 输出 MAX_TOKENS 截断**，每个重试 3 次 | 输出预算问题，不是视频本身的问题。thinking 和长 JSON 共用 16K 输出上限 | 解析拆成两步：先输出粗粒度事件表，再只对候选证据区间做细粒度描述。输出上限提高，thinking 预算单独设置。截断时自动降级，不再原样重试 |
| 能力集中在行为意图 | 8/8 都是 action_purpose，knowledge_access 为 0 | knowledge_access 要求"另一个人能否看到"有充分证据，9 个视频中 0 个成立。MuMA annotation 只记录一个人，单机位，看不出旁观者的视线 | Belief 改为以**行动者自身的信念**为主（见 3.2 的 B1/B3），这类信念能从行为直接观察。依赖旁观者视线的 B2 只在镜头明确切换房间时出题 |
| 语言捷径 | 3/8 | 题目都是"Why did X walk to the fridge"，靠常识（冰箱→食物）就能答 | 生成前先确定文本先验会选哪个答案，要求正确答案**不是**文本先验的首选，或者干扰项与正确答案的先验相当。生成后用 Text-only 探针跑 2 次，任意一次答对即拒绝 |
| 证据不足 / 答案不唯一 | 2 / 2 | 只看单个动作片段就推断目的，没有用后续结果来验证 | 每道题的正确答案必须由**时间上分开的至少 2 个事件**共同确定，其中一个是揭示结果的后续事件。CoT 必须引用这两个时间戳 |
| 把行为识别包装成 ToM | 8 道题全是"走向某处的原因" | 生成器没有区分"他在做什么"和"他为什么做、他以为什么" | 加入"降级测试"：把问题改写成纯行为识别题（"他做了什么"），如果改写后答案不变，或只看动作发生的那一段就能答，判定为 not_tom 并拒绝。由独立验证请求判定 |

---

## 2. 七个环节的输入输出

| # | 环节 | 输入 | 输出 | 是否调用 API |
|---|---|---|---|---|
| 1 | Bad Case 分析 | 790 条 Bad Case 和已有的 Teacher blind/text-only/attribution 结果（不重跑） | `defect_hypotheses.json`：两类能力各自对应的错误模式、原题示例 ID、样本数，统一标为 `teacher_hypothesis, confirmed=false` | 否 |
| 2 | 生成任务规划 | defect_hypotheses + MuMA 的可观察性约束 | `generation_plan.json`：每个子类型（I1–I3、B1–B3）的问题模板、必须满足的证据条件、干扰项构造规则、禁用模式 | 否 |
| 3 | 视频筛选 | annotation 动作脚本 + 时长 + 隔离结果 | `batch1_videos.json`：30 个视频、对应的预期子类型、筛选依据 | 否 |
| 4 | 视频理解与证据抽取 | 视频（Gemini 直接看视频），annotation 只作对照 | `events.json`：人物、房间、带时间戳的动作、物体状态变化、每人在场与离场时间，以及每条事件的 `observed/inferred/uncertain` 标记。再对照 annotation 计算一致率 | 是 |
| 4b | 可行性判断 | events + 子类型的证据条件 | `feasibility.json`：每个子类型是否满足证据条件（supported/uncertain/no），附理由。只有 supported 才进入生成 | 是 |
| 5 | QA 生成 | events + feasibility + 子类型策略 | 每个视频 0–4 道候选 QA。同一视频可以覆盖多个子类型 | 是 |
| 6 | 自动质量筛选 | 候选 QA + 视频 | 逐项检查结果（见第 5 节），以及 `accepted/rejected/needs_review` 分流 | 是（3 类独立请求） |
| 7 | 训练与反馈 | 人工复核后的数据 | 本批**不执行**。人工抽查确认之后，再设计 Student 对比实验（见 6.3） | — |

---

## 3. 两类能力的生成策略

### 3.0 来自诊断的假设依据（均为 Teacher 假设，未确认）
- 790 条 Bad Case 中，355 条被判为 student_error_candidate。它们的归因分布：social_reasoning 120、option_shortcut 110、audio_understanding 50、event_tracking 46、visual_perception 24、unknown 5。
- 已有的聚类结果：hidden_intent_goal（social_reasoning 36、option_shortcut 13），belief_knowledge（social_reasoning 23、option_shortcut 14），surface_keyword_match（option_shortcut 80）。
- MuMA 能覆盖的只有其中的 hidden_intent_goal、belief_knowledge、event_tracking，以及对抗 option_shortcut 的干扰项设计。audio_understanding 无法覆盖。

### 3.1 Intention / Hidden Intent
| 子类型 | 可观察条件（缺任一条则不出题） | 问题形式 | 难点 / 防捷径 |
|---|---|---|---|
| I1 远期目标 | 拿起物体 X → 跨房间移动 → 把 X 放进某个容器。三段都清晰可见 | "在 t1 拿起 X 时，她的最终目的是什么？" | 干扰项用同一视频中出现过的其他容器或房间，语法和长度一致。正确答案不能是常识首选，例如啤酒最终没有放进冰箱 |
| I2 搜寻目标 | 连续打开容器（不拿东西）→ 最终在别处拿起 Y | "她在 t1 到 t2 之间打开柜子是为了找什么？" | 答案由后续的拿取动作确定。干扰项为同场景中可见的其他物体 |
| I3 工具性动作与目的 | 中间步骤（开门、走向某处）服务于后续可见的目的 | "她在 t 打开 Z 的主要原因是什么？" | 必须用后续事件区分"放入"和"取出"。只看这一个片段就能答的题拒绝 |

### 3.2 Belief / Knowledge
| 子类型 | 可观察条件 | 问题形式 | 备注 |
|---|---|---|---|
| B1 错误位置信念（行动者自身） | 打开容器 A 但未取物就关上 → 之后在 B 拿到 Y | "她打开 A 时，她认为 Y 在哪里？" / "她在 A 有没有找到想要的东西？" | annotation 中有 219 个候选视频符合这一模式。重点是避免把"打开柜子"包装成信念题：必须先由后续行为确定被寻找的物体 |
| B2 信息获取（旁观者） | 两人在场。物体在人物 P 离开的那个房间里被移动，**且镜头能显示 P 当时在另一个房间** | "P 回来后会去哪里找 X？" | 上一轮 0/9 成立。本轮仍按最严格的标准执行，预计产量很低，宁可不出 |
| B3 知识更新 | 先看到某个状态，之后状态被改变，并且行动者看到了这次改变（或者没看到） | "在 t2 时，她知道 X 已经不在 A 里了吗？" | 只有画面能确认"看到"或"没看到"时才出题。只能确定其中一边的，标记为 uncertain |

### 3.3 跨类别的干扰项规则（针对 option_shortcut）
- 4 个选项。各选项长度相差不超过 1.4 倍，句法结构相同，词汇重合度不超过 0.9。
- 至少 1 个"真实但不是答案"的干扰项：视频里确实发生过，但不回答这个问题。
- 至少 1 个"文本先验诱饵"：只看题干和常识时最可能被选中的选项，但被视频证据否定。
- 正确答案的位置随机分布，并统计 A–D 的分布。

### 3.4 明确不出的题
- 没有台词或表情证据的情绪题、反讽题、冲突题。
- 依赖"他应该看到了"这类推测的旁观者信念题。
- 靠单个动作片段就能回答的"为什么走向某处"题。

---

## 4. 第一批视频选择（30 个）
候选池：在 973 个视频中排除 22 个 ID 重合视频、23 个以前用过的视频、8 个全 null 视频、49 个超过 60 s 的视频和 108 个有效动作少于 5 个的视频，剩下 766 个。分层抽样使用固定种子 20261119：

| 层 | 筛选条件（annotation） | 池中数量 | 抽取数 | 目的 |
|---|---|---:|---:|---|
| S1 搜寻 | 有"打开后未拿物即关闭"的模式 | 219 | 12 | B1、I2 |
| S2 携带 | 拿起 → 走进其他房间 → 放下同一物体 | 359 | 10 | I1、I3 |
| S3 多容器 | 打开 2 个及以上不同容器 | 162 | 4 | B3 |
| S4 对照 | 不满足以上任何条件的随机样本 | — | 4 | 检验 annotation 预筛是否真的有用 |

各层内部按时长分为三档（≤25 s、25–40 s、40–60 s），各档均匀抽取。annotation 只用于预筛和事后对照，**不作为答案来源**，因为它没有执行人和时间戳。画面中是否有两人，要等第 4 步解析之后才能判断；S1 到 S3 中的多人视频再尝试 B2。

---

## 5. 自动筛选标准（每项由独立请求或代码判定，不采用生成器的自评）

| 检查 | 方法 | 拒绝条件 |
|---|---|---|
| C1 可回答性和唯一性 | 独立 blind 验证：只给视频和问题、选项，不给答案 | 选择与标准答案不同；或者认为存在多个可辩护的选项 |
| C2 证据支持 | 独立 audit：给出答案、CoT 和证据时间戳，逐条判断 supported/unsupported | 有任何关键 claim 不被支持 |
| C3 时间戳一致 | 代码对照 events，并在证据时间点截帧，交给 audit 检查 | 偏差超过 1.0 s，或截帧中看不到对应内容 |
| C4 语言捷径 | Text-only 探针，跑 2 次，temperature 0.7 | 任意一次答对；同时统计长度偏差 |
| C5 CoT 可支持 | 包含在 C2 中，并要求每个推理步骤引用证据时间戳 | 推理步骤没有时间戳，或者引入视频之外的信息 |
| C6 ToM 能力匹配 | 独立请求做"降级测试"（见第 1 节），并检查至少 2 个分开的事件 | 判为 not_tom，或者只依赖单个事件 |
| C7 去重 | 题干嵌入相似度：与本批及历史 QA 比较，阈值 0.85；与 MuMA benchmark 和 IntentBench 题目比较，阈值 0.8 | 超过阈值 |
| C8 annotation 对照 | 代码检查：QA 依赖的动作序列与 annotation 是否矛盾 | 矛盾时转为 needs_review，不直接拒绝 |
| C9 token 预算 | 训练配置确认后，用真实 processor 实测 | 超出窗口且裁剪后仍放不下的，记为 incompatible 并隔离 |

分流规则：C1–C7 全部通过记为 `auto_accepted`；任意一项失败记为 `auto_rejected`，附全部失败原因；验证器之间意见冲突或 C8 矛盾记为 `needs_review`。三类样本**都标记** `human_review_status=pending`、`training_eligible=false`。

---

## 6. 实验记录与评估指标

### 6.1 记录（输出目录 `outputs/rsi_v1_batch1/`，不覆盖旧实验）
`requests.jsonl`、`raw_responses.jsonl`（原始响应）、`cache/<stage>/<hash>.json`（断点续跑用）、`errors.jsonl`、`usage_ledger.jsonl`（每次调用的 token 和估算费用）、`run_manifest.json`（prompt 版本哈希、模型、种子、命令）、`videos/<id>/{events,feasibility,qa_candidates}.json`、`qa_{accepted,rejected,needs_review}.jsonl`、`review.html`（人工抽查页面）。
不设费用硬上限，但账本累计到每 $10 时打印一次，便于和组里核对。按上一轮的实测用量估计，本批约 $5–10（单价未经核实）。

### 6.2 第一批要回答的问题（指标）
| 指标 | 用途 |
|---|---|
| 各环节漏斗：解析成功、可行、生成、各检查通过的视频数和 QA 数 | 定位瓶颈 |
| 按子类型（I1–I3、B1–B3）分别统计的产量和拒绝原因 | 判断 Belief 是否真正产出，而不是又集中在意图题 |
| 通过题的 Text-only 正确率（目标接近 25%） | 语言捷径是否得到控制 |
| events 与 annotation 的一致率 | 解析可靠性 |
| S1–S3 和 S4 的产量对比 | 检验预筛的价值 |
| **人工抽查**：所有通过题，加上每类拒绝原因各至少 3 道 | 计算自动通过的精确率、误拒率，以及"伪 ToM"比例（人工判为纯行为识别的比例） |
| 文本先验诱饵被 blind 验证器选中的比例 | 干扰项是否真的有迷惑性 |

**扩大到下一批的门槛**（人工抽查之后判断）：自动通过题的人工精确率 ≥ 80%，伪 ToM 比例 ≤ 10%，Belief 类通过题至少 5 道。不满足时先调整 prompt 和策略，不扩大规模。

### 6.3 环节 7：训练与反馈（本批不执行，只预先定义）
在人工复核通过的数据上，对比 Student 训练前后在 IntentBench 对应子集上的表现。对应子集指被 Teacher 归因到 hidden_intent_goal 和 belief_knowledge 的 Bad Case 原题。同时设一个不相关能力的子集作为对照，检查是否只是整体波动。按题目 ID 做配对检验。MuMA 是无声的模拟场景，IntentBench 是真人有声视频，两者存在领域差异，所以可能出现无效或负迁移，这也是本实验需要回答的问题之一。

---

## 7. QA 数据结构（兼容 SFT 和 GRPO 转换）
```json
{
  "qa_id": "rsiv1_muma1234_B1_01",
  "dataset_version": "rsi_v1_batch1",
  "video": {"source": "MuMA-ToM/training_set", "video_id": "1234", "path": "D:/dataset/MuMA-ToM/training_set/video_1234.mp4",
            "sha256": "...", "duration_s": 34.9, "has_audio": false, "clip": null},
  "target_capability": "belief_knowledge",
  "subtype": "B1_false_location_belief",
  "defect_basis": {"hypothesis_cluster": "belief_knowledge", "example_badcase_ids": ["..."],
                   "status": "teacher_hypothesis", "confirmed": false},
  "question": "...",
  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
  "answer": "B",
  "distractor_roles": {"A": "true_but_irrelevant", "C": "text_prior_lure", "D": "scene_plausible"},
  "cot": [{"step": "...", "evidence_ts": [12.0, 14.5]}],
  "evidence": [{"t_start": 12.0, "t_end": 14.5, "modality": "visual", "description": "...", "frame": "evidence_frames/t012.00s.jpg"}],
  "required_event_count": 2,
  "generator": {"model": "gemini-3.8-flash", "prompt_version": "<sha>", "raw_response_ref": "cache/qa_generator/<hash>.json"},
  "quality_checks": {"C1_blind": {...}, "C2_audit": {...}, "C3_timestamp": {...}, "C4_text_only": {...},
                     "C6_tom": {...}, "C7_dedup": {...}, "C8_annotation": {...}},
  "auto_verdict": "auto_accepted | auto_rejected | needs_review",
  "reject_reasons": [],
  "token_budget": {"processor": "Qwen3OmniMoeProcessor", "fps": null, "video_max_pixels": null,
                   "video_tokens": null, "audio_tokens": 0, "prompt_text_tokens": null,
                   "target_tokens": null, "total": null, "window": null, "status": "pending_config"},
  "human_review_status": "pending",
  "training_eligible": false
}
```

---

## 8. Cost Tracking 模块（2026-11-19 新增，已接入）

代码：`src/rsi_mvp/cost.py`，价格表：`configs/pricing_gemini.yaml`。`teacher.py` 中的 `Caller(ledger=...)` 会在**每次尝试**时写一行账本，包括成功、失败、重试和缓存命中。

| 记录项 | 来源 |
|---|---|
| 请求模型、返回的 modelVersion、responseId | 请求本身和 API 响应 |
| prompt、candidates、thoughts、cachedContent、toolUse 的 token 数，以及按模态拆分的明细（如果 API 返回） | `usageMetadata` 原文完整保存在 `usage_raw` |
| 重试序号、是否重试、失败类型、HTTP 状态码、耗时 | Caller |
| 视频时长、分辨率、源帧率、文件大小，请求的 fps、media_resolution、thinking_budget | Media.describe() 和 Request |
| video_id、qa_id、能力类别、阶段 | Request |

阶段分为 video_parse、evidence_extraction、feasibility、qa_generation、qa_verification、calibration。

**费用分为三种口径，不混用：**
1. `list_estimate`：usageMetadata 中的 token 数乘以 Google 官方标价。这是估算，不是账单。
2. `gateway_billed`：运行前后各取一次 tokenkey `/v1/usage` 快照，用 `actual_cost` 的差值作为网关实际扣费。这个数是按整个 key 统计的；如果期间同一个 key 有其他使用，报告会对比请求数并标出 `contamination_suspected`。
3. `unknown`：没有返回 usageMetadata 的尝试（超时、连接失败）。只计次数和 token 上界估算，不计入费用。

输出文件：
- `cost/calls.jsonl`：逐次调用
- `cost/videos/<id>.json`：每个视频一份账本
- `cost/gateway_snapshots.jsonl`：网关快照
- `cost/cost_report.json`：汇总，包括总量、各阶段、单视频、单候选 QA、单道自动通过 QA、单道人工确认 QA 的成本，各能力的分摊成本和通过率，时长与 token 的回归关系，以及 bootstrap 规模预测

### 8.1 校准实测（gemini-3.8-flash，MuMA 1280×720 无声视频，thinking_budget=0）
| 设置 | 视频 token/秒（10.4 s 视频 / 55.3 s 视频） |
|---|---|
| 默认（等同 fps=1 + 低分辨率） | 63 / 66 |
| fps=2 | 133 / 133 |
| fps=0.5 | 32 / 33 |
| media_resolution=HIGH | 254 / 263 |

结论：
- token 数与时长线性相关，与 fps 成正比，高分辨率约为默认的 4 倍。
- 之前预算里假设的 300 token/秒高估了约 4.5 倍。
- 网关的 list cost 与本地估算完全一致：14 次调用都是 $0.041485。
- 网关的 actual_cost 正好是 list 价的 0.25 倍。

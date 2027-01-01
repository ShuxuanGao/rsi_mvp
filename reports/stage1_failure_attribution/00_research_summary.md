# Stage 1：多模态 RSI 错误归因专项调研总结（2026-11-27）

专项报告：
- `01_text_llm_attribution.md`（Task A）
- `02_multimodal_llm_attribution.md`（Task B）
- `03_social_mind_attribution.md`（Task C）
- `04_data_construction_oriented_attribution.md`（Task D）
- `05_method_comparison_and_recommendation.md`（方案比较与实验建议）
- `literature_index.md`

本轮新核验 43 篇，其中 19 篇为核心论文，精读了 Method/Experiments 相关部分；另有 8 篇沿用 2026-11-24 的调研。没有调用付费 API，没有修改 Pipeline，没有启动训练或 Student 推理。

## 1. 主要结论

1. **Teacher 解释只是假设。** 文本领域的忠实度研究（Turpin 2023；Walk the Talk，ICLR 2025）表明，模型给出的理由可以和真正起作用的因素不一致【已有实验支持】。neon 的 318 条归因因此只能当作待检验的声明，不能直接用来定义训练目标。
2. **只输出选项字母、但开放权重的 Student，最可信的归因方式是对 Student 本身做输入干预，并读取选项 logit。** 可以直接照搬的协议有：
   - 选项排列（PriDe，ICLR 2024）
   - 只给选项（Balepur，ACL 2024；DeSIQ，EMNLP 2023）
   - 模态消融与结构破坏（SCEval，Findings EMNLP 2026；AVHBench，ICLR 2025；TVBench）
   - 用 caption 或转写替换原始输入（AVHBench、Prism）

   CoT 步骤定位类方法（ProcessBench、PRM、Tyen）不适用。
3. **有两条与本项目直接相关的先例。**
   - SCEval 在包含 100 条 Social-IQ 的样本上评测了 Qwen3-Omni-30B：clean 71.20；去文本、去视觉、去音频分别为 56.85、57.96、67.25【已有实验支持，数据集级，列名对应需对照 PDF 复核】。按这组数字，去音频造成的下降最小。
   - DeSIQ 显示，在 Social-IQ 2.0 上，只看选项的 T5-small 能达到 63.35%（四选一）【已有实验支持】。IntentBench 改过选项，残余偏差有多大还不知道。
4. **"视觉压制音频"有机制证据，但还不是在我们的设定下。** AVLLM See and Hear（CVPR Findings 2026）在 Qwen2.5-Omni 3B 上发现：
   - 音频信息在中间层存在，生成时被视觉压制；
   - 在深层阻断视频后，音频理解回升。

   这项研究用的是非语音声音事件和描述任务，没有用社交语音，也没有用多选题。它是否适用于 Teacher 标的 audio 类，需要做 Student 实验检验【尚未验证的研究假设】。
5. **在真实视频上，心智维度的归因只能部分核实。** FANToM、EgoToM、MuMA-ToM 的信念和信息可达性分类，都依赖剧本或生成器提供的真值；真实 SocialIQ 视频没有这层真值。情绪、语用、意图有可观察的线索，可以用模态干预间接检验。信念和知识只能核实话语中明说的部分【根据论文推断】。
6. **面向数据构造的工作，没有一篇证明过诊断本身是对的。** CDS、DataEnvGym、SEI、LLMs-as-Instructors、AutoDetect 都只说明"看过错误再造数据"比"不看错误"好。最接近的证据是 DataEnvGym：在 GQA 上，人工技能划分得 53.02，自动推断得 48.18。四个方向都没有找到"同量随机弱点"对照【根据论文推断】。
7. **CDS 标题问题已解决。** PDF 首页标题与用户引用的一致，Anthology 页面上的是简写。FLARE 仍未找到，不引用。

## 2. 对五个问题的简答（详见 05）

| 问题 | 简答 |
|---|---|
| Q1 可采用哪些方法 | 按优先级：选项排列 + 只给选项；模态消融；oracle 转写注入；全程读选项 logit；把 Teacher 标签当作声明，与 Student 干预结果做一致率检验；最后才做 attention knockout 等内部分析 |
| Q2 输入、资源、权限 | 除 Teacher 一致率统计外，都需要 GPU 重跑 Student，以及选项 logit（开放权重）。内部分析需要白盒 hook。本机没有 NVIDIA GPU，仓库里也没有 Student 推理代码。现有数据只有 790 条错题，没有答对的对照题 |
| Q3 如何验证可信度 | 分级记录：T0 单 Teacher → T1 多次一致 → I1 Student 干预下翻转 → I2 且答对题上无同样效应 → P 能预测未参与归纳的新题失败 → V 同量对照训练增益 |
| Q4 粒度要求 | 单题层：排除标记 + 干预向量 + 证据等级 + 原文保留的 Teacher 假设。机制层：可迁移描述、纳入/排除标准、证据题号、可证伪预测、预先指定的留出集和对照集。能写出纳入标准并据此预测新失败，是最低要求 |
| Q5 优先实验 | X0 选项文风离线检查（零成本，本机可做）→ X1 选项排列 / 只给选项 → X2 模态消融 → X3 转写注入 → X4 Teacher 标签一致率 → X5 机制预测效度 |

## 3. 候选方案（详见 05 第 3 节）

| 方案 | 内容 | 最高可信度 | 成本 | 对定向数据构造的支持 |
|---|---|---|---|---|
| A 行为干预优先 | Student 侧选项排列、模态消融、转写注入，并记录 logit | I2 | GPU 时间，无 API | 间接：筛出哪些错题值得建机制 |
| B A + 假设检验 + 预测效度 | 检验 Teacher 类别；对筛剩的错题归纳机制卡片；在留出题上检验预测力 | P | A + 少量 API | 直接：给出经过检验的机制卡片 |
| C B + 内部分析 + 训练验证 | 在 audio 子集上做 attention knockout；做四组同量训练对照 | V | 最高，依赖下一阶段的数据 | 最直接，但可能卡在视频池上 |

三个方案是递进关系。A 是共同前提，是否继续到 B、C，可以看 A 的结果再定。路线由人工审阅后决定。

## 4. 需要人工决定或补充的事项

- **Student 推理环境**：用哪台 GPU 机器？推理脚本在哪里？现有预测来自 `C:\Users\86150\RSI-gemini\data\stage2_transfer`，其中只有 `bad_cases.jsonl`。
- **答对的对照题**：需要重跑 IntentBench 全量评测，才能得到答对的题。
- **语气描述用于 oracle 注入**：由人工标注，还是用 Teacher 生成？后者是付费 API，且本身是未验证的输入。
- **audio 方向与 phase-1 MuMA-only、无音频范围的冲突**：仍未解决，沿用 11-23 的结论。

## 5. 主要证据缺口

- 没有找到在真人社交视频上逐题做 Student 侧干预、并与人工判定的错因对照的工作。
- 没有 Qwen3-Omni 在语音语气上的模态压制数据。
- 没有"同量随机弱点"对照的训练实验。
- 没有视频或音视频模型的定向数据构造工作。
- 关系、非字面语用两个维度没有专门的诊断论文。
- 检索受限：arXiv API 和 Semantic Scholar 多次返回 429，OpenReview 返回 403，WebSearch 无结果。OpenToM、Hi-ToM、BDIQA 和 IntentBench 自带的错误分析未读。

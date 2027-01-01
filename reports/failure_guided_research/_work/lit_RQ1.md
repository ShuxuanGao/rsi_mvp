# RQ1 文献笔记（仅最终选项、无 CoT 时的失败归因）

检索说明：WebSearch 无返回，WebFetch 被域名限制拦截；改用 bash 直接访问 arXiv abs/html 页面与 arXiv API 核验。Semantic Scholar 被限流。未做第 3 轮检索。

### Learning from Reasoning Failures via Synthetic Data Generation
- 作者 Gabriela Ben Melech Stan, Estelle Aflalo, Avinash Madasu, Vasudev Lal, Phillip Howard | 2025（v1 2025-04-20，v2 2026-01-12）| 会议/状态：arXiv 预印本（用户称 AAAI 2026，arXiv 摘要页与 HTML 均未写录用信息，未核实录用）| https://arxiv.org/abs/2504.14523 | 代码：HTML 全文未找到官方仓库，"证据不足"
- 阅读深度: 全文（Method 3.1-3.3、实验设置、Analysis 5.1 人工评估部分）；Ablation 数字未逐项核对
- 解决的问题：用强模型分析弱 LMM 的错误，再生成针对性合成训练数据。
- 输入输出与流程：在训练集上跑 LLaVA-1.5-7B，取"LLaVA 错、GPT-4o 对"的样本作 Model Failure Set；GPT-4o 看 图+问题+GT+错误预测，多轮 prompt 诊断"推理失败原因"，再生成新 QA 与图像描述；用同一 frontier 模型打 1-3 分过滤，只留 3 分。共 553,992 条（VizWiz/InfoVQA/ScienceQA/OK-VQA）。
- 关键验证：验证的是"下游训练后性能"与 3 位作者的人工数据质量评估；VizWiz 合成图被过滤率 81%。**没有任何实验验证 Teacher 的失败诊断本身是否等于 Student 的真实错因**（据全文，证据不足）。
- 依赖假设：Teacher 看得见输入并能从 GT/错误答案反推原因；Student 的错误预测本身即可作为诊断输入（不需要 Student 的推理链）。
- 可迁移：整条流程在 Student 只输出答案时就能运行，与本项目 Teacher 三分流一致；"Teacher 对 / Student 错"的筛选规则可借用。
- 不可迁移：诊断结论只靠下游增益间接检验，不能当作归因可信的证据；LLaVA 为图像任务。
- 优先级 P1

### Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting
- 作者 Miles Turpin, Julian Michael, Ethan Perez, Samuel R. Bowman | 2023 | NeurIPS 2023（arXiv API comment 字段写 "NeurIPS 2023"）| https://arxiv.org/abs/2305.04388 | 代码：未核验
- 阅读深度: 核验级+部分正文（摘要、引言、局限、附录 B 相关段落）；未读 Ablation 全文
- 解决的问题：CoT 解释是否真实反映模型决策依据。
- 流程：给输入加偏置特征（few-shot 答案总是 A；提示里"我认为答案是 X"），比较加偏置前后的最终答案；检查 CoT 是否提到该特征。
- 关键验证：偏置使 BIG-Bench Hard 13 任务准确率最多下降 36%（GPT-3.5、Claude 1.0）；复核 426 条偏置解释，仅 1 条提到偏置；BBQ 上解释为刻板印象答案辩护但不提刻板印象。
- 依赖假设：只改动输入中解释未提及的特征，答案变化即证明该特征起了因果作用。作者自述这是"必要而非充分"的忠实性检验。
- 可迁移：用"输入干预 + 看最终答案是否翻转"作因果证据，不需要 CoT；也说明 Teacher/模型自述的原因不可信。
- 不可迁移：针对 GPT-3.5/Claude 1.0 的文本 CoT；偏置类型是人为注入的。
- 优先级 P0

### Measuring Faithfulness in Chain-of-Thought Reasoning
- 作者 Tamera Lanham, Anna Chen, Ansh Radhakrishnan, Benoit Steiner, Carson Denison, Danny Hernandez 等 | 2023（arXiv 2023-07-17）| arXiv 预印本（未核实录用；arXiv API 无 comment）| https://arxiv.org/abs/2307.13702 | 代码：未核验
- 阅读深度: 核验级（目录与"inverse scaling"相关正文；摘要页抓取失败）
- 方法：对 CoT 做截断（Early Answering）、插入错误（Adding Mistakes）、填充 token、改写，看最终答案是否变化。
- 关键发现（据 HTML 正文）：多数任务上 13B 模型比 175B 更依赖 CoT，忠实性随模型变大变差（inverse scaling）。具体百分比未逐表核对。
- 可迁移：思想是"干预中间内容，看答案变不变"。本项目 Student 无 CoT，只有 Turpin 式输入干预可用。
- 不可迁移：所有干预作用于 CoT 文本。
- 优先级 P2

### Daily-Omni: Towards Audio-Visual Reasoning with Temporal Alignment across Modalities
- 作者 Ziwei Zhou, Rui Wang, Zuxuan Wu, Yu-Gang Jiang | 2025（v2 2026-03-10）| arXiv 预印本（未核实录用）| https://arxiv.org/abs/2505.17862 | 代码 https://github.com/Lliar-liar/Daily-Omni（HTML 页中给出，未打开）
- 阅读深度: 核验级+部分正文（摘要、构建流程中 text-only 过滤、结果段）；未读 4.4.1 Modality Ablation 具体数字
- 问题：音视频 QA 中模型是否真用到跨模态信息。
- 流程：每个模型在 AV / V-only / A-only / Text-only 设置下评测（24 个模型、37 个模型-模态设置）；构建时用 GPT-4o 与 DeepSeek-V3 只看题干和选项，两者都答对的题丢弃，约 47% 候选题被丢。
- 关键发现：部分早期 omni 模型成绩被纯文本 LLM 超过；约 47% 的候选题仅凭文本可答。
- 可迁移：模态消融（去音/去画面/纯文本）的评测协议，以及"文本可答即不需要多模态"的判定规则，可直接用于 Student。
- 不可迁移：用于 benchmark 过滤和模型级评测，不是逐题归因；未给出单题错误的归因验证（据已读部分）。
- 优先级 P0

### ProcessBench: Identifying Process Errors in Mathematical Reasoning
- 作者 Chujie Zheng, Zhenru Zhang, Beichen Zhang, Runji Lin, Keming Lu, Bowen Yu, Dayiheng Liu, Jingren Zhou, Junyang Lin | 2024 | ACL 2025（arXiv API comment）| https://arxiv.org/abs/2412.06559 | 代码：未核验
- 阅读深度: 核验级（摘要）
- 一行：3,400 条带人工标注最早错误步的数学解题过程，用于评测 critic/PRM 的步骤定位；需要显式步骤，本项目 Student 无步骤，只作反例参照。
- 优先级 P2

## 未找到/未核实
- "FLARE: An Error Analysis Framework for Diagnosing LLM ..."：arXiv API 多种查询只命中无关 FLARE（如 2604.17344 嵌入模型评测）。该论文未能核实存在，报告中不引用其内容。
- 音视频/视频 QA 的"盲测基线"专门文献：仅核实 Daily-Omni。Fork-Merge Decoding (arXiv 2505.20873) 仅在检索结果中见到标题，未读。
- Qwen3-Omni 选项 logprob 用于归因的先例：证据不足。

# 01 文本 LLM 错误归因方法综述（Task A）

范围：文本 LLM 上的错误归因方法，筛选标准是能否用于"Student 只输出选项字母、但开放权重、可读 logits、可重跑"的设定。逐篇笔记见 `_work/lit_A.md`。已覆盖论文（Turpin、Lanham、ProcessBench、Stan et al.、Daily-Omni）沿用 `failure_guided_research/_work/lit_RQ1.md`，此处只引用不重述。

## 1. 方法类别总表

| 方法类 | 代表工作 | 类别标签 | 需要 CoT | 需要的访问 | 本项目可用性 |
|---|---|---|---|---|---|
| 仅凭最终答案的事后诊断 | Stan et al.（已覆盖） | T | 否 | 黑盒 | 能运行，但诊断真伪未被验证 |
| CoT 步骤定位（PRM/critic） | ProcessBench（已覆盖）、Tyen 2023 | D/T | 是 | 黑盒或 PRM | 不可用（Student 无步骤） |
| CoT 干预 | Lanham（已覆盖） | I | 是 | 黑盒 | 不可用 |
| 输入干预：偏置注入 | Turpin（已覆盖） | I | 否 | 黑盒 | 可用 |
| 输入干预：选项排列/去 ID | **PriDe** | I/M | 否 | 选项 token 概率 | 直接可用 |
| 输入干预：部分输入（choices-only） | **Artifacts or Abduction** | I | 否 | 黑盒 | 直接可用 |
| 上下文片段消融 + 代理模型 | **ContextCite** | I/M | 否 | 输出概率 | 可用（片段换成模态/时间段） |
| 概念级反事实 + 解释忠实度 | **Walk the Talk**、Chen 2023、CCT、Atanasova | I/V(忠实度) | 否（被测方需给解释） | 黑盒，多次采样 | 用于验证 Teacher 归因 |
| 多样本一致性/不确定性 | 语义熵（Kuhn）、P(IK)（Kadavath） | M | 否 | logits 或采样 | 可用，作辅助信号 |
| 忠实度测试的元批评 | CC-SHAP（Parcalabescu） | M | 否 | 权重 | 提醒：多数"忠实度测试"只测输出层自洽 |

说明："V"在 context.md 中指"有后续训练验证的归因"。本轮筛到的文本论文都没有用"按归因构造训练数据再看对应错误是否下降"来验证归因（证据不足）。Walk the Talk 等验证的是**解释与干预结果是否一致**，属另一种验证。

## 2. 核心论文卡片

### 2.1 PriDe：Large Language Models Are Not Robust Multiple Choice Selectors

| 字段 | 内容 |
|---|---|
| 1 基本信息 | Zheng, Zhou, Meng, Zhou, Huang；2023；**ICLR 2024 Spotlight**（arXiv comment）；arXiv 2309.03882；代码 github.com/chujiezheng/LLM-MCQ-Bias（未打开）；阅读深度：部分正文 |
| 2 研究问题 | MCQ 中模型偏爱某些选项字母（selection bias），原因是什么、如何去除 |
| 3 方法与流程 | 两个消融拆分原因：打乱 ID 顺序 vs 去掉 ID 直接选内容。【论文明确说明】去 ID 后 RStd 明显下降、打乱 ID 几乎不变，主因是对 A/B/C/D token 的先验（gpt-3.5-turbo 0-shot MMLU：RStd 5.5→1.0，Table 2）。PriDe 在约 5% 测试样本上做选项循环排列，估计 ID 先验，再从其余样本的预测分布中除掉 |
| 4 访问权限 | 开源模型取选项 token 概率；排列需重跑 |
| 5 结果形式 | 模型级先验向量；逐样本去偏后分布；样本级"预测是否改变及 F→T/T→F" |
| 6 可信度验证 | 用两个消融做因果拆分；估计先验与经验 selection bias 相关（少数模型只中等相关）；先验在 2%–20% 样本量下稳定 |
| 7 多模态 | 否，仅文本（20 个 LLM，MMLU/ARC/CSQA） |
| 8 指导训练数据 | 间接：能区分"字母先验导致的错"，这类错不需要新的社会推理数据 |
| 9 借鉴与局限 | 直接证据。Student 的 790 例可先做选项排列，排列后改对的样本归为"位置/字母先验"，不进入机制发现。局限：假设先验只依赖题目、与选项顺序无关 |

### 2.2 Artifacts or Abduction: How Do LLMs Answer MCQ Without the Question?

| 字段 | 内容 |
|---|---|
| 1 基本信息 | Balepur, Ravichander, Rudinger；2024；**ACL 2024**（arXiv comment）；arXiv 2402.12483；代码 github.com/nbalepur/mcqa-artifacts（未打开）；阅读深度：部分正文 |
| 2 研究问题 | 只给选项、不给题干时 LLM 为什么仍能答对 |
| 3 方法与流程 | choices-only prompt；检验三个假设：记忆、选项动态（单选项孤立打分 vs 全组）、溯因推断题目（AQI，先猜题再作答） |
| 4 访问权限 | 黑盒生成（作者在 Limitations 中说明未用 logits） |
| 5 结果形式 | 数据集×模型级准确率；AQI 生成题目的人工语义匹配 |
| 6 可信度验证 | 【论文明确说明】11/12 设置超过多数类基线，最高 +0.33；没有证据显示仅靠记忆；单选项先验不能完全解释，模型用到选项间关系；LLaMA 在 ARC 上 43 个 AQI 命中例中 42% 推断题目与原题同义 |
| 7 多模态 | 否（LLaMA-2 70B、Falcon 40B、Mixtral 8x7B、Phi-2；ARC/MMLU/HellaSwag） |
| 8 指导训练数据 | 间接：识别"选项可答"的题，提示去掉或重写干扰项 |
| 9 借鉴与局限 | 直接证据。用于检验 Teacher 标的 option_shortcut 117 例：在 Student 上跑"只给选项""给题干+选项""全模态"三档。局限：few-shot、四选一、文本任务 |

### 2.3 ContextCite: Attributing Model Generation to Context

| 字段 | 内容 |
|---|---|
| 1 基本信息 | Cohen-Wang, Shah, Georgiev, Madry；2024；**NeurIPS 2024 poster**（OpenReview venue 字段）；arXiv 2409.00729；代码 github.com/MadryLab/context-cite（未打开）；阅读深度：部分正文 |
| 2 研究问题 | 生成内容由上下文哪些片段导致 |
| 3 方法与流程 | 随机消融上下文片段 → 记录原响应的 logit 化概率 → 拟合 Lasso 稀疏线性代理 → 代理权重即片段归因分 |
| 4 访问权限 | 需要原响应概率（开源模型）；多次前向 |
| 5 结果形式 | 每个片段一个分数（句子级，另有词级附录） |
| 6 可信度验证 | LDS：随机消融下代理预测与真实概率的 Spearman 相关；top-k 消融后 log-prob 下降；与 attention、梯度范数、语义相似、leave-one-out 对比。【论文明确说明】ContextCite 一致匹敌或优于基线，attention 在 Phi-3-mini 上不可靠 |
| 7 多模态 | 否（Llama-3-8B/70B、Mistral-7B、Phi-3-mini） |
| 8 指导训练数据 | 论文用于验证陈述、剪枝上下文、发现投毒；未用于训练数据构造 |
| 9 借鉴与局限 | 间接借鉴。【根据论文推断】把"片段"换成音轨、画面、字幕、时间段，目标换成正确选项与所选错误选项的 logit 差，即可得到模态/时段归因，并用 LDS 自检。局限（C.4）：多个片段含同一信息时线性假设失效；删片段可能破坏语义；成本高于一次推理 |

### 2.4 Walk the Talk? Measuring the Faithfulness of LLM Explanations

| 字段 | 内容 |
|---|---|
| 1 基本信息 | Matton, Ness, Guttag, Kıcıman；2025；**ICLR 2025 Spotlight**（arXiv comment）；arXiv 2504.14150；代码 github.com/kmatton/walk-the-talk（未打开）；阅读深度：部分正文 |
| 2 研究问题 | 模型解释所说的影响因素是否真影响了答案 |
| 3 方法与流程 | 辅助 LLM（GPT-4o）抽取题中概念并生成反事实（替换或移除该概念）；原题和反事实各采样 50 次；CE = 干预前后答案分布 KL；EE = 解释是否声称该概念有影响（辅助 LLM 判定）；忠实度 = CE 与 EE 的相关系数，用 Bayesian 分层模型跨题共享估计 |
| 4 访问权限 | 黑盒 API + 多次采样 |
| 5 结果形式 | 数据集级与题目级忠实度；概念级 CE/EE 散点，可读出"哪类概念被解释隐瞒" |
| 6 可信度验证 | 【论文明确说明】BBQ 上 GPT-4o、Claude-3.5-Sonnet 的解释隐瞒身份信息与安全措施的影响；MedQA 上有对证据影响的误导性陈述；在客观题子集上能识别出忠实 |
| 7 多模态 | 否（BBQ、MedQA，各 30 题子样本） |
| 8 指导训练数据 | 否 |
| 9 借鉴与局限 | 直接用作验证协议：Teacher 说"Student 错在没听到语气"就是一条 EE，用 Student 侧干预得到 CE 来检验。作者自述局限：与其他概念高度相关的概念，CE 会被低估；依赖辅助 LLM，存在错误 |

## 3. 对"只输出字母、开放权重"Student 的可迁移性

| 技术 | 能否迁移 | 理由 |
|---|---|---|
| 只读最终字母让 Teacher 解释 | 能运行，不能当证据 | Turpin、Walk the Talk 都表明解释与因果作用不一致 |
| CoT 步骤定位、PRM | 不能 | 没有步骤；强制 Student 输出 CoT 会改变被诊断的行为 |
| 选项 logit 分布 | 能 | 一次前向就能得到正确选项的概率、所选错误选项与正确选项的差距、熵 |
| 选项排列（PriDe） | 能 | 只改顺序，便宜，可分离字母/位置先验 |
| 部分输入（choices-only、题干+选项、去视频、去音频） | 能 | 与 Daily-Omni 模态消融衔接，结果为 Student 侧证据 |
| 片段消融 + 线性代理（ContextCite） | 能，需改造 | 片段要改成模态与时间段；视频片段间信息冗余较多，线性假设可能失效 |
| 概念反事实（Walk the Talk） | 部分 | 文本概念可改写；视频里的"语气、表情"难以干净编辑，可先只改字幕/题干中的概念 |
| 多次采样一致性 | 部分 | 对 MCQ 而言就是选项分布熵，logits 已直接给出 |
| 梯度/attention 归因 | 可做，但不优先 | ContextCite 结果显示 attention 不稳定 |

## 4. 验证协议（归因可信度）

1. **干预一致性**（ContextCite LDS 的 MCQ 版）：任一归因方法预测"去掉某片段/模态后正确选项 logit 怎么变"，在留出的随机消融上与实测比 Spearman 相关。
2. **解释忠实度**（Walk the Talk 的 CE–EE 版）：Teacher 给出的错因标签视为 EE，Student 侧干预得到的 logit 分布 KL 视为 CE，统计二者一致率。
3. **去偏改对率**（PriDe）：排列平均后改对的样本比例，即"字母/位置先验"错误的上界。
4. **部分输入基线**（Balepur）：choices-only 准确率高于多数类基线的程度，作为 option_shortcut 的 Student 侧证据。
5. 训练后验证（V 类）：本轮文本文献中未找到直接做法，证据不足。

## 【针对当前项目的建议】

- 在 790 例上先跑 Student 侧零成本诊断：①记录 4 个选项的 logits；②选项循环排列；③ choices-only / 题干+选项 / 去音频 / 去视频 / 全输入。每次只需前向，不用 Teacher API。
- 先剔除排列后改对的样本（先验错误）和 choices-only 就选错且全模态也不变的样本（与多模态无关），再把剩余样本交给机制发现。
- Teacher 的 117/69/66 分类只作为待检验的 EE；按第 4 节协议 2 统计每类与 Student 干预结果的一致率，一致率低的类别不用于检索和合成。
- 模态归因优先用"整模态消融 + 正确选项 logit 差"，ContextCite 式时间段消融作为第二步，并用 LDS 自检。

## 【尚未验证的研究假设】

- Teacher 标为 option_shortcut 的样本，Student 在 choices-only 下会保持同一错误选项的比例高于其他类别。
- Teacher 标为 audio 的样本，去掉音频后 Student 正确选项 logit 的变化小于其他类别（若 Student 本来就没用音频）。
- 选项排列能纠正的样本占 790 例的比例不大，大部分错误不是字母先验所致。
- 视频时间段消融的线性代理 LDS 会低于 ContextCite 在文本上的结果，因为相邻片段信息冗余。

## 证据边界

- FLARE（"error analysis framework for diagnosing LLMs"）：arXiv API 一次查询未找到，不引用。
- 文本领域"用 LLM 做错误分析 / judge 可靠性 + 人工错误分类"的专门论文：本轮关键词查询无返回，证据不足。
- 未打开任何代码仓库；ContextCite 所用消融次数未从 HTML 提取到，未写入。

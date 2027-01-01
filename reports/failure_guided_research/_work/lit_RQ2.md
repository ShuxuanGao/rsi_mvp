# RQ2 文献记录：从多个 bad case 提取可迁移的共同失败机制

检索说明：3 轮内共筛 7 篇，保留 6 篇。arXiv 元数据通过 arxiv.org/abs 页面核验；CDS 通过 ACL Anthology 页面核验。论文 PDF 下载多次中断，CDS 未能读到正文。EvalTree 读了 arXiv HTML 全文的相关部分。其余只读了摘要。

### EvalTree: Profiling Language Model Weaknesses via Hierarchical Capability Trees
- 作者 Zhiyuan Zeng, Yizhong Wang, Hannaneh Hajishirzi, Pang Wei Koh | 2025 | COLM 2025（arXiv 评论栏标注，已核验 arXiv 页面） | https://arxiv.org/abs/2503.08893 | https://github.com/Zhiyuan-Zeng/EvalTree （论文首页给出）
- 阅读深度: 全文（Method 3.1、Experiments 5.2/5.3/5.5、附录 G 消融）
- 解决的问题: 给定模型在 benchmark 每个样本上的对错，生成"自然语言弱点描述"，并用它指导训练数据收集。
- 输入输出与流程: 输入是每个样本的 (input, 参考解答, 对错)。四阶段：(1) 让 LM 为每个样本写一条 gerund 形式的"所需能力"描述，要求不含具体题目内容；(2) 对能力描述做句向量；(3) 递归 K-Means，簇数在 2 到上限之间按 Silhouette 选，直到叶子=单个样本；(4) 自底向上让 LM 概括每个节点的子节点。然后在每个节点算准确率，用阈值抽取"显著低于阈值"的节点作为弱点 profile。
- 关键验证实验: (a) Ground-truth 弱点评估：人工为 MATH 和 WildChat10K 各设计共 10 个已知弱点粒度，在合成的评测结果上算 F1，多数 profile 大小下 EvalTree 高于 TextDiff 和 QualEval；(b) 外部评估：以弱点为 prompt 让生成 LM 造训练输入，在 MATH（Llama 3.1 8B Instruct）和 DS-1000（DeepSeek-Coder-Base 6.7B）上微调，5 个种子，EvalTree 引导的数据准确率最高，略高于直接从 profiling set 采样（该基线本身有分布匹配的优势）；(c) 泛化：MATH 建树、CollegeMath 测试，WildChat10K 建树、ShareGPT10K 和 Chatbot Arena 子集测试，测试集上弱点实例的性能与阈值趋势基本一致；(d) 成本：LM 调用量不随 profile 大小增长，TextDiff 和 QualEval 约为其 20 倍和 8 倍（k=20）。具体准确率数字未从正文表格逐项核对，只记录定性结论。
- 依赖假设: 样本对错标签可靠；能力描述能由"题目+正确解答"写出；MATH 类任务的能力有清晰层级。
- 可迁移部分: "先写与具体内容无关的能力描述，再聚类"的两步结构；叶子=单样本、可在任意粒度切；用阈值控制弱点严格度；在留出集上检验弱点实例性能；弱点描述直接作为数据生成指导。
- 不可迁移部分: 能力描述依赖"正确解答"文本，我们的视频题没有；Student 只输出选项字母，不能区分 wrong 的来源；对错标签含大量 benchmark 缺陷（790 中仅 318 为候选），会污染节点准确率；只验证了文本任务。
- 优先级 P0

### CDS: Data Synthesis Method Guided by Cognitive Diagnosis Theory
- 作者 Haokun Zhao, Jinyi Han, Jiaqing Liang, Yanghua Xiao, Xiaojun Meng, Jiansheng Wei | 2025 | Findings of ACL 2025（ACL Anthology 页面核验，ID 2025.findings-acl.439，pp. 8370-8393） | https://aclanthology.org/2025.findings-acl.439/ | 摘要中给出 https://anonymous.4open.science/r/cds-04D1 （匿名仓库，正式仓库未找到）
- 阅读深度: 核验级（仅摘要和元数据；PDF 下载中断，Method/Exp/消融未读）
- 注意: 用户引用的标题"CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive ..."与 Anthology 上的标题"CDS: Data Synthesis Method Guided by Cognitive Diagnosis Theory"不一致。作者、主题、年份对得上，但是否同一篇版本（例如 arXiv 另有标题）未能核实。
- 解决的问题: 常规评测给不出细粒度模型画像，不能指导数据合成。
- 输入输出与流程（仅摘要层）: 借 Cognitive Diagnosis Theory 把评测结果细化到 knowledge component 级别的模型画像；两种"诊断-合成"策略做针对弱点的数据合成；再加数据增强与筛选流水线以提高质量和多样性。
- 关键验证实验（摘要数字）: 多个开源模型，代码生成最多 +6.00%，数学推理最多 +13.10%，学术考试最多 +5.43%。基线、消融、是否有留出检验：未读，证据不足。
- 依赖假设: 题目与 knowledge component 之间存在可定义的映射（Q 矩阵类结构）。这是教育测量的假设，未核实论文如何自动获得它。
- 可迁移部分: "题目 × 知识成分"二部结构；按成分而非按题诊断；诊断后做针对性合成并筛选。
- 不可迁移部分: 数学、代码、学科考试的知识成分是显式的，社会推理没有现成成分表。
- 优先级 P0（但需补读正文再下结论）

### Goal-Driven Explainable Clustering via Language Descriptions
- 作者 Zihan Wang, Jingbo Shang, Ruiqi Zhong | 2023 | EMNLP 2023（arXiv Comments 注明，主 Agent 补核） | https://arxiv.org/abs/2305.13749 | https://github.com/ZihanWangKi/GoalEx （摘要给出）
- 阅读深度: 核验级（摘要）
- 解决的问题: 无监督聚类不考虑用户目标，也不解释簇含义。
- 输入输出与流程: 输入语料和一句"目标描述"（摘要示例："按标注者认为摘要不完美的原因聚类"），输出每个簇的自然语言解释。步骤：用 "[语料子集] + [目标] + 列出若干解释" 提示 LM 生成候选解释；逐样本判断是否满足每条解释；用整数线性规划选一组解释，覆盖尽量多样本并尽量少重叠。
- 关键验证实验: 摘要称自动和人工评测下比先前方法更准确、更贴合目标。具体数字未读。
- 依赖假设: 解释可被 LM 当作分类器可靠执行。
- 可迁移部分: "目标"决定聚类轴，可以把目标写成"按 Student 为什么选错聚类"，从而把任务类别和失败机制分开；解释即判定准则，可回判每个样本是否属于；ILP 覆盖选择。
- 不可迁移部分: 输入是文本评论，不是带视频的样本；仅比较聚类质量，没有训练数据实验。
- 优先级 P1

### Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using LLooM
- 作者 Michelle S. Lam, Janice Teoh, James Landay, Jeffrey Heer, Michael S. Bernstein | 2024 | CHI 2024（arXiv 评论栏 "To appear at CHI 2024"） | https://arxiv.org/abs/2404.12259 | 代码链接未核实
- 阅读深度: 核验级（摘要）
- 解决的问题: 主题模型输出低层关键词，难解释；要产出带"显式纳入标准"的高层概念。
- 输入输出与流程: LLM 迭代地对采样文本做合成，提出越来越概括的概念，每个概念带 inclusion criteria，再用于给全部文本打分。
- 关键验证实验: 摘要称概念质量和数据覆盖优于主题模型，另有 4 个分析场景和专家案例。数字未读。
- 依赖假设: 分析者能参与迭代。
- 可迁移部分: 概念 = 名称 + 纳入标准，可作为"机制卡片"的格式；覆盖率可当归纳质量指标。
- 不可迁移部分: 纯文本探索分析，无训练验证。
- 优先级 P1

### Domino: Discovering Systematic Errors with Cross-Modal Embeddings
- 作者 Sabri Eyuboglu, Maya Varma, Khaled Saab, Jean-Benoit Delbrouck, Christopher Lee-Messer, Jared Dunnmon, James Zou, Christopher Ré | 2022 | ICLR 2022 Oral（arXiv 评论栏） | https://arxiv.org/abs/2203.14960 | 代码链接未核实
- 阅读深度: 核验级（摘要）
- 解决的问题: 高维输入（图像、音频）上找出模型系统性出错的"切片"，并要求切片既低性能又"连贯"（可由人理解的概念统一）。
- 输入输出与流程: 用跨模态嵌入（图文共享空间）加误差感知混合模型发现切片，并生成自然语言描述。
- 关键验证实验: 设计了覆盖 1,235 个切片发现设置的评估框架（自然图像、医学图像、时间序列）；Domino 准确识别其中 36%，比先前方法高 12 个百分点。
- 依赖假设: 有对齐良好的跨模态嵌入；切片由视觉或信号概念定义。
- 可迁移部分: 把"低性能"和"连贯"作为两个独立判据；用已知切片做合成评估的思路。
- 不可迁移部分: 嵌入空间捕获的是内容概念，难以捕获"表面诚恳实为玩笑"这类语用结构；没有训练数据实验。
- 优先级 P1

### Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models
- 作者 Mayee F. Chen, Nicholas Roberts, Kush Bhatia, Jue Wang, Ce Zhang, Frederic Sala, Christopher Ré | 2023 | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2307.14430 | 代码链接未核实
- 阅读深度: 核验级（摘要）
- 解决的问题: 在固定 token 预算下选数据，假设技能之间存在学习顺序。
- 输入输出与流程: 用数据定义技能和有序技能集，在线采样技能混合比例（持续预训练和微调两种设置）。
- 关键验证实验: LEGO 合成数据持续预训练比随机采样高 36.5 个点；Natural Instructions 微调目标技能验证损失比只训目标技能数据低 13.6%；RedPajama 上 3B 模型用 1B token 超过均匀采样 3B token 的基线。
- 依赖假设: 技能可由数据切分；技能间有前置关系。
- 可迁移部分: 前置技能的概念；技能混合比例而非单技能。
- 不可迁移部分: 技能由数据来源或标注预先定义，不是从失败中归纳；规模和任务与我们差别大。
- 优先级 P2

## 已筛选但未列入核心
- TnT-LLM: Text Mining at Scale with Large Language Models（Wan 等，arXiv 2403.12173，2024）。两阶段：LLM 迭代生成并精炼标签分类体系，再用 LLM 标注训练轻量分类器。venue 未核实。与 GoalEx/LLooM 功能重叠，可借其"归纳后分类器规模化回判"思路，未深读。
- 未找到"从多个失败样本归纳机制并构造训练数据、且在多模态/社会推理任务上验证"的论文，证据不足。

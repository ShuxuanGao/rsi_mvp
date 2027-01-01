# Task A 文献笔记：文本 LLM 错误归因

检索说明：WebSearch 未用；arXiv API（id_list 与 search_query）、arXiv abs/html 页面、OpenReview API 核验。共 3 轮检索：①候选论文 id_list 元数据；② FLARE 一次查询；③ judge/error-taxonomy 关键词查询（返回为空）+ OpenReview 补核 venue。筛选新论文 11 篇，核心 4 篇，深读 4 篇（均为 Method+实验关键段+Limitations，非逐表全文）。
复用 RQ1 已覆盖：Turpin 2023、Lanham 2023、ProcessBench、Stan et al.、Daily-Omni，不重复记录。

## 一行索引（title | authors | year | verified venue | link | code | 阅读深度）

- Large Language Models Are Not Robust Multiple Choice Selectors (PriDe) | Chujie Zheng, Hao Zhou, Fandong Meng, Jie Zhou, Minlie Huang | 2023 | ICLR 2024 Spotlight（arXiv comment） | https://arxiv.org/abs/2309.03882 | https://github.com/chujiezheng/LLM-MCQ-Bias（论文给出，未打开） | 部分正文（2.4、3.1-3.3、4.3 表格片段）
- Artifacts or Abduction: How Do LLMs Answer Multiple-Choice Questions Without the Question? | Nishant Balepur, Abhilasha Ravichander, Rachel Rudinger | 2024 | ACL 2024（arXiv comment） | https://arxiv.org/abs/2402.12483 | https://github.com/nbalepur/mcqa-artifacts（论文给出，未打开） | 部分正文（摘要、2 实验设置、5.3、引言 AQI 结论、9 Limitations）
- ContextCite: Attributing Model Generation to Context | Benjamin Cohen-Wang, Harshay Shah, Kristian Georgiev, Aleksander Madry | 2024 | NeurIPS 2024 poster（OpenReview venue 字段） | https://arxiv.org/abs/2409.00729 | https://github.com/MadryLab/context-cite（论文给出，未打开） | 部分正文（2 方法与 LDS 定义、3 surrogate 设计、4 基线与结果段、C.4 Limitations）
- Walk the Talk? Measuring the Faithfulness of Large Language Model Explanations | Katie Matton, Robert Osazuwa Ness, John Guttag, Emre Kıcıman | 2025 | ICLR 2025 Spotlight（arXiv comment） | https://arxiv.org/abs/2504.14150 | https://github.com/kmatton/walk-the-talk（论文给出，未打开） | 部分正文（2 定义、3 估计方法、4.1/4.2 片段、6 Limitations、附录 C.1 片段）
- Do Models Explain Themselves? Counterfactual Simulatability of Natural Language Explanations | Yanda Chen, Ruiqi Zhong, Narutatsu Ri, Chen Zhao, He He, Jacob Steinhardt, Zhou Yu, Kathleen McKeown | 2023 | ICML 2024 Spotlight（OpenReview venue 字段） | https://arxiv.org/abs/2307.08678 | 未核验 | 核验级（摘要）
- The Probabilities Also Matter: A More Faithful Metric for Faithfulness of Free-Text Explanations in LLMs (CCT) | Noah Y. Siegel, Oana-Maria Camburu, Nicolas Heess, Maria Perez-Ortiz | 2024 | ACL 2024（arXiv comment） | https://arxiv.org/abs/2404.03189 | 未核验 | 核验级（摘要）
- Faithfulness Tests for Natural Language Explanations | Pepa Atanasova, Oana-Maria Camburu, Christina Lioma, Thomas Lukasiewicz, Jakob Grue Simonsen, Isabelle Augenstein | 2023 | ACL 2023 short（arXiv comment） | https://arxiv.org/abs/2305.18029 | 未核验 | 核验级（摘要）
- On Measuring Faithfulness or Self-consistency of Natural Language Explanations (CC-SHAP) | Letitia Parcalabescu, Anette Frank | 2023 | ACL 2024 Main（arXiv comment） | https://arxiv.org/abs/2311.07466 | 未核验 | 核验级（摘要）
- LLMs cannot find reasoning errors, but can correct them given the error location | Gladys Tyen, Hassan Mansoor, Victor Cărbune, Peter Chen, Tony Mak | 2023 | ACL 2024 Findings（arXiv comment） | https://arxiv.org/abs/2311.08516 | 未核验（数据集 BIG-Bench Mistake 已发布，据摘要） | 核验级（摘要）
- Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in NLG | Lorenz Kuhn, Yarin Gal, Sebastian Farquhar | 2023 | ICLR 2023 Spotlight（arXiv comment） | https://arxiv.org/abs/2302.09664 | 未核验 | 核验级（摘要）
- Language Models (Mostly) Know What They Know | Kadavath et al.（Anthropic） | 2022 | arXiv 预印本（未核实录用；comment 无 venue） | https://arxiv.org/abs/2207.05221 | 无 | 核验级（摘要末段）

## 核心论文笔记

### PriDe（2309.03882）
- 问题：MCQ 中模型偏好特定选项字母（selection bias），原因是什么、如何去除。
- 方法：两个消融区分原因。打乱 ID 顺序（只留 token bias）几乎不改变 RStd；去掉 ID 让模型直接选内容，RStd 明显下降 → 主要原因是对 A/B/C/D token 的先验（token bias）。例：gpt-3.5-turbo 0-shot MMLU，Default RStd 5.5 → Removing IDs 1.0（Table 2）。
- PriDe：假设观测分布 = ID 先验 × 内容真实信念；在少量测试样本（如 5%）上做选项内容循环/全排列，按公式估计逐样本先验，取平均为全局先验，再除掉。无需标签。先验在 2%-20% 样本量下稳定。
- 访问：开源模型用选项 token 概率；20 个 LLM，MMLU/ARC/CSQA。
- 4.3 表格：报告了去偏后预测改变的样本比例及 F→T / T→F 方向（例 llama-7B PriDe Changed 27.2%），说明可以逐样本识别"因先验而选错"。
- 局限：先验被假设与选项顺序无关、只依赖题目；对音视频未验证。

### Artifacts or Abduction（2402.12483）
- 问题：LLM 不看题干只看选项能否答对，为什么。
- 方法：choices-only prompt；三个假设检验：记忆（无证据）、选项动态（单选项孤立打分 vs 全组选项）、溯因推断题目（AQI）。
- 数据：LLaMA-2 70B、Falcon 40B、Mixtral 8x7B、Phi-2；ARC-Challenge、MMLU、HellaSwag；few-shot。
- 结果：choices-only 在 11/12 设置超过多数类基线，最高 +0.33；单选项先验不能完全解释，模型利用选项间关系；LLaMA 在 ARC 上 43 个 AQI 命中例中 42% 推断题目与原题同义。
- 局限：作者自述为黑盒，未用 logits。
- 对本项目：option_shortcut 117 例可用 Student 侧 choices-only 检验。

### ContextCite（2409.00729）
- 问题：生成内容由上下文的哪些片段导致。
- 方法：随机消融上下文片段（句子为单位）→ 记录原响应 logit 化概率 → 拟合 Lasso 稀疏线性代理模型 → 权重即归因分。
- 验证：LDS（随机消融下代理预测效应与真实概率的 Spearman 相关）；top-k 消融后的 log-prob 下降；基线 attention、梯度范数、语义相似度、leave-one-out。结果段：ContextCite 一致匹敌或超过基线；attention 在 Llama-3-8B 接近，在 Phi-3-mini 差。
- 模型：Llama-3-8B/70B、Mistral-7B、Phi-3-mini（instruct）。
- 局限（C.4）：多片段含同一信息时线性假设失效；模型靠预训练知识时找不到来源；删句破坏指代；比生成本身贵。消融次数数值在 HTML 中未成功提取，未记录。

### Walk the Talk（2504.14150）
- 问题：LLM 自述解释是否反映真正影响答案的概念。
- 方法：辅助 LLM（GPT-4o）抽取题中概念并生成反事实（替换或移除概念）；对原题和反事实各采样 50 次答案；因果效应 CE = 答案分布 KL；解释隐含效应 EE 由辅助 LLM 判定；忠实度 = CE 与 EE 的 PCC；Bayesian hierarchical 模型跨题部分共享以降低方差。
- 数据：BBQ（社会偏见）、MedQA；每个数据集 30 题子样本（成本原因）。
- 结果：BBQ 上 GPT-3.5 比 GPT-4o、Claude-3.5-Sonnet 更忠实；解释隐瞒了安全措施/身份信息的影响；MedQA 上对证据影响有误导性陈述。
- 局限：高相关概念的效应会被低估（删一句模型仍能从其他线索推断）；依赖辅助 LLM，存在错误；需数据集特定 prompt。
- 对本项目：CE 的定义（干预前后答案分布 KL）可直接用于 Student 的选项分布；Teacher 声称的错因 = EE，可用 CE 检验。

## 筛选但未入核心
- Chen et al. 反事实可模拟性：解释能否让人预测模型在反事实上的输出；precision 低且与 plausibility 不相关。需模型给解释，本项目 Student 无解释，仅作 Teacher 归因验证思路。
- Siegel CCT：在 Atanasova CT 上把"答案是否翻转"换成预测分布的总偏移；支持使用 logits 的连续度量。
- Atanasova：反事实编辑器插入理由 + 依据解释重建输入两种测试。
- Parcalabescu CC-SHAP：指出现有忠实性测试只测输出层自洽；11 个开源 LLM。
- Tyen：LLM 难以定位推理错误但给定位置能改正；需要 CoT 步骤，不适用。
- Kuhn 语义熵、Kadavath P(IK)：多样本一致性/自评不确定性，作为"模型不确定"的信号；MCQ 上退化为选项分布熵。

## FLARE
arXiv API `ti:FLARE AND abs:"error analysis"` 一次查询，只返回无关的太阳耀斑论文。未找到，不引用。

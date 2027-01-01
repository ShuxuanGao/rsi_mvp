# 文献索引（2026-11-24）

核验方式：主 Agent 用 curl 抓取 arXiv abs 页面，逐篇核对标题和 Comments 字段（录用信息）。CDS 的信息来自 ACL Anthology 页面（由 RQ2 Agent 核验）。若 Comments 中没有录用信息，统一写"arXiv 预印本（未核实录用）"，不代表论文没有被录用。代码链接注明"未打开"的，表示只在论文页面上看到了链接，没有核实仓库本身。

阅读深度：**全文** 指读了 Method、Experiments 和 Ablation 的相关部分；**部分正文** 指读了与本项目相关的段落；**核验级** 指只核对了元数据和所引用的方法细节。

| # | 论文 | 年份 | 状态 | 链接 / 代码 | RQ | 优先级 | 实际阅读深度 |
|---|---|---|---|---|---|---|---|
| 1 | EvalTree: Profiling Language Model Weaknesses via Hierarchical Capability Trees（Zeng, Wang, Hajishirzi, Koh） | 2025 | COLM 2025 | [arXiv 2503.08893](https://arxiv.org/abs/2503.08893) / [GitHub](https://github.com/Zhiyuan-Zeng/EvalTree) | RQ2 | P0 | 全文 |
| 2 | Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting（Turpin, Michael, Perez, Bowman） | 2023 | NeurIPS 2023 | [arXiv 2305.04388](https://arxiv.org/abs/2305.04388) / 未核验 | RQ1 | P0 | 部分正文 |
| 3 | Daily-Omni: Towards Audio-Visual Reasoning with Temporal Alignment across Modalities（Zhou, Wang, Wu, Jiang） | 2025 | arXiv 预印本（未核实录用） | [arXiv 2505.17862](https://arxiv.org/abs/2505.17862) / [GitHub](https://github.com/Lliar-liar/Daily-Omni)（未打开） | RQ1, RQ3 | P0 | 部分正文。主 Agent 复核了约 47% 的 text-only 过滤 |
| 4 | Deep Video Discovery: Agentic Search with Tool Use for Long-form Video Understanding（Zhang 等） | 2025 | NeurIPS 2025 | [arXiv 2505.18079](https://arxiv.org/abs/2505.18079) / [GitHub](https://github.com/microsoft/DeepVideoDiscovery)（未打开） | RQ3 | P0 | 全文 |
| 5 | CDS: Data Synthesis Method Guided by Cognitive Diagnosis Theory（Zhao 等） | 2025 | Findings of ACL 2025 | [Anthology 2025.findings-acl.439](https://aclanthology.org/2025.findings-acl.439/) / 匿名仓库 | RQ2 | P0（需要补读） | 核验级。PDF 下载被截断，正文未读 |
| 6 | Learning from Reasoning Failures via Synthetic Data Generation（Stan, Aflalo, Madasu, Lal, Howard） | 2025 | arXiv 预印本。用户称 AAAI 2026，arXiv 页面未注明，未核实 | [arXiv 2504.14523](https://arxiv.org/abs/2504.14523) / 未找到 | RQ1 | P1 | 全文（Method、人工评估），Ablation 的数字未逐项核对 |
| 7 | Goal-Driven Explainable Clustering via Language Descriptions（GoalEx；Wang, Shang, Zhong） | 2023 | EMNLP 2023 | [arXiv 2305.13749](https://arxiv.org/abs/2305.13749) / [GitHub](https://github.com/ZihanWangKi/GoalEx)（未打开） | RQ2 | P1 | 核验级 |
| 8 | Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using LLooM（Lam 等） | 2024 | CHI 2024 | [arXiv 2404.12259](https://arxiv.org/abs/2404.12259) / 未核验 | RQ2 | P1 | 核验级 |
| 9 | Domino: Discovering Systematic Errors with Cross-Modal Embeddings（Eyuboglu 等） | 2022 | ICLR 2022 Oral | [arXiv 2203.14960](https://arxiv.org/abs/2203.14960) / 未核验 | RQ2 | P1 | 核验级 |
| 10 | Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension（Luo 等） | 2024 | NeurIPS 2025 | [arXiv 2411.13093](https://arxiv.org/abs/2411.13093) / [GitHub](https://github.com/Leon1207/Video-RAG-master)（未打开） | RQ3 | P1 | 全文（含消融 Table 4/5） |
| 11 | ReasonIR: Training Retrievers for Reasoning Tasks（Shao 等） | 2025 | arXiv 预印本（未核实录用） | [arXiv 2504.20595](https://arxiv.org/abs/2504.20595) / [GitHub](https://github.com/facebookresearch/ReasonIR)（未打开） | RQ3 | P1 | 全文。BRIGHT 精排分数在文中有 36.8 和 36.9 两种写法 |
| 12 | Measuring Faithfulness in Chain-of-Thought Reasoning（Lanham 等） | 2023 | arXiv 预印本（未核实录用） | [arXiv 2307.13702](https://arxiv.org/abs/2307.13702) | RQ1 | P2 | 核验级 |
| 13 | ProcessBench: Identifying Process Errors in Mathematical Reasoning（Zheng 等） | 2024 | ACL 2025 | [arXiv 2412.06559](https://arxiv.org/abs/2412.06559) | RQ1 | P2 | 核验级。需要 CoT，本项目不能直接迁移 |
| 14 | Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models（Chen 等） | 2023 | arXiv 预印本（未核实录用） | [arXiv 2307.14430](https://arxiv.org/abs/2307.14430) | RQ2 | P2 | 核验级 |
| 15 | Promptriever: Instruction-Trained Retrievers Can Be Prompted Like Language Models（Weller 等） | 2024 | arXiv 预印本（未核实录用） | [arXiv 2409.11136](https://arxiv.org/abs/2409.11136) / 未核验 | RQ3 | P2 | 核验级 |
| 16 | MomentSeeker: A Task-Oriented Benchmark For Long-Video Moment Retrieval（Yuan 等） | 2025 | arXiv 预印本（未核实录用） | [arXiv 2502.12558](https://arxiv.org/abs/2502.12558) | RQ3 | P2 | 核验级。主 Agent 复核了 R@1 5.9–19.7 |

## 未能核实的条目
- **FLARE**（用户引用："FLARE: An Error Analysis Framework for Diagnosing LLM ..."）：RQ1 Agent 和主 Agent 在 arXiv 标题检索与全文检索中都没有找到，WebSearch 也没有返回结果。存在与否未确认，报告中没有引用。如果手头有链接，请补充。
- **CDS 标题不一致**：用户引用的标题是 "Knowledge Component-Driven Data Synthesis Guided by Cognitive ..."，Anthology 上的标题是 "Data Synthesis Method Guided by Cognitive Diagnosis Theory"。作者、主题和年份一致，但是否为同一篇的不同版本未核实。
- **Stan et al. 的 AAAI 2026 录用状态**：arXiv v2（2026-01-12）的页面没有写明录用信息。

各篇的详细笔记见 `_work/lit_RQ1.md`、`_work/lit_RQ2.md`、`_work/lit_RQ3.md`。

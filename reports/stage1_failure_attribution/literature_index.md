# 文献索引（Stage 1 错误归因，2026-11-27）

核验方式：子 Agent 抓取 arXiv abs/HTML 页面、ACL Anthology、OpenReview（部分被 403 拦截），核对标题、作者和录用字段。主 Agent 另外复核了以下几项：
- AVLLM See and Hear：CVPR Findings
- AVHBench：ICLR 2025
- DataEnvGym：ICLR 2025 Spotlight，以及 47.90/43.48、53.02/48.18 两组数字
- SCEval：EMNLP 2026 Findings，以及 Qwen3-Omni-30B 的 71.20 和 56.85/57.96/67.25
- DeSIQ：63.35%
- CDS：PDF 首页标题

说明：
- 录用状态无法确认的，一律写"arXiv 预印本（未核实录用）"。这不代表论文没有被录用。
- 所有代码仓库都没有读过代码。标"未打开"的，只是在论文里看到了链接。
- 阅读深度：**全文** = 读了 Method、Experiments、Ablation 的相关部分；**部分正文** = 读了相关段落；**核验级** = 只核对了元数据和摘要。
- 方法类别：D 描述性分类，T Teacher 事后解释，I Student 行为干预，M 内部模型信息，V 训练后验证。
- 前次调研（`reports/failure_guided_research/literature_index.md`）已核验的 16 篇不再重复列出，只在最后一节列出本轮引用到的几篇。

## 核心论文（精读）

| # | 论文 | 年份 | 录用状态 | 链接 / 代码 | 方向 | 类别 | 阅读深度 |
|---|---|---|---|---|---|---|---|
| A1 | Large Language Models Are Not Robust Multiple Choice Selectors（PriDe；Zheng, Zhou, Meng, Zhou, Huang） | 2023 | ICLR 2024 Spotlight | [arXiv 2309.03882](https://arxiv.org/abs/2309.03882) / [GitHub](https://github.com/chujiezheng/LLM-MCQ-Bias)（未打开） | A | I/M | 部分正文 |
| A2 | Artifacts or Abduction: How Do LLMs Answer Multiple-Choice Questions Without the Question?（Balepur, Ravichander, Rudinger） | 2024 | ACL 2024 | [arXiv 2402.12483](https://arxiv.org/abs/2402.12483) / [GitHub](https://github.com/nbalepur/mcqa-artifacts)（未打开） | A | I | 部分正文 |
| A3 | ContextCite: Attributing Model Generation to Context（Cohen-Wang, Shah, Georgiev, Madry） | 2024 | NeurIPS 2024 poster（OpenReview） | [arXiv 2409.00729](https://arxiv.org/abs/2409.00729) / [GitHub](https://github.com/MadryLab/context-cite)（未打开） | A | I/M | 部分正文 |
| A4 | Walk the Talk? Measuring the Faithfulness of Large Language Model Explanations（Matton, Ness, Guttag, Kıcıman） | 2025 | ICLR 2025 Spotlight | [arXiv 2504.14150](https://arxiv.org/abs/2504.14150) / [GitHub](https://github.com/kmatton/walk-the-talk)（未打开） | A | I（忠实度验证） | 部分正文 |
| B1 | Do Audio-Visual Large Language Models Really See and Hear?（Selvakumar, Jayakumar, Sakshi, Ghosh, Gao, Manocha） | 2026 | CVPR Findings 2026 | [arXiv 2604.02605](https://arxiv.org/abs/2604.02605) / [GitHub](https://github.com/ramaneswaran/avllm_interpretability)（存在，未读） | B | M/I | 全文 |
| B2 | Lost in Time: A New Temporal Benchmark for VideoLLMs（TVBench；Cores 等） | 2024 | arXiv 预印本（未核实录用） | [arXiv 2410.07752](https://arxiv.org/abs/2410.07752) / HF 数据（未打开） | B | I/D | 全文 |
| B3 | AVHBench: A Cross-Modal Hallucination Benchmark for Audio-Visual LLMs（Sung-Bin 等） | 2024 | ICLR 2025 | [arXiv 2410.18325](https://arxiv.org/abs/2410.18325) / [GitHub](https://github.com/kaist-ami/AVHBench)（存在，未读） | B | I/V | 部分正文 |
| B4 | Prism: A Framework for Decoupling and Assessing the Capabilities of VLMs（Qiao 等） | 2024 | arXiv 预印本（未核实录用） | [arXiv 2406.14544](https://arxiv.org/abs/2406.14544) / [GitHub](https://github.com/SparksJoe/Prism)（存在，未读） | B | I | 部分正文 |
| B5 | Fork-Merge Decoding: Enhancing Multimodal Understanding in AV-LLMs（Jung, Jang, Choi, Chung） | 2025 | arXiv 预印本（未核实录用） | [arXiv 2505.20873](https://arxiv.org/abs/2505.20873) / 未找到代码 | B | M/I | 部分正文 |
| C1 | DeSIQ: Towards an Unbiased, Challenging Benchmark for Social Intelligence Understanding（Guo, Li, Haffari） | 2023 | EMNLP 2023 main（Anthology 2023.emnlp-main.191） | [arXiv 2310.18359](https://arxiv.org/abs/2310.18359) / 未见代码 | C | I | 全文 |
| C2 | Modality Fault Lines: Structural Corruptions Reveal Fragile Omni-Modal Reasoning（SCEval；Kang 等） | 2026 | Findings of EMNLP 2026（arXiv Comments，Anthology 未核） | [arXiv 2608.29278](https://arxiv.org/abs/2608.29278) / 未找到仓库 | C | I/D | 部分正文 |
| C3 | Social Genome: Grounded Social Reasoning Abilities of Multimodal Models（Mathur, Qian, Liang, Morency） | 2025 | arXiv 预印本（未核实录用，Comments 写 Under Review） | [arXiv 2502.15109](https://arxiv.org/abs/2502.15109) / 项目页（未打开） | C | D | 部分正文 |
| C4 | FANToM: A Benchmark for Stress-testing Machine Theory of Mind in Interactions（Kim 等） | 2023 | EMNLP 2023 main（Anthology 2023.emnlp-main.890） | [arXiv 2310.15421](https://arxiv.org/abs/2310.15421) / 项目页（未打开） | C | D/I | 部分正文 |
| C5 | EgoToM: Benchmarking Theory of Mind Reasoning from Egocentric Videos（Li 等） | 2025 | arXiv 预印本（未核实录用） | [arXiv 2503.22152](https://arxiv.org/abs/2503.22152) / [GitHub](https://github.com/facebookresearch/EgoToM)（未打开） | C | D/I | 部分正文 |
| D1 | CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive Diagnosis Theory（Zhao 等） | 2025 | Findings of ACL 2025（Anthology 2025.findings-acl.439） | [Anthology](https://aclanthology.org/2025.findings-acl.439/) / 匿名仓库（未打开） | D | T/D/V | 全文 |
| D2 | DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback（Khan, Stengel-Eskin, Cho, Bansal） | 2024 | ICLR 2025 Spotlight | [arXiv 2410.06215](https://arxiv.org/abs/2410.06215) / [GitHub](https://github.com/codezakh/dataenvgym)（未打开） | D | T/D/V | 全文 |
| D3 | Self-Error-Instruct: Generalizing from Errors for LLMs Mathematical Reasoning（Yu 等） | 2025 | arXiv 预印本（未核实录用；Semantic Scholar 标 ACL，Anthology 未核） | [arXiv 2505.22591](https://arxiv.org/abs/2505.22591) / [GitHub](https://github.com/ErxinYu/SEI)（未打开） | D | T/D/I/V | 全文 |
| D4 | LLMs-as-Instructors: Learning from Errors Toward Automating Model Improvement（Ying 等） | 2024 | arXiv 预印本（未核实录用；Semantic Scholar 标 EMNLP，主会/Findings 不明） | [arXiv 2407.00497](https://arxiv.org/abs/2407.00497) / 未找到代码 | D | T/V | 全文 |
| D5 | AutoDetect: Towards a Unified Framework for Automated Weakness Detection in LLMs（Cheng 等） | 2024 | Findings of EMNLP 2024 | [arXiv 2406.16714](https://arxiv.org/abs/2406.16714) / [GitHub](https://github.com/thu-coai/AutoDetect)（未打开） | D | T/I/V | 部分正文 |

## 筛选或核验级论文

| 论文 | 录用状态 | 链接 | 方向 | 用途 |
|---|---|---|---|---|
| Do Models Explain Themselves? Counterfactual Simulatability of NL Explanations（Chen 等） | ICML 2024 Spotlight（OpenReview） | [2307.08678](https://arxiv.org/abs/2307.08678) | A | 解释忠实度 |
| The Probabilities Also Matter（CCT；Siegel 等） | ACL 2024 | [2404.03189](https://arxiv.org/abs/2404.03189) | A | 解释忠实度 |
| Faithfulness Tests for Natural Language Explanations（Atanasova 等） | ACL 2023 short | [2305.18029](https://arxiv.org/abs/2305.18029) | A | 解释忠实度 |
| On Measuring Faithfulness or Self-consistency of NL Explanations（CC-SHAP；Parcalabescu, Frank） | ACL 2024 Main | [2311.07466](https://arxiv.org/abs/2311.07466) | A | 忠实度测试的元批评 |
| LLMs cannot find reasoning errors, but can correct them given the error location（Tyen 等） | Findings of ACL 2024 | [2311.08516](https://arxiv.org/abs/2311.08516) | A | CoT 定位，不可迁移 |
| Semantic Uncertainty（Kuhn, Gal, Farquhar） | ICLR 2023 Spotlight | [2302.09664](https://arxiv.org/abs/2302.09664) | A | 采样不确定性 |
| Language Models (Mostly) Know What They Know（Kadavath 等） | arXiv 预印本（未核实录用） | [2207.05221](https://arxiv.org/abs/2207.05221) | A | 置信度 |
| CG-Bench（Chen 等） | arXiv 预印本（未核实录用） | [2412.12075](https://arxiv.org/abs/2412.12075) | B | 线索片段可信度 |
| MM-SHAP（Parcalabescu, Frank） | ACL 2023 Main | [2212.08158](https://arxiv.org/abs/2212.08158) | B | 模态贡献 |
| Are We on the Right Way for Evaluating LVLMs?（MMStar） | arXiv 预印本（未核实录用） | [2403.20330](https://arxiv.org/abs/2403.20330) | B | 视觉无关题、数据泄漏 |
| Clever Hans or Neural Theory of Mind?（Shapira 等） | EACL 2024 long（Anthology 2024.eacl-long.138） | [2305.14763](https://arxiv.org/abs/2305.14763) | C | ToM 捷径 |
| Large Language Models Fail on Trivial Alterations to ToM Tasks（Ullman） | arXiv 预印本（未核实录用） | [2302.08399](https://arxiv.org/abs/2302.08399) | C | ToM 捷径 |
| ToMBench（Chen 等） | ACL 2024 | [2402.15052](https://arxiv.org/abs/2402.15052) | C | 能力分类 |
| MMToM-QA（Jin 等） | ACL 2024 | [2401.08743](https://arxiv.org/abs/2401.08743) | C | 多模态 ToM |
| BigToM（作者未核） | arXiv 预印本（未核实录用） | [2306.15448](https://arxiv.org/abs/2306.15448) | C | 仅标题 |
| MeetingToM（Wang 等） | arXiv 预印本（未核实录用） | [2607.19235](https://arxiv.org/abs/2607.19235) | C | 多人会议 ToM，候选 |
| VisionToM（Liu 等） | CVPR 2026 | [2603.24484](https://arxiv.org/abs/2603.24484) | C | 改进方法，不作证据 |
| PIVOTSBench | arXiv 预印本（未核实录用） | [2606.23092](https://arxiv.org/abs/2606.23092) | C | 仅标题 |
| Learning From Mistakes Makes LLM Better Reasoner（LEMA） | arXiv 预印本（未核实录用） | [2310.20689](https://arxiv.org/abs/2310.20689) | D | 错误数据训练 |
| LLM2LLM（Lee 等） | ACL 2024（主会/Findings 未核） | [2403.15042](https://arxiv.org/abs/2403.15042) | D | CDS、SEI 的基线 |
| SwS: Self-aware Weakness-driven Problem Synthesis（Liang 等） | arXiv 预印本（未核实录用） | [2506.08989](https://arxiv.org/abs/2506.08989) | D | 弱点驱动合成（RL） |
| Skill-Mix（Yu 等） | arXiv 预印本（未核实录用） | [2310.17567](https://arxiv.org/abs/2310.17567) | D | 评测方法，非核心 |
| Diagnosing and Rectifying Vision Models using Language（Zhang 等） | ICLR 2023 | [2302.04269](https://arxiv.org/abs/2302.04269) | D | 视觉模型诊断 |
| Discover and Cure（Wu 等） | ICML 2023 | [2305.00650](https://arxiv.org/abs/2305.00650) | D | 概念级纠正 |

## 本轮引用的前次已核验论文
Turpin 2023（NeurIPS 2023）、Lanham 2023、ProcessBench（ACL 2025）、Stan et al. 2504.14523（AAAI 2026 未核实）、Daily-Omni 2505.17862、EvalTree（COLM 2025）、GoalEx（EMNLP 2023）、LLooM（CHI 2024）。详见 `reports/failure_guided_research/literature_index.md`。

## 未能核实的条目
- **FLARE**：本轮在 arXiv 上又查了一次，仍未找到，不引用。
- **CDS 标题**：已解决。主 Agent 从 PDF 文本流核对，首页标题是 "CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive Diagnosis Theory"，与用户引用一致。Anthology 页面上的是简写标题。
- **SCEval 的数字**：取自去掉标签的 HTML 表格，列名对应需要用 PDF 复核。
- **AVLLM See and Hear** 称也测过 Qwen3-Omni，但已读部分没有其数字。
- **Self-Error-Instruct、LLMs-as-Instructors** 的录用状态只来自 Semantic Scholar，没有在 Anthology 核实。
- **DataEnvGym** 的 With State 与 No State 两组是否同数据量，正文没有写明。
- **DeSIQ** 中 RIWI/RAWI 的定义在 HTML 中丢失，是按命名推断的。
- OpenToM、Hi-ToM、ATOMS、BDIQA 和 IntentBench 自带的错误分析：本轮没有读，证据不足。
- arXiv API 和 Semantic Scholar 多次返回 429，OpenReview 返回 403，WebSearch 无结果，因此检索覆盖不完整。

逐篇笔记：`_work/lit_A.md`、`_work/lit_B.md`、`_work/lit_C.md`、`_work/lit_D.md`。

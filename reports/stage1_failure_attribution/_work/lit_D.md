# Task D 文献记录：面向训练数据构造的错误归因

检索说明：arXiv API 返回 429，改为逐个打开 arXiv abs 页面核验候选 ID；DBLP 被反爬页拦截；Semantic Scholar 只返回了 2 条 venue 字段，其余被限流。全文来源：CDS 用 ACL Anthology PDF（pdftotext），其余用 arXiv HTML。共筛 10 篇新论文 + 补读 CDS，核心 5 篇，深读 4 篇。

## 逐篇一行（title | authors | year | verified venue | link | code | 阅读深度）

- CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive Diagnosis Theory | Haokun Zhao, Jinyi Han, Jiaqing Liang, Yanghua Xiao, Xiaojun Meng, Jiansheng Wei | 2025 | Findings of ACL 2025（Anthology 2025.findings-acl.439，已核验） | https://aclanthology.org/2025.findings-acl.439.pdf | 摘要给出匿名仓库 https://anonymous.4open.science/r/cds-04D1（未打开） | 全文（3 Method、4 Setup、5.1-5.3、7 Limitations、附录 A 的 KC 表）
- DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback | Zaid Khan, Elias Stengel-Eskin, Jaemin Cho, Mohit Bansal | 2024 | ICLR 2025 Spotlight（arXiv Comments） | https://arxiv.org/abs/2410.06215 | https://github.com/codezakh/dataenvgym（HTML 中给出，未打开） | 全文（2、3.1-3.3、附录 E）
- Self-Error-Instruct: Generalizing from Errors for LLMs Mathematical Reasoning | Erxin Yu, Jing Li, Ming Liao, Qi Zhu, Boyang Xue, Minghui Xu 等 | 2025 | arXiv 预印本（未核实录用；Semantic Scholar 标为 ACL，未在 Anthology 核实） | https://arxiv.org/abs/2505.22591 | https://github.com/ErxinYu/SEI（HTML 中给出，未打开） | 全文（3、4.4、5.1-5.5、附录 C）
- LLMs-as-Instructors: Learning from Errors Toward Automating Model Improvement | Jiahao Ying, Mingbao Lin, Yixin Cao, Wei Tang, Bo Wang, Qianru Sun 等 | 2024 | arXiv 预印本（未核实录用；Semantic Scholar publicationVenue 为 EMNLP，未在 Anthology 核实，主会/Findings 不明） | https://arxiv.org/abs/2407.00497 | 未找到 | 全文（2、3、4、5、8、附录 C.2 prompt）
- AutoDetect: Towards a Unified Framework for Automated Weakness Detection in Large Language Models | Jiale Cheng, Yida Lu, Xiaotao Gu, Pei Ke, Xiao Liu, Yuxiao Dong 等 | 2024 | Findings of EMNLP 2024（arXiv Comments） | https://arxiv.org/abs/2406.16714 | https://github.com/thu-coai/AutoDetect（HTML 中给出，未打开） | 部分正文（3、4.1-4.3、附录 I；表格数字未逐项核对）
- Learning From Mistakes Makes LLM Better Reasoner (LEMA) | Shengnan An, Zexiong Ma, Zeqi Lin, Nanning Zheng, Jian-Guang Lou, Weizhu Chen | 2023 | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2310.20689 | https://github.com/microsoft/LEMA（摘要给出） | 核验级（摘要）
- LLM2LLM: Boosting LLMs with Novel Iterative Data Enhancement | Nicholas Lee, Thanakul Wattanawong, Sehoon Kim, Karttikeya Mangalam 等 | 2024 | ACL 2024（arXiv Comments；主会/Findings 未核实） | https://arxiv.org/abs/2403.15042 | 未核实 | 核验级（元数据；在 CDS、SEI 中作为基线出现）
- SwS: Self-aware Weakness-driven Problem Synthesis in Reinforcement Learning for LLM Reasoning | Xiao Liang, Zhong-Zhi Li, Yeyun Gong, Yang Wang, Hengyuan Zhang, Yelong Shen 等 | 2025 | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2506.08989 | 未核实 | 核验级（摘要）
- Skill-Mix: a Flexible and Expandable Family of Evaluations for AI models | Dingli Yu, Simran Kaur, Arushi Gupta, Jonah Brown-Cohen, Anirudh Goyal, Sanjeev Arora | 2023 | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2310.17567 | 未核实 | 核验级（摘要）。是评测方法，不是从失败生成数据，不列入核心
- Diagnosing and Rectifying Vision Models using Language | Yuhui Zhang, Jeff Z. HaoChen, Shih-Cheng Huang, Kuan-Chieh Wang, James Zou, Serena Yeung | 2023 | ICLR 2023（arXiv Comments） | https://arxiv.org/abs/2302.04269 | 未核实 | 核验级（摘要）
- Discover and Cure: Concept-aware Mitigation of Spurious Correlation | Shirley Wu, Mert Yuksekgonul, Linjun Zhang, James Zou | 2023 | ICML 2023（arXiv Comments） | https://arxiv.org/abs/2305.00650 | 未核实 | 核验级（标题与元数据）

## 关键笔记

### CDS（补读，P0）
- 流程：Ma（Qwen2-72B-Instruct）给训练划分 D_target 的每题打 KC 标签，分两步（先自由标注并汇总精炼成 KC 集合 K，再限定在 K 内重标），得到 Q-KC 0/1 矩阵。GAOKAO 直接用考纲章节名当 KC。Student 在 D_target 上评测。
- Global 策略：按 DINA 假设（答对=掌握该题全部 KC；答错=都没掌握）算每个 KC 的 Acc 和 Freq，Acc≤a 或 Freq≤f 判为弱 KC；只用 KC 名生成新题，不把原题放进 prompt（作者说放原题会导致改写原题）。
- Fine-grained 策略：Ma 读 Student 的错误解答，输出诊断过程 p_diag 和弱 KC，再把 (原题, 错误回答, p_diag, Kw) 一起作为合成 prompt。
- 增强：KC 约束改写（KC 不变）、多 KC 融合；限制每条数据 KC 上限。筛选：Stage1 Ma 按正确性与 KC 相关性打分；Stage2 CDSscore = 对数据所含 KC 求和 V(kc)=w1·log(Acc+ε)+w2·log(Freq+ε)，保留 > μ−σ。
- 设置：Student Qwen1.5-7B-Chat、Llama3-8B-Instruct；LoRA r=8，1 epoch。ID：GSM8k/MBPP/GAOKAO；OOD：GSM8k-PLUS/HumanEval/GAOKAO-Updates。基线：Prompt、IFT、LEC(Ying 2024)、AugGPT、LLM2LLM、MUSTARD，数据量统一为数学 2k、代码 0.5k、考试 0.5k。
- 结果（Table 1 已核）：Qwen1.5-7B 平均 44.94→51.56，GSM8k 54.00→64.54；Llama3-8B GSM8k 62.02→73.14，平均 45.74→51.15。Llama3 的 GAOKAO 41.20→41.40 几乎不变。
- 筛选实验 Table 2：与 Random、CBS、Coreset、Perplexity、AlpaGasus 等在 0.1k-1.6k 多个规模下比较；作者称 CDSscore 在所有场景都优于 Random（平均 +2.65%/+3.28%）。
- 消融 Table 3（Qwen1.5-7B）：Global 46.85、Fine-grained 47.13、两者 48.33、再加 Rewrite+Fusion 50.49（vanilla 44.94）。单策略样本量 300/300、双策略 600（代码），样本量与策略组合混在一起。
- 缺：没有"非弱 KC / 随机 KC 生成同量数据"的对照；没有报告训练后各弱 KC 在留出集上的分 KC 增益（全文检索未见）——"诊断是否选对了 KC"未被直接检验，证据不足。作者自认 KC 标注有"显著随机性和主观性"。
- 标题问题已解决：PDF 首页标题即"CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive Diagnosis Theory"，Anthology 列表标题较短。

### DataEnvGym（P0）
- 三种环境：Open-Ended（状态=逐题预测与对错列表）、Skill-List（LLM 为每题写所需技能再归并成互斥类别，状态=分技能表现）、Skill-Tree（技能-子技能森林，动作只有 explore/exploit 和预算分配）。
- 验证：With State vs No State（No State 把错误列表换成随机训练样本；Skill-Tree 随机选动作）。Table 2：GQA Open-Ended With 47.90 vs No 43.48，MATH 23.44 vs 19.78，LiveCodeBench 18.91 vs 16.50；Skill-Tree GQA With 49.76 vs No 49.53（几乎无差）。Oracle vs 推断技能（Table 5）：GQA 人工技能 53.02 vs 推断 48.18；MATH 用测试集推断技能当 oracle 19.52 vs 18.25。附录 E：少数据多 epoch 对照，排除"只是多训练"。Fig 4：分技能增益与难度/频率的关系（中等难度、高频技能增益大）。
- 多模态：GQA/NaturalBench 用 GPT-4o 写图像描述 + SDXL-Turbo 生成图，Student PaliGemma-3B。
- No State 与 With State 是否同数据量：正文未明确，未核实。

### Self-Error-Instruct（P0）
- 流程：Student 在 GSM8K/MATH 训练集上跑，取错题；GPT-4o 为每个错题写 error keyphrase；GPT-4o 把 keyphrase 聚成 error type，人工合并重复类别、剔除"No Error/Correct Process"类（这一类来自答案抽取误判）；每个 error type 取若干错题作 ICL 示例生成同类新题；用"作为 one-shot 示例能修复多少验证错题且不破坏对题"打分选数据；迭代 3 轮。
- 对照：同量 1,500 条下比 Self-Instruct（随机示例）、LLMs-as-Instructors、LLM2LLM（单错题外推）、Rand（按 error type 比例随机抽）、LESS；作者称 Rand 也胜过单错题外推方法，说明"按 error type 聚合"本身有用。ROUGE-L>0.7 去污染。Table 4：训练集错题修复率随迭代上升（训练集内，不是留出）。
- 局限：error type 由 GPT-4o 读 Student 推理链得出，本项目 Student 无推理链。

### LLMs-as-Instructors（P1）
- LE：Instructor（GPT-4-preview）只看错题+错误回答，直接生成针对性题；LEC：再配上 BERT 嵌入最近的 k 个对题做对比分析。诊断不显式输出（prompt 要求"分析错误并生成练习题"），中间诊断不单独评估。
- 对照：Fine-tuning（原训练集）、AugGPT（随机种子、不看错误、不过滤）；每轮 9,000 条。基线同量未明确写出。5 节用 ROUGE-L 查生成数据与测试集的相似度。

### AutoDetect（P1）
- Examiner 建任务 taxonomy（类别→知识点），Questioner 按知识点出题并迭代加难，Assessor 分析低分回答提出新弱点并回写 taxonomy。弱点单位 = taxonomy 知识点 + 评分≤3 的具体题。
- 验证：ISR、人工评估（150 条，问题合理性、与 GPT-4 判分一致 88.7%、参考答案正确率 >87%）；用检测题+GPT-4 参考答案微调；与 Self-Instruct/OPRO/PAIR 比较（同训练设置）；用 GPT-3.5-turbo 的弱点数据训 Llama2-7B vs 用 Llama2-7B 自己的弱点数据（Fig 4，自身弱点数据更好）——这是"诊断对象特异性"的对照；附录 I 分类别 ISR 训练前后变化。

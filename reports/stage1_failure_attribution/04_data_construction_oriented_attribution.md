# 04 面向训练数据构造的错误归因

范围：从"Student 错在哪里"到"该造什么训练数据"的归因方法，以及这些工作如何证明诊断有用。不涉及检索和 QA 生成流水线设计。逐篇元数据和阅读深度见 `_work/lit_D.md`。已在前次调研覆盖的 EvalTree、GoalEx、LLooM、Domino、Skill-it、Stan et al. 只引用，不重复。

## 1. 方法类别总表

| 论文 | 类别 | 归因输出 | 粒度 | 阅读深度 |
|---|---|---|---|---|
| CDS（Findings ACL 2025） | T + D + V | 弱知识成分（KC）列表；逐题诊断文本 + 弱 KC | 预定义 KC 集合（数学约 60 个，如 "Ratio and Proportion"） | 全文 |
| DataEnvGym（ICLR 2025） | T + D + V | 逐题错误列表 / 分技能表现 / 技能-子技能树 | 技能类别，可下钻到子技能 | 全文 |
| Self-Error-Instruct（arXiv） | T + D + I + V | 错误关键短语 → 聚类后的 error type | 跨题的错误类型 | 全文 |
| LLMs-as-Instructors（arXiv） | T + V | 无显式输出，诊断隐含在生成 prompt 中 | 单题（LE）或错题 + 相似对题（LEC） | 全文 |
| AutoDetect（Findings EMNLP 2024） | T + I + V | taxonomy 知识点 + 触发失败的具体题 | 类别 → 知识点 | 部分正文 |
| EvalTree（COLM 2025，已覆盖） | T + D + V | 自然语言能力描述树上的低分节点 | 任意层级 | 前次全文 |

【根据论文推断】这些工作都没有用到 M 类（内部模型信息）。I 类只有两处：SEI 用"新数据作 one-shot 示例能否修复 Student 错题"做筛选，AutoDetect 按弱点出新题主动探测 Student。其余诊断都由 Teacher 读题和错误回答事后给出。

## 2. 核心论文卡片

### 2.1 CDS
1. **基本信息**：Haokun Zhao, Jinyi Han, Jiaqing Liang, Yanghua Xiao, Xiaojun Meng, Jiansheng Wei，2025，Findings of ACL 2025（Anthology 2025.findings-acl.439，已核验）。PDF 首页标题是 "CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive Diagnosis Theory"，与用户引用一致，前次报告中的标题不一致问题已经解决。代码只有匿名仓库，未打开。阅读深度：全文。
2. **研究问题**：二值对错信息太粗，无法指导数据合成。
3. **归因流程**【论文明确说明】：先由 Qwen2-72B 自由标注 KC，汇总精炼成集合 K，再限定在 K 内重新标注，得到 Q-KC 矩阵。Global 策略按 DINA 假设算各 KC 的准确率 Acc 和频率 Freq，低于阈值的 KC 判为弱项。生成时只给 KC 名称、不给原题，作者称给原题会导致模型改写原题。Fine-grained 策略让 Teacher 读 Student 的错误解答，输出诊断文本和弱 KC，再连同原题一起放进生成 prompt。之后做 KC 约束改写和多 KC 融合，用 CDSscore（对低 Acc、低 Freq 的 KC 加权）筛选数据。
4. **输入与权限**：题目、参考答案、Student 的完整回答，只需黑盒访问。
5. **输出形式**：KC 标签集合。这是一个封闭词表，每个 KC 是名词短语，不带纳入标准。
6. **可信度验证**【已有实验支持】：(a) 同数据量下与 6 个基线比较（数学 2k、代码 0.5k、考试 0.5k），基线包括 LLM2LLM 和 LEC。Qwen1.5-7B 平均分 44.94→51.56，最强基线为 47.28。(b) 筛选实验在 0.1k–1.6k 多个规模下与 Random、Perplexity 等比较。(c) 消融（Table 3）：Global 46.85、Fine-grained 47.13、两者合用 48.33，再加增强后 50.49。但单策略和双策略的样本量不同（如代码任务 300 对 600），比较存在混杂。(d) 另设 ID 和 OOD 测试集。**缺什么**：没有"随机 KC / 非弱 KC 生成同量数据"的对照，也没有报告分 KC 的留出增益。因此"选中的 KC 确实是弱点"没有被直接检验，证据不足。作者在局限部分承认 KC 标注有"显著随机性和主观性"。
7. **多模态**：不支持，只做了文本任务。
8. **能否指导数据构造**：能，KC 直接就是生成条件。
9. **借鉴与局限**：可借鉴三点。一是 Q×KC 二部结构；二是生成时不带原题，避免近似复写；三是筛选时按弱 KC 加权。局限是 DINA 假设"答错 = 所有关联 KC 都没掌握"。本项目 790 题中只有 318 题是 student_error_candidate，其余错题会把不相关的成分拉低。

### 2.2 DataEnvGym
1. **基本信息**：Zaid Khan, Elias Stengel-Eskin, Jaemin Cho, Mohit Bansal，2024，ICLR 2025 Spotlight（见 arXiv Comments）。代码 github.com/codezakh/dataenvgym，未打开。阅读深度：全文。
2. **研究问题**：把"看弱点 → 造数据 → 训练 → 再评测"做成可替换模块的环境，比较不同的状态表示（即诊断形式）。
3. **流程**：Skill discovery 先让 LLM 为每题写出所需的高层技能，再把技能归并为互斥类别；Skill-Tree 环境还会继续生成子技能。Teacher 策略（GPT-4o）读取状态后给出数据计划，由生成引擎执行。
4. **权限**：黑盒，需要能训练 Student。
5. **输出形式**：分三档，依次为逐题错误列表、技能名 + 分技能准确率、技能树 + 每个子技能的数据预算。
6. **验证**【已有实验支持】：(a) With State 对 No State，No State 把错误列表换成随机训练样本。GQA 上 47.90 对 43.48，MATH 上 23.44 对 19.78，LiveCodeBench 上 18.91 对 16.50；但 Skill-Tree 在 GQA 上是 49.76 对 49.53，几乎没有差别。(b) 对比 oracle 技能和推断技能：GQA 用人工技能得 53.02，用推断技能得 48.18。这说明技能划分质量会直接影响下游效果。(c) 附录 E 用"少数据、多 epoch"做对照，结果排除了"只是训练得更久"的解释。(d) 分技能增益与难度、频率的关系：中等难度技能增益最大，罕见技能增益小。两组是否同数据量，正文没有写明，未核实。
7. **多模态**：支持图像任务（GQA、NaturalBench），图像由 GPT-4o 写描述、再用 SDXL-Turbo 生成，不涉及视频。
8. **能否指导数据构造**：能，这正是论文的目标。
9. **借鉴与局限**：No-State 对照和 oracle 对照可以直接照搬。局限：结构化程度更高的环境（Skill-List）在 MATH 上反而比 Open-Ended 差（19.48 对 23.44）。【论文明确说明】作者认为技能约束可能限制了 Teacher。

### 2.3 Self-Error-Instruct（SEI）
1. **基本信息**：Erxin Yu, Jing Li, Ming Liao, Qi Zhu 等，2025，arXiv 2505.22591。Semantic Scholar 标为 ACL，但未在 Anthology 核实，按"arXiv 预印本（未核实录用）"处理。代码 github.com/ErxinYu/SEI，未打开。阅读深度：全文。
2. **研究问题**：已有方法从单个错题外推生成数据，学不到跨题的共同模式。
3. **流程**：GPT-4o 为每个错题写错误关键短语，再把短语聚成 error type。人工做两件事：合并重复类别，剔除"No Error"类（这一类来自答案抽取误判）。之后每个 error type 取若干错题作 ICL 示例，生成同类新题。筛选时把候选数据当作 one-shot 示例，看它能修复多少验证错题、同时不弄坏原本答对的题，按此打分。整个过程迭代 3 轮。
4. **权限**：黑盒，但需要 Student 输出推理链。
5. **输出形式**：带名字的错误类型，例如"Time and Duration Calculation Errors"，加上属于该类型的错题集合。
6. **验证**【已有实验支持】：同为 1,500 条数据，与 Self-Instruct、LLM2LLM、LLMs-as-Instructors、LESS 和 Rand 比较。作者称 Rand（按 error type 比例随机抽取）也优于单错题外推方法，并把这归因于按类型聚合。另外用 ROUGE-L>0.7 去除与训练集和测试集相似的样本，设 4 个 OOD 数学集，并报告训练集错题修复率随迭代上升。**缺什么**：没有"打乱 error type 归属"之类的对照，error type 本身是否正确只经过人工去重，没有单独检验。
7. **多模态**：不支持。
8. **能否指导数据构造**：能。
9. **借鉴与局限**：one-shot 修复检验在 Student 侧运行，是唯一不依赖 Teacher 自述的筛选信号，可以迁移。人工剔除"No Error"类，与本项目剔除 GT 歧义题是同一类操作。局限：错误关键短语来自 Student 的推理链，本项目 Student 只输出选项字母。

### 2.4 LLMs-as-Instructors
1. **基本信息**：Jiahao Ying, Mingbao Lin, Yixin Cao 等，2024，arXiv 2407.00497。Semantic Scholar 标为 EMNLP，未核实是主会还是 Findings，按"arXiv 预印本（未核实录用）"处理。未找到代码。阅读深度：全文。
2. **流程**：LE 让 Instructor（GPT-4-preview）只看错题和错误回答，直接生成练习题。LEC 再加入 BERT 嵌入空间中最近的 k 个答对的题，做对比分析。
3. **输出形式**：诊断不单独输出，只存在于生成 prompt 中。
4. **验证**【已有实验支持】：对照组为原训练集微调和 AugGPT（随机种子、不看错误），每轮 9,000 条。另设 ID 和 OOD 测试集，用 ROUGE-L 检查生成数据与测试集的相似度，并统计迭代中的学会率和遗忘率。【根据论文推断】这些对照只能说明"看错误"有用，无法说明 Instructor 的分析是否正确。
5. **借鉴**：LEC 的对比分析（错题对照相似的对题）适合用来区分任务类别和失败机制。

### 2.5 AutoDetect（部分正文）
Jiale Cheng 等，2024，Findings of EMNLP 2024（见 arXiv Comments）。Examiner 建立"类别 → 知识点"taxonomy，Questioner 按知识点出题并逐步加难，Assessor 分析低分回答，提出新弱点并写回 taxonomy。【已有实验支持】验证分几部分：识别成功率（ISR）；150 条人工评估，与 GPT-4 判分的一致率为 88.7%；同训练设置下与 Self-Instruct、OPRO、PAIR 比较；附录 I 的分类别 ISR 训练前后对比。另一项是 Fig 4：用 GPT-3.5 的弱点数据训练 Llama2-7B，效果不如用 Llama2-7B 自己的弱点数据，说明诊断要针对具体对象。具体数字未逐表核对。

## 3. 验证设计汇总

| 设计 | 用到的论文 | 检验内容 | 能否证明诊断正确 |
|---|---|---|---|
| 同数据量 vs 不看错误的生成（AugGPT / Self-Instruct / No State） | CDS, SEI, LaI, AutoDetect, DataEnvGym | 看错误是否比不看有用 | 否，只证明条件有用 |
| 同数据量 vs 单错题外推（LLM2LLM / LE） | CDS, SEI | 跨题聚合是否优于逐题 | 部分 |
| Oracle 诊断 vs 推断诊断 | DataEnvGym | 诊断质量对下游效果的影响 | 是（上界参照） |
| 换成别的模型的弱点数据 | AutoDetect | 诊断是否针对该 Student | 部分 |
| 少数据多 epoch | DataEnvGym | 排除"训练更久" | 否，属于混杂控制 |
| 分技能 / 分类别增益 | DataEnvGym Fig 4, AutoDetect 附录 I | 增益是否落在诊断出的区域 | 部分（无非目标区对照） |
| ID + OOD 测试与 ROUGE 去污染 | CDS, SEI, LaI | 是否泛化、是否泄漏 | 否 |
| Student 侧 one-shot 修复 | SEI | 数据能否改变 Student 行为 | 部分（只用于筛选） |
| 随机或非弱项、同量的对照 | 无 | 选中的弱点是否就是该补的 | 证据不足 |
| 诊断描述预测新失败 | AutoDetect（ISR 间接） | 描述是否能预测留出失败 | 部分 |

【根据论文推断】在已读的五篇里，没有一篇同时报告以下三项：目标弱项的留出增益、非目标区域的增益、同量随机弱项对照。因此"诊断正确"和"多给了合成数据"这两个解释仍然没有被分开。

## 4. 归因输出需满足的要求（清单）

要能驱动数据构造，一条归因输出至少应满足以下各项：

- [ ] **可迁移描述**：用与具体题目内容无关的语言写成，例如"表面诚恳但实为玩笑时，按字面理解"，不写"第 37 题里那个男人"。依据：CDS 的"不带原题"做法和 EvalTree 的能力描述。
- [ ] **纳入 / 排除标准**：写明什么样的题算、什么样的题不算，让第三方可以回判。依据：LLooM、GoalEx。
- [ ] **证据链接**：列出支撑这条归因的 bad case ID，并标出哪些已经排除了 GT 歧义或 benchmark 缺陷。SEI 的人工剔除"No Error"类做的就是这一步。
- [ ] **与任务类别区分**：说明是"不会某技能"，还是"在某条件下用了捷径"。LEC 的对比做法（错题对照相似的对题）可以支持这种区分。
- [ ] **Student 侧证据等级**：只有 Teacher 自述的记 T；做过输入干预或模态消融的记 I。
- [ ] **可证伪预测**：按这条描述新造或检索的题，Student 应当以高于基线的比例答错。可参照 AutoDetect 的 ISR，在训练之前就能检验。
- [ ] **覆盖量与预算**：给出支撑样本数和建议的数据量占比，对应 DataEnvGym 的子技能预算。
- [ ] **验证锚点**：预先指定留出的目标题集和非目标对照题集。

## 5. 【针对当前项目的建议】

1. 训练前先检验归因能否预测失败：对每条机制描述，按纳入标准找或造 20–30 道新题，比较 Student 在这些题和对照题上的错误率。如果错误率没有差异，这条机制不进入数据构造。这一步只需推理，不需要训练。
2. 训练实验至少设四组，数据量相同：目标机制数据、随机机制或 Teacher 粗类别数据、不看错误的通用社会推理数据、原模型。报告目标留出集和非目标集两组指标。
3. 把 318 题以外的错题从 DINA 式统计中剔除，否则成分准确率会被 benchmark 缺陷拉低。
4. 借用 CDS 的"不带原题生成"，用来缓解 MuMA-ToM 已出现的近乎同义反复的 QA 问题。这是否有效需要实验确认。
5. Student 没有推理链，SEI 的关键短语和 CDS 的 fine-grained 诊断无法直接照搬。可用 Student 侧的模态消融和选项扰动结果代替推理链，作为诊断输入。

## 6. 【尚未验证的研究假设】

- H1：用机制级描述（失败条件 + 纳入标准）生成的数据，在同等数据量下比 Teacher 粗类别（option_shortcut / social_reasoning / audio）生成的数据，在目标留出集上增益更大。
- H2：能预测新失败的机制描述（第 5 节第 1 条检验通过的），训练增益高于检验不通过的描述。
- H3：对 option_shortcut 类，构造"选项改写、干扰项去偏"的对照数据，比构造新的社会情境数据更有效。
- H4：DataEnvGym 观察到增益集中在中等难度。迁移到本项目，表现为 Student 错误率中等的机制增益最大，错误率接近 100% 的机制增益很小。

直接证据：上表所列文本任务和图像任务的实验。间接借鉴：以上所有结论迁移到音视频社会推理，都没有直接证据。

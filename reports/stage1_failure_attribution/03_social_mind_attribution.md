# 03 社会心智推理的能力诊断与错误归因（Task C）

范围：ToM、社会推理、意图理解中的诊断维度、受控变体和捷径分析，重点看能否用于 Qwen3-Omni Student 在 IntentBench（SocialIQ 来源）真实视频上的细粒度归因。MuMA-ToM、IntentBench 本身的构造已在 `benchmark_reference_v1.md` 和 `muma_tom_qa_construction_analysis.md` 中覆盖，这里只讨论诊断方法。检索限制：arXiv API 与 Semantic Scholar 返回 429，WebSearch 无结果，改用 arXiv 站内搜索和 HTML 全文。逐篇条目见 `_work/lit_C.md`。

## 1. 结论先行

- 直接针对 Social-IQ 类真实视频做"错误原因"归因的工作很少。本轮找到的直接证据只有三类：答案选项偏差检测（DeSIQ）、结构化模态扰动（SCEval，样本含 Social-IQ，且评测了 Qwen3-Omni-30B）、人写推理链对照（Social Genome，Social-IQ 2.0 子集）。三者都只能给出"依赖了哪类输入/证据"，给不出"缺了哪种心智能力"。
- ToM 能力分类（FANToM 的信息可达性、ToMBench 的 31 项能力、EgoToM 的 goal/belief/action）大多依赖可控的生成过程：作者知道谁看到了什么。真实 SocialIQ 视频没有这层真值，信念和知识维度基本无法逐题核实。
- 可直接迁移的是**设计手法**，不是分类表本身：答案-only 探测、同一推断换多种问法检查一致性、无上下文筛题、保持答案不变只破坏某通道。这些都只需要黑盒作答，适合本项目"只输出选项字母"的 Student。

## 2. 方法类别表

| 论文 | D 描述分类 | T Teacher 解释 | I 行为干预 | M 内部信息 | V 训练验证 | 证据类型 |
|---|---|---|---|---|---|---|
| DeSIQ (EMNLP 2023) | | | ✓ 选项替换、去问题/去上下文 | | 部分：在去偏数据上重训小模型 | 直接（Social-IQ 1.0/2.0） |
| SCEval (Findings EMNLP 2026) | ✓ 按模态/算子汇总 | | ✓ 结构破坏、去模态、Q+Opt | | | 直接（含 100 条 Social-IQ） |
| Social Genome (预印本) | ✓ 推理步按视觉/言语/声音/外部知识标注 | 用人写链作参照，非 Teacher | | | 仅 ICL few-shot | 直接（Social-IQ 2.0 子集） |
| FANToM (EMNLP 2023) | ✓ 错误类型（含入/漏掉角色） | | ✓ 同一推断多题型 | | 有微调对照，未验证归因 | 间接（文本对话） |
| EgoToM (预印本) | ✓ goal/belief/action | | ✓ 上下文长度、无上下文筛题 | | | 间接偏直接（真实第一人称视频，非多人社交） |
| Clever Hans (EACL 2024)、Ullman 2023 | | | ✓ 对抗/微小改写 | | | 间接（文本） |

没有找到在社会心智任务上做 M 类（内部表征）错误归因的论文；VisionToM (CVPR 2026) 用干预向量调注意力，属于改进方法，只读了摘要，不作为证据。

## 3. 核心论文卡片

### 3.1 DeSIQ（阅读深度：全文）
1. Guo, Li, Haffari. DeSIQ: Towards an Unbiased, Challenging Benchmark for Social Intelligence Understanding. 2023. EMNLP 2023 main（Anthology 2023.emnlp-main.191 已核实）。https://arxiv.org/abs/2310.18359 。正文未见代码链接。
2. 研究问题：Social-IQ 是否能在不看视频、不看问题时被答对。
3. 方法：六种探测。NCAQ 只给选项；MPM 换更强模型；RIWI/RIWA/RAWI/RAWA 用其他题的错误项或正确项替换本题的错误项或正确项。【论文明确说明】RIWA 是用其他题的正确项替换本题错误项，RAWA 是用其他题的正确项替换本题正确项；RIWI/RAWI 的定义在 HTML 中符号丢失，按命名推断为对应的"用错误项替换"【根据论文推断】。
4. 输入与权限：需要能在选项上训练或微调的模型（T5-small、LSTM），v1 只用官方提取的特征。黑盒零样本也可做 NCAQ，但论文的关键结果来自微调。
5. 结果形式：数据集级准确率，不到逐题。
6. 可信度：【已有实验支持】T5-small 只看选项在 Social-IQ 1.0 A4 达 100%，在 Social-IQ 2.0 A4 为 63.35%；RAWA（正确项换成别题的正确项）后仍近 100%，说明模型识别的是"像正确答案的文风"。去偏版 DeSIQ-2.0 把 T5-small 的只看选项准确率降到 28.07%。
7. 多模态：去偏后加入音频或视频能提升成绩，最好的 A4 结果来自加入音频的设置【论文明确说明】。
8. 训练数据：给出了构造原则：干扰项取自其他题的正确答案，消除"正确项文风"线索。
9. 借鉴与局限：IntentBench 的 SocialIQ 部分来自 Social-IQ 2.0 并经作者筛选和改选项，残余选项偏差有多大证据不足。Teacher 归出的 117 条 option_shortcut 可直接用 NCAQ 和 RAWA 式变体在 Student 上检验。局限：数据集级结论，不能说明某一道错题是捷径导致的。

### 3.2 SCEval / Modality Fault Lines（阅读深度：部分正文）
1. Kang 等. Modality Fault Lines: Structural Corruptions Reveal Fragile Omni-Modal Reasoning. 2026. Findings of EMNLP 2026（arXiv Comments，Anthology 未核）。https://arxiv.org/abs/2608.29278 。称随基准发布标注清单，未找到仓库。
2. 研究问题：omni 模型在某通道仍在但内部证据被破坏时是否稳定。
3. 方法：14 个结构算子（文本 4、视觉 7、音频 3），保持问题、选项、金标不变；单、双、三模态组合；每个随机算子 3 个变体取均值；同时报告去模态、Q+Opt、Text-only、VA-only 对照，以及"误导模态效应"（破坏后的通道比删掉更有害）。
4. 输入与权限：黑盒，只需选项输出。
5. 结果形式：模型×算子×强度的准确率矩阵，配对 bootstrap 与 McNemar 检验。
6. 可信度：第三方人工核验每条样本的单一可辩护答案、三模态可答性，并逐条核验音视频破坏后的可解释性；最终 273 条（Social-IQ 100 条）。
7. 多模态：是，评测了 Qwen3-Omni-30B。【已有实验支持】表 2 中其 clean 准确率为 71.20；表 9 中去文本、去视觉、去音频分别为 56.85、57.96、67.25，Q+Opt 为 33.22（列对齐取自去标签后的 HTML，需对 PDF 复核）。全体模型上，破坏后的视觉和音频比直接删掉更误导，破坏后的文本比删掉文本好【论文明确说明】。
8. 训练数据：不直接涉及。
9. 借鉴与局限：给出了一套可照搬的 Student 侧模态干预协议和统计检验，正好补上项目缺失的 Student 侧模态消融。局限：只回答"依赖哪个通道"，不区分心智维度；作者在局限中明确说这是行为层诊断，不做表征层因果解释。

### 3.3 Social Genome（阅读深度：部分正文）
1. Mathur, Qian, Liang, Morency. Social Genome: Grounded Social Reasoning Abilities of Multimodal Models. 2025. arXiv 预印本（未核实录用，Comments 写 Under Review）。https://arxiv.org/abs/2502.15109 。项目页未打开。
2. 研究问题：模型的社会推理链是否引用了人会用的视觉、言语、声音线索和外部知识。
3. 方法：在 Social-IQ 2.0 的 272 个视频、1486 道题上收集人写推理链，共 5777 步，每步标注模态和是否用外部知识，专家复核。指标包括答案准确率、与人类链的语义相似、模态序列编辑距离、情绪重合、各模态步数。
4. 输入与权限：需要模型输出推理文本；本项目 Student 目前只输出字母，需要另行提示。
5. 结果形式：逐题的证据步，带模态标签。
6. 可信度：【已有实验支持】人类准确率 85.3%；最好的 Gemini-1.5-Flash 74.4%。44% 的步引用视觉，27% 言语，17% 声音，51% 引用外部知识。人工评估 48 条样本，模态标签正确率 98%。
7. 多模态：是。【论文明确说明】不处理音频的模型仍会从画面"推断"出声音证据（例如语气沮丧），声音步明显少于人类。
8. 训练数据：仅试了 few-shot ICL，外部知识引用随示例增多而增加，未做训练验证。
9. 借鉴与局限：这是本轮唯一在 SocialIQ 真实视频上逐题标注"用了什么证据"的资源，可用作 Teacher 归因的外部参照（核对 Teacher 说的"音频线索"是否与人写链一致）。局限：作者自己在局限中引用 Turpin 2023，承认语言化推理未必反映真实决策过程；用相似度指标比较推理链不等于找到错误原因。与本项目 IntentBench 题目是否重叠未核对。

### 3.4 FANToM（阅读深度：部分正文）
1. Kim, Sclar, Zhou, Le Bras, Kim, Choi, Sap. FANToM. 2023. EMNLP 2023 main（Anthology 2023.emnlp-main.890 已核实）。https://arxiv.org/abs/2310.15421 。https://hyunw.kim/fantom 未打开。
2. 研究问题：多人对话中有人缺席时，模型能否跟踪各人的信念。
3. 方法：同一条"谁不知道某信息"的事实，转写成信念选择题、信念自由回答、可答性列表、可答性是非、信息获取列表、信息获取是非；要求全部答对才算具备该推断。
4. 输入与权限：黑盒。
5. 结果形式：题型级准确率、逐角色一致性、错误类型。
6. 可信度：【已有实验支持】模型在信念选择题上明显好于作为其前提的列表题，"全题型一致"指标大幅下降，作者称之为 illusory ToM。列表题的主要错误是把不知情的角色列进来；加 CoT 后这一错误减少，但漏掉知情角色的错误增加。
7. 多模态：否，文本对话。
8. 训练数据：有微调对照，仍远低于人类。
9. 借鉴与局限：一个推断、多种问法、要求一致，这一手法可以移植到真实视频（例如对同一段先问"谁在场"、再问"X 是否知道"）。局限：信息可达性的真值来自生成剧本；真实视频中"缺席"只能靠画面中是否出现来近似，镜头外的人是否听到无法核实。

### 3.5 EgoToM（阅读深度：部分正文）
1. Li, Veerabadran, Iuzzolino, Roads, Celikyilmaz, Ridgeway. EgoToM. 2025. arXiv 预印本（未核实录用）。https://arxiv.org/abs/2503.22152 。https://github.com/facebookresearch/EgoToM 未打开。
2. 研究问题：从 Ego4D 第一人称视频推断佩戴者的目标、信念和下一步动作。
3. 方法：用未来的人工 narration 推出正确的 goal/belief/action，用查询时刻之前的 narration 生成反事实干扰项；用 GPT-4-Turbo 和 Llama3.1-405b 在无上下文下各答三次打乱选项的版本，三次全对就删题；再人工检查。评测时改变上下文长度和形式（末帧、视频、narration 文本）。
4. 输入与权限：黑盒。
5. 结果形式：三类推断的准确率、人机选择一致性和类间错误一致性（推广自 Geirhos 2020 的 error consistency）。
6. 可信度：【已有实验支持】goal 接近人类，belief 和 action 明显低于人类；人类 5 秒到 30 秒上下文几乎没有提升（作者提示人类样本小）。共 351 goal、334 belief、354 action 题。
7. 多模态：是，真实视频，但是单人第一人称日常活动，不是多人社交。
8. 训练数据：无。
9. 借鉴与局限："无上下文多次打乱选项筛题"和"错误一致性"可直接用于本项目区分选项捷径和真实错误。局限：belief 真值实为"由后续行为反推"，与 MuMA-ToM 合成时遇到的问题相同：看到后续动作不等于证明了信念。

### 核验级（只读摘要或引言）
Shapira 等 Clever Hans（EACL 2024）和 Ullman 2023 显示文本 ToM 成功对微小改写敏感，提示"平均准确率不能代表能力"，属间接借鉴。ToMBench（ACL 2024）有 8 任务 31 能力的分类，MMToM-QA（ACL 2024）按信念/目标分类型，均为文本或合成场景。MeetingToM（2026 预印本）面向真实多人会议的伪共识，只读摘要，可作为后续"关系/群体"维度的候选。OpenToM、Hi-ToM、ATOMS、BDIQA、IntentBench 官方错误分析：本轮未读，证据不足。

## 4. 社会心智维度映射

| 维度 | 诊断该维度的论文 | 真实 SocialIQ 视频能否核实 | 可测试的干预 |
|---|---|---|---|
| 意图 / 目标 | EgoToM（goal）、MMToM-QA、ToMBench | 部分：后续言行可作证据，但只能支持"最合理解释"，无真值 | 截断到查询时刻前后对比；用 RAWA 式干扰项排除文风捷径 |
| 信念 | FANToM、EgoToM（belief）、Hi-ToM/BigToM（未读） | 基本不能：内心信念无记录，只能从言语中明示的部分核实 | 只对话语中明说的信念出题；同一推断多问法一致性检查 |
| 知识 / 信息可达性 | FANToM（InfoAccess、Answerability） | 弱：可核"是否在画面中出现、是否被直接告知"，镜头外是否听见不可核 | 先问在场者再问知情者，检查前提题与目标题是否一致 |
| 情绪 | Social Genome（EmotionMetric、声音步）、IntentBench EMER | 较好：表情、语调可观察，但标注主观 | 去音频、静音片段、音频结构破坏（SCEval 算子） |
| 关系 | 本轮无深读论文（PIVOTSBench、MeetingToM 仅标题/摘要） | 部分：称呼、互动方式可见；亲疏判断常需外部知识 | 证据不足 |
| 心智状态变化 | FANToM（缺席前后）、EgoToM（时间上下文） | 部分：可定位变化前后的言行，变化本身仍是推断 | 截取变化前/后片段分别作答，看答案是否随片段切换 |
| 非字面 / 语用（玩笑、反讽、假装） | 本轮无直接论文；Social Genome 的声音步与外部知识步相关 | 部分：语调、笑声可观察，"是否玩笑"仍依赖解释 | 去音频或只保留转写，比较 Student 是否只按字面作答 |

## 5. 回答关键问题

能否用现有分类和受控变体，对多模态 Student 在真实 SocialIQ 视频上做细粒度归因？

- **能做的是输入依赖归因**：选项捷径（DeSIQ 的 NCAQ、RAWA）、模态依赖（SCEval 的去模态和结构破坏）、证据引用缺口（Social Genome 的模态步）。这些在真实视频上可执行，且只需黑盒作答。【根据论文推断】
- **心智维度归因只能部分做**：情绪和语用的线索可观察，可以用模态干预间接检验；信念和信息可达性的真值只存在于合成或剧本生成的数据中（FANToM、MuMA-ToM、EgoToM 的 narration 推导），真实视频只能核实"明示"的部分。
- 因此一道错题的标签更适合写成"在 X 干预下答案改变/不变"，而不是"Student 缺乏信念推理"。后者需要可控真值，真实视频提供不了。

## 【针对当前项目的建议】

1. 先在 790 条错题和同量正确题上跑 Student 侧的三组黑盒对照：只给选项、问题+选项、问题+选项+转写（无音视频）。按 DeSIQ 和 EgoToM 的做法每组打乱选项 3 次。用这组结果检验 Teacher 的 117 条 option_shortcut，而不是直接采信。
2. 对 Teacher 归为 audio 的 66/193 条，照 SCEval 做去音频、静音片段、音频失真三种变体，并加正确题作对照，统计答案翻转率。
3. 对 K=5 中"真诚表面 vs 玩笑"这一机制，构造同一片段的两种问法（字面态度 / 是否在开玩笑），按 FANToM 的一致性要求打分。
4. 维度标签只用于情绪、语用、意图三类；信念和知识类错题默认标为"不可核实"，除非话语中明示。
5. 核对 Social Genome 的 1486 题与 IntentBench SocialIQ 题是否重叠；若重叠，可用人写证据步检查 Teacher 解释。

## 【尚未验证的研究假设】

- IntentBench 的 SocialIQ 子集仍存在可被 Student 利用的选项文风偏差。DeSIQ 只测了 Social-IQ 2.0 原版，IntentBench 改过选项，偏差大小未知。
- Teacher text-only 与带视频几乎同分（410 vs 409）这一现象，在 Student 侧也成立。尚无 Student 侧数据。
- Student 在"玩笑/非字面"题上的错误主要来自音频利用不足，而非语用推理本身。可用建议 2、3 检验。
- 从 Social Genome 式证据步构造训练数据能提升 Student 在 SocialIQ 上的准确率。论文只做了 ICL，没有训练验证。

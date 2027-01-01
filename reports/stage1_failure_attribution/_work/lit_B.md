# Task B 文献笔记：VLM / 视频 LLM / 音视频 omni 模型的错误诊断（核验日期 2026-11-27）

检索方式：arXiv API（3 轮，第 3 轮因 API 返回空结果中断）、arXiv abs 页（Comments 字段）、arXiv HTML 全文（去标签后 grep 方法/实验/消融段）、GitHub API（仅确认仓库存在与描述，未读代码）。OpenReview 返回 403 challenge，无法核对录用。已覆盖论文（Daily-Omni、Deep Video Discovery、Video-RAG 等）未重做。

## 论文一览（title | authors | year | verified venue | link | code | 阅读深度）

1. Prism: A Framework for Decoupling and Assessing the Capabilities of VLMs | Yuxuan Qiao, Haodong Duan, Xinyu Fang, Junming Yang, Lin Chen, Songyang Zhang, Jiaqi Wang, Dahua Lin, Kai Chen | 2024 | arXiv 预印本（未核实录用；abs 页无 Comments，README 未见录用信息） | https://arxiv.org/abs/2406.14544 | https://github.com/SparksJoe/Prism（GitHub API 确认存在，未读代码） | 部分正文（2 方法、3.2-3.3 结果与分析、4 消融开头、7 局限）
2. Lost in Time: A New Temporal Benchmark for VideoLLMs (TVBench) | Daniel Cores, Michael Dorkenwald, Manuel Mucientes, Cees G. M. Snoek, Yuki M. Asano | 2024（v3 2025-03-25） | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2410.07752 | 数据 https://huggingface.co/datasets/FunAILab/TVBench（未打开） | 全文（3.1、3.2、4、5.3、6）
3. Do Audio-Visual Large Language Models Really See and Hear? | Ramaneswaran Selvakumar, Kaousheik Jayakumar, S Sakshi, Sreyan Ghosh, Ruohan Gao, Dinesh Manocha | 2026 | CVPR Findings 2026（arXiv Comments 写 "CVPR Findings"，项目页写 "CVPR Findings 2026"） | https://arxiv.org/abs/2604.02605 | https://github.com/ramaneswaran/avllm_interpretability（GitHub API 确认存在，无描述，未读代码） | 全文（4-9 节 + 附录 D 摘读）
4. Fork-Merge Decoding: Enhancing Multimodal Understanding in Audio-Visual Large Language Models | Chaeyoung Jung, Youngjoon Jang, Jongmin Choi, Joon Son Chung | 2025（v2 2025-09-30） | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2505.20873 | 代码：正文未找到官方仓库，证据不足 | 部分正文（1、3、4.1-4.2 Table 1/2、4.4、6 局限）
5. AVHBench: A Cross-Modal Hallucination Benchmark for Audio-Visual Large Language Models | Kim Sung-Bin, Oh Hyun-Bin, JungMok Lee, Arda Senocak, Joon Son Chung, Tae-Hyun Oh | 2024 | ICLR 2025（arXiv Comments） | https://arxiv.org/abs/2410.18325 | https://github.com/kaist-ami/AVHBench（GitHub 描述 "[ICLR'25]"，未读代码） | 部分正文（3.1 任务、4.2 分析 1-4、5 局限）

筛选未列核心：
6. CG-Bench: Clue-grounded Question Answering Benchmark for Long Video Understanding | Guo Chen 等 | 2024 | arXiv 预印本（未核实录用） | https://arxiv.org/abs/2412.12075 | 代码未核验 | 部分正文（3.3.2 可信度评估）
7. MM-SHAP: A Performance-agnostic Metric for Measuring Multimodal Contributions in Vision and Language Models & Tasks | Letitia Parcalabescu, Anette Frank | 2022 | ACL 2023 Main（arXiv Comments） | https://arxiv.org/abs/2212.08158 | 代码链接见摘要，未打开 | 核验级+方法段
8. Are We on the Right Way for Evaluating Large Vision-Language Models? (MMStar) | Lin Chen 等 | 2024 | arXiv 预印本（未核实录用；Comments 仅项目页） | https://arxiv.org/abs/2403.20330 | https://mmstar-benchmark.github.io/ | 核验级（摘要）

---

### 1 Prism
- 问题：VLM 的感知与推理交织，单一准确率无法区分哪一环弱。
- 方法：两阶段。感知阶段由被测 VLM 按指令把图像写成文本；推理阶段固定为 GPT-3.5-turbo-0125，只看文本描述作答。指令两种：Generic（通用描述）和 Query-Specific（通用 + 由推理 LLM 只看题目写出的“需关注什么”增量指令）。固定推理模块与指令后，准确率作为被测 VLM 感知能力的代理。另一方向：比较“端到端 VLM”与“VLM 感知 + 外部 LLM 推理”，粗测 VLM 内部推理是否是瓶颈。评测集选 MMStar（视觉不可省、去泄漏）。
- 关键结果【论文明确说明】：小模型（7B/13B）在 Prism 中多数高于端到端，尤其推理类题，作者解释为小模型被语言模型规模限制；GPT-4o 拆成感知+推理两段（都用 GPT-4o）得 61%，端到端 61.6%，即拆分本身损失很小。Query-specific 指令对部分 VLM-任务组合反而下降。
- 访问权限：黑盒即可（只需模型生成描述）。
- 局限：仅静态图像；描述是否丢失信息无法直接度量；推理模块自身偏差混入。
- 本项目：把 Qwen3-Omni 当感知器，让它“描述所见所闻（语气、表情、动作）”，再交给固定的文本推理器（可用 Qwen3-Omni 自己的文本模式，避免引入更强模型）作答。若此时答对而端到端答错，提示“感知到了但融合/推理/选项映射出错”；若描述阶段即缺关键线索，提示感知侧。社交线索（语调、讽刺）能否被文字承载是主要风险。

### 2 TVBench / Lost in Time
- 问题：现有视频 MCQA 基准能否检验时序理解。
- 方法：对同一模型比较 原视频 / 单随机帧 / 帧打乱 / 帧倒放 / 纯文本 四五种输入；再审查 QA 生成偏差（答案只在正确选项里出现、类别不平衡）和世界知识泄漏。
- 关键结果【论文明确说明】：MVBench 四个“时序”任务上 GPT-4o 单随机帧平均 62.8%，接近其视频 65.8%；帧打乱对视频模型平均只降 2.3%；20 任务上 Gemini 1.5 Pro 和 Tarsier 打乱后仅降 3.8% / 6.4%；Gemini 1.5 Pro 纯文本 20 任务平均 38.2%，比随机 27.3% 高 10.9。MVBench Action Count 中 200 题有 90 题答案是 “3”。TVBench 上单帧与打乱都接近随机，倒放让 Tarsier-7B/34B 低于随机 6.1/4.9。开放式评测中 GPT-3.5 与 Llama3-70B 作评判结果差异大，作者认为不可靠。
- 访问权限：黑盒。
- 局限：是基准级/任务级结论，不给逐题归因；倒放与打乱可能引入分布外输入。
- 本项目：直接可迁移为 Student 侧 打乱/倒放/单帧 三组对照；“正确答案独有词”“答案分布不平衡”两类检查可直接用于 IntentBench 的 option_shortcut 审计。

### 3 Do AVLLMs Really See and Hear?
- 问题：AVLLM 为何音频理解在音画冲突时失效；音频信息在哪一层丢失。
- 方法：任务为音视频描述（“describe what you see and hear”），作者明确不用多选，理由是多选输出可被表层匹配解释。构造反事实样本：AudioCaps 视频换上语义不相容的音轨（按音频/视觉 caption 的 embedding 相似度选不相似对）。分析链：(1) 生成 token 对视频/音频/问题 token 的逐层注意力；(2) logit lens 解码音频 token 中间层表示，用 LLM 判官测“潜在音频理解”；(3) attention knockout 因果中介：逐层阻断生成 token 到音频或视频 token 的注意力；(4) 对比 Qwen2.5-Omni 与其底座 Qwen2.5-VL 的 token 分布。判官为 Qwen3-32B，作者报告与人工评分有较强 Spearman 相关（具体数值 HTML 中丢失，未核实）。
- 关键结果【论文明确说明】：音画冲突时音频理解最多下降 56%；Qwen2.5-Omni 3B 反事实样本上生成描述的音频保真度 23%，而中间层解码的潜在音频理解 61.4%；音频 token 在 0-5 层获 40-50% 注意力，之后接近 0，视频在 15-30 层升至 20-40%；反事实设置下深层阻断视频反而提升音频理解；AVLLM 与底座 LVLM 的 token 分布 KL 仅 0.4。附录 D 在 MiniCPM-o2.6、VideoLLaMA 2.1 上复现相似模式。正文称也验证了 Qwen3-Omni，但我未在已读部分找到 Qwen3-Omni 的具体数字，证据不足。
- 局限（作者自述）：主要是非语音音频事件；只看开源模型。社交视频以语音和语调为主，结论能否迁移未验证。
- 访问权限：需权重 + 注意力掩码修改 + 隐藏状态。
- 本项目：Student 开放权重，可做最小版 knockout：在最后若干层阻断选项 token / 答案位置对视频 token 的注意力，看选项 logit 是否向 GT 移动。这是 M 类方法中唯一与本项目“音频 primary 66 例”直接对应的工作。

### 4 Fork-Merge Decoding
- 问题：AV-LLM 联合处理音视频时偏向一种模态，能否在推理时缓解。
- 方法：fork 阶段把输入复制为“去视频”“去音频”两支（置零），各自过前 L 层（VideoLLaMA2 与 Qwen2.5-Omni 取第 4 层，约总层数 1/7）；merge 阶段按注意力导出的权重 α（用 100 个 AVHBench 随机样本估计，不需标签）合并隐藏状态，继续剩余层。
- 关键结果【论文明确说明】：VideoLLaMA2 最后层最后 token 的注意力偏向视频；FMD 使视频注意力降 14%、音频升 7%。Qwen2.5-Omni 上 AVHBench A→V 80.77→81.30、V→A 71.20→71.77、AV Matching 77.45→78.22、AVQA 86.49→86.61（提升幅度很小）；video-SALMONN AVQA 28.20→40.46。用 VideoLLaMA2 比较：DoLa、VCD、SID 在 AVHBench 上都低于原始解码，FMD 置零版最好。merge 越深，A→V 与 AV Matching 下降，V→A 上升。
- 局限：α 与 fork 层需按模型标定；Qwen2.5-Omni 在 MUSIC-AVQA OOM 未测；提升在 Qwen2.5-Omni 上不到 1 个点。
- 本项目：可作“诊断性干预”而非性能方法：若某道错题在 FMD 下翻正，提示模态偏置参与了错误。但小增益说明对 Qwen 系列不应期待大比例翻转。

### 5 AVHBench
- 问题：AV-LLM 是否出现跨模态幻觉（由另一模态诱发的错误判断）。
- 方法：四任务（音频诱发视频幻觉、视频诱发音频幻觉、音视频匹配、音视频描述）；三组对照：多模态输入 / 单模态输入 / 把音视频分别用 LTU、PLLaVA 转成文本描述后的纯文本输入。最后用自动标注数据 LoRA 微调 Video-LLaMA。
- 关键结果【论文明确说明】：多数模型单模态输入或纯文本描述输入反而优于多模态输入；作者据此推断“处理复杂多模态信号的能力不足”是幻觉原因之一；LoRA 微调（10,327 视频、87,624 QA，无人工核验）后 AVHBench 提升，并在其他基准上有零样本改进（具体数字未逐项核对）。
- 本项目：caption 替换（oracle 文本化）+ 训练后复测 构成了一个 I→V 的弱闭环，是本组唯一有“归因→训练→复测”的论文；但训练数据由同一流水线生成，训练增益不能证明归因正确。

### 筛选论文一行
- CG-Bench：白盒（要求模型输出线索时间段，acc@IoU）与黑盒（Clue Recovery Rate = 长视频准确率 / 仅给线索片段准确率）。GPT-4o long-acc 45.2 在 acc@IoU 下降至 4.38。CRR 思路可迁移为“给 GT 证据片段 vs 给全片”。
- MM-SHAP：用 Shapley 值（蒙特卡洛采样 token 掩码联合）度量每个模态对预测的贡献，与对错无关；ACL 2023。只在图文模型上做，视频+音频 token 量大时成本高。
- MMStar：GeminiPro 无图像在 MMMU 得 42.9%；Sphinx-X-MoE 无图 43.6% 高于其 LLM 底座 17.9，作者归为训练数据泄漏。提示“文本可答”既可能来自选项偏差，也可能来自记忆。

## 证据缺口
- 未找到在社交/情感真人视频上做 Student 侧模态消融或 oracle 注入的逐题归因工作。证据不足。
- 未找到把“oracle 转写/caption 注入”结果与人工标注的真实错因对照验证的工作。证据不足。
- 未找到对 Qwen3-Omni 的具体诊断数字（AVLLM 论文称验证过，但已读部分未见数字）。
- 第 3 轮 arXiv API 返回空，Social-IQ 偏差类文献未能检索。

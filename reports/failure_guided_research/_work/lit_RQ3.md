# RQ3 文献笔记（核验日期 2026-11-24）

核验方式：arXiv abs 页（标题/作者/日期/Comments）+ arXiv HTML 正文。arXiv 网页之外的渠道（OpenReview、Semantic Scholar、GitHub README）本次抓取失败或被限流，故未在 arXiv Comments 中标明录用的论文一律写“arXiv 预印本（未核实录用）”。

### Deep Video Discovery: Agentic Search with Tool Use for Long-form Video Understanding
- 作者 Xiaoyi Zhang, Zhaoyang Jia, Zongyu Guo, Jiahao Li, Bin Li, Houqiang Li, Yan Lu | 2025（arXiv v4, 2025-11-03）| NeurIPS 2025（arXiv Comments 标明 Accepted）| https://arxiv.org/abs/2505.18079 | https://github.com/microsoft/DeepVideoDiscovery（摘要中给出，未单独打开仓库）
- 阅读深度: 全文（3.1 数据库构建、3.2 工具、4.4 消融、4.5 效率）
- 解决的问题: 长视频问答中，固定流程的 agent 检索效率低。
- 输入输出与流程: 视频切成 5 秒 clip，2fps 解码；VLM 逐 clip 写 caption，并维护“主体登记表”（姓名、外貌、动作、时间段）；caption 做文本 embedding。数据库 = {主体登记表, 帧, caption, embedding}。Agent（o3）按观察-推理-行动循环调用三个工具：Global Browse（全局摘要）、Clip Search（embedding 检索 clip）、Frame Inspect（对原始帧做细粒度 VQA）。
- 关键验证实验: LVBench 74.2%，加 transcript 76.0%。去掉 Clip Search -12.3，去掉 Frame Inspect -8.4，去掉 Global Browse -2.9。推理模型换 GPT-4o 降 13.7；换 o4-mini 降 5.8。数据库构建换 GPT-4.1-mini 仅降 4.1。把自适应流程换成 VideoAgent 手工流程：最大 8 步时 72.3 对 48.4；平均实际步数 7.3 对 11.1 时 74.2 对 70.2。
- 依赖假设: 问题里已有明确查询；caption 保留了检索所需信息；强推理模型可用。
- 可迁移部分: “离线粗索引 + 在线工具化精查 + 保留原始帧回查”的分层结构；推理模型比索引模型更关键。
- 不可迁移部分: 任务是事实型 QA，没有“机制匹配”或“证据充分性”判定；caption 不含语气、社交语用信息；评估是答对率，不是检索精度。
- 优先级 P0

### Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension
- 作者 Yongdong Luo, Xiawu Zheng, Guilin Li 等 | 2024（arXiv 2411.13093）| NeurIPS 2025（arXiv Comments: Accepted at NeurIPS 2025, camera-ready）| https://arxiv.org/abs/2411.13093 | https://github.com/Leon1207/Video-RAG-master
- 阅读深度: 全文（摘要、消融 Table 4/5）
- 解决的问题: 不微调、不依赖闭源 agent，给任意 LVLM 补充视觉对齐的辅助文本。
- 输入输出与流程: 开源工具从视频抽取 ASR、OCR、目标检测文本，建索引，单轮检索出与问题相关的片段文本，与帧、问题一起输入 LVLM。
- 关键验证实验: Long-LLaVA-7B 在 Video-MME 上，辅助文本全部加入后 62.1%，基线 52.0%；仅 RAG 检索时 57.4%；去掉检索只加全部辅助文本 59.8%，即检索本身贡献 +2.3。三类辅助文本中 ASR 对不同时长视频的提升最一致，对长视频尤其明显。
- 依赖假设: 问题本身与文本信号对齐；语音转写质量足够。
- 可迁移部分: ASR 文本能低成本召回；检索后再喂给模型比全量喂入更好。
- 不可迁移部分: 没有说话人分离、没有韵律；评估是 QA 准确率，没有“证据是否充分”的判定。对本项目要警惕：ASR 越有用，越容易产生“文本已足够”的 clip。
- 优先级 P1

### ReasonIR: Training Retrievers for Reasoning Tasks
- 作者 Rulin Shao, Rui Qiao, Varsha Kishore 等 | 2025（arXiv 2504.20595）| arXiv 预印本（未核实录用）| https://arxiv.org/abs/2504.20595 | https://github.com/facebookresearch/ReasonIR（arXiv Comments 给出）
- 阅读深度: 全文（4.3-4.4 数据合成、5.1 结果、5.3 消融、5.4 算力）
- 解决的问题: 通用检索器在需要推理的查询上收益有限。
- 输入输出与流程: 对每篇“值得推理”的文档，生成一个需要推理才能关联的查询，再生成一个“看似相关但无用”的 hard negative；加上不同长度的合成数据，训练 8B 双塔检索器。推理时可先让 LLM 重写查询（test-time scaling），再用 Qwen2.5-32B 零样本 reranker 重排。
- 关键验证实验: BRIGHT nDCG@10 为 29.9（无 reranker）、36.9（有 reranker，正文表述为 36.8/36.9 两处写法略有出入）；与 BM25 按 0.5 插值 32.0。消融：加入普通简单合成查询（EQ）无收益，加入推理型难查询（HQ）才有收益。算力：双塔检索器比 Rank1-32B 少 200 倍以上推理 FLOPs（作者估算）。长重写查询让 ReasonIR 持续受益，其他稠密检索器收益递减。
- 依赖假设: 文档是文本；“推理相关”可由 LLM 从文档反推。
- 可迁移部分: “hard negative = 表面相关但缺关键条件”正对应本项目的 text-sufficient / 敌意讽刺这类负例；查询重写 + 轻量 reranker 的分层。
- 不可迁移部分: 纯文本；没有视频与音频；没有证据充分性判定。
- 优先级 P1

### Promptriever: Instruction-Trained Retrievers Can Be Prompted Like Language Models
- 作者 Orion Weller, Benjamin Van Durme, Dawn Lawrie 等 | 2024（arXiv 2409.11136）| arXiv 预印本（未核实录用）| https://arxiv.org/abs/2409.11136 | 代码: 未核验
- 阅读深度: 核验级（仅读摘要）
- 解决的问题: 让检索器能遵循“相关性定义”类指令。
- 流程与验证: 在 MS MARCO 上构造约 50 万条实例级指令训练集。摘要报告 FollowIR 上 +14.3 p-MRR / +3.1 nDCG。
- 可迁移部分: 把“什么算相关”写成指令，包括排除条件。FollowIR（arXiv 2403.15246，Weller 等）是对应的评测，p-MRR 衡量指令改变后排名是否随之变化，本次只核验到摘要。
- 不可迁移部分: 纯文本检索。
- 优先级 P2

### MomentSeeker: A Task-Oriented Benchmark For Long-Video Moment Retrieval
- 作者 Huaying Yuan, Jian Ni, Zheng Liu 等 | 2025（arXiv 2502.12558）| arXiv 预印本（未核实录用）| https://arxiv.org/abs/2502.12558 | 页面 https://yhy-2000.github.io/MomentSeeker/
- 阅读深度: 核验级（摘要 + 结果与分析段）
- 解决的问题: 评测“需要指令理解和复杂多模态推理”的长视频片段定位。
- 关键结果: 平均时长 1200 秒以上，含全局/事件/物体三级任务，含因果推理。InternVL3-8B R@1 5.9；E5-V 14.3；InternVideo2 19.7；Gemini 2.5 Pro 最好，R@1 29.6、mAP@5 31.4。多数模型在图像或视频条件查询上比纯文本查询更差。
- 可迁移部分: 说明现成的 caption 对齐型检索器在“需推理的查询”上很弱，不宜直接信任 embedding 召回。
- 不可迁移部分: 任务是定位，没有社交/语用类机制，也没有社交视频。
- 优先级 P2

## 查阅但未列为核心
- BRIGHT（arXiv 2407.12883，Su 等，2024）：文本推理检索基准，1384 条查询。仅核验摘要，arXiv 预印本（未核实录用）。
- VLM2Vec-V2（arXiv 2507.04590，Meng 等，2025）：支持视频的多模态 embedding 与 MMEB-V2 基准，arXiv 标注 Technical Report。仅核验摘要。
- E5-V（arXiv 2407.12580，Jiang 等，2024）：MLLM 做通用 embedding，仅核验标题作者。

## 证据缺口
- 没有找到“把抽象机制展开成多条件查询，并从真实视频池中取出并核验”的直接工作。证据不足。
- 没有找到面向“证据充分性”或“text-sufficient 剔除”的视频检索方法。证据不足。
- 没有找到带说话人分离与韵律的视频检索索引的对照实验。证据不足。
- 本次仅做 3 轮以内的检索，因网络限制，OpenReview 与 GitHub 页面未能核对。

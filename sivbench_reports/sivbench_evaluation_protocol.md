# SIV-Bench 评测协议核查（2026-11-28）

来源编号与 sivbench_version_audit.md 相同。标注含义：
- **[官方-论文]**：论文中写明。
- **[官方-代码]**：作者公开的代码中写明。
- **未规定**：论文和代码都没有写。

## 1. Full benchmark（主表 Table 2）
| 项目 | 结论 | 来源 |
|---|---|---|
| 评测框架 | VLMEvalKit，各模型用其默认推理参数（temperature、top-p、max_new_tokens） | [官方-论文] A1 §3.1、A3 App. C.1 |
| 视频输入 | 能直接处理视频的模型（如 Gemini）输入原始视频；只能处理图像的模型（如 o4-mini）输入 16 帧均匀采样帧 | [官方-论文] A1 §3.1。v3 正文删掉了 “16 frames” 这句话 |
| 采样参数 | `config.json` 中 `nframe=16, fps=-1`；VideoBaseDataset 的帧索引为 `int(i*len/(n+1)), i=1..n`（不含首尾帧） | [官方-代码] GH-F |
| Qwen2-VL 系列 | VLMEvalKit wrapper 默认 fps=2.0、nframe=64、temperature=0.01、max_new_tokens=2048。数据集设置 nframe=16、fps=-1 时，`inference_video.py` 会把模型的 nframe 改为 16，并把 fps 置为 None。结果是 Qwen2-VL 实际按 16 帧输入视频（帧数少于 16 时向下取整到 FRAME_FACTOR 的倍数） | [官方-代码] GH-F |
| 分辨率 | **未规定**，使用各模型 wrapper 的默认值 | – |
| 音频 | 主表没有说明是否输入音频。只有 Gemini-2.5-Flash 做过 “w/o Audio” 消融（Overall −1.40%） | [官方-论文] A3 Table 3 |
| 字幕三种条件 | origin、+sub（烧录英文转写）、−sub（去除屏幕文字），对应目录 `origin/`、`w_sub/`、`wo_sub/`，由参数 `subtitle_version` 选择。字幕都是烧录在视频画面里的，不通过文本输入 | [官方-论文] A3 §2.1；[官方-代码] GH-F |
| Prompt | Figure 18 有两个模板，分别用于帧输入和视频输入。要求模型输出 “1. [Exact text of the chosen option] …”，即**选项原文**，不是字母，且不得有解释。v1 与 v3 的 Figure 18 文字一致 | [官方-论文] |
| 打包方式 | `pack=True`：同一视频的所有题目放在一个 prompt 里（“--- QUESTIONS --- Q1: … options”），模型一次回答全部题目。视频输入分支只附加视频和题目文本，没有附加 Figure 18 的说明文字 | [官方-代码] GH-F `siv_bench.py` |
| CoT | 主实验不用 CoT。CoT 只作为附录消融 | [官方-论文] A3 C.4 |
| 答案抽取 | 论文写法：先找合法的选项字母；找不到时，用文本相似度把输出匹配到选项 | [官方-论文] A3 §3.1 |
| 答案抽取（代码实现） | 先按 `Q\d+:`、`A\d+:` 或 `\d+.` 把回答切分到各题。然后判对：GT 选项原文是预测的子串，**或**预测中第一个单词的首字母对应的序号等于 GT。代码里没有相似度匹配 | [官方-代码] `evaluate_sivbench.py` |
| 指标 | Accuracy，按 SSU/SSR/SDP 和 Overall 报告。附录按 10 个子任务报告。Overall 是按题目数的微平均还是三个维度的平均，**未规定** | [官方-论文] |
| 显著性检验 | paired bootstrap | [官方-论文] A3 C.5 |

### 官方代码的已知问题（会影响复现）
1. 跳过逻辑：`if not level_value: continue`，而 `QA_src.json` 中所有题都没有 `level` 字段。按原样运行，**有效题数为 0**。
2. 首字母判对：任何以 B 开头的单词（如 “Because…”）都会被判为选项 B，规则偏宽松。
3. 回答按题目文本对回原题，而 379 组 (video, question) 文字重复，对应关系可能串题。
4. 官方代码用的是 8,728 题版本的 `QA_src.json`。ACL 版的 5,455 题数值无法用公开数据复现。
5. adapter 硬编码的 MD5 与 HF 上任何一版 TSV 都不一致，`check_integrity` 会失败并触发重新下载。

**结论**：公开代码不能直接复现论文数值，只能作为**格式与解析规则的参考**。

## 2. SIV-Bench-Hard
| 项目 | 结论 | 来源 |
|---|---|---|
| 定义 | 从人工新写的题中选出 200 道最难的题（“models collectively demonstrate the highest error rates”）。每题 5 个选项 | [官方-论文] A3 §3.5、App. D.1；[官方-代码] GH-H |
| 数据 | 200 个独立剪辑 `video_000…199.mp4`（Release 中的 videos.zip，sha256 1a0ae93c…）。作者声明这些视频不保证与 HF 三个目录中任何一个逐字节相同，也不能用 TSV 的 `video_path` 反查。题目文字有 199/200 在 TSV 中能找到 | [官方-代码] GH-H README |
| 本地是否有 | 没有。服务器上未找到这批 Hard 视频 | [SRV] |
| 题目语言 | `questions.json` 中同时有中文的 `question/options` 和英文的 `question_en/options_en`。脚本用的是**中文字段** | [官方-代码] |
| 推理 Prompt | Figure 22：`Answer: [letter]` + `Explanation: [<50 words]` | [官方-论文]、[官方-代码] |
| 输入 | 帧模型：OpenCV 均匀取 16 帧（含首尾帧），JPEG 质量 85，temperature 0.1。Gemini：上传整段视频 | [官方-代码] `test_others.py`、`test_gemini.py` |
| 准确率 | 模型答案与 `human_gt.json` 比较。若记录中有 `selected` 字段就用它，否则用 `correct_answer` | [官方-代码] `evaluate_accuracy.py` |
| GT 不一致 | `human_gt.json` 与 `hard_mapping.csv` 的 `correct_answer_index` 只在 119/200 题上一致。论文 Table 4 用的是哪一份，没有核实 | 本次核查 |
| 推理质量 | LLM-judge（代码中为 `gpt-4o-mini-2024-07-18`）给 5 个维度打分（1–5）：Relevance、Alignment、Coherence、Depth、Conciseness，并参考 3 名人工的解释。论文正文没有写 judge 模型的名称 | [官方-代码] `evaluate_reasoning.py`；[官方-论文] Fig. 23 |
| 准确率与推理质量是否独立 | **相互独立**：准确率只比较答案字母；judge 的输入不包含 GT，任一方缺解释就跳过该题；两者在 Table 4 中分列报告。只有 D.3 节分析了“推理与人类的相似度”和答案对错之间的关系 | [官方-代码]、[官方-论文] D.3 |
| 本阶段 | judge 需要调用付费 API。按执行限制，**不运行** | – |

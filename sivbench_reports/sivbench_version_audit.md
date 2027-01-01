# SIV-Bench 版本审计（2026-11-28）

## 来源
- [A1] arXiv 2506.05425v1（2025-06-05）全文 HTML 与 PDF
- [A3] arXiv 2506.05425v2/v3（2026-04-25 / 04-28）全文；v2 与 v3 正文只差日期、致谢和一条参考文献
- [ACL] ACL Anthology 2026.findings-acl.1863，pp. 37379–37403，DOI 10.18653/v1/2026.findings-acl.1863。只核对了摘要页，PDF 未能完整下载；摘要与 [A3] 一致
- [PP] 项目页 kfq20.github.io/sivbench（2026-11-28 抓取）
- [HF] hf-mirror.com 上的 Fancylalala/SIV-Bench：API、页面和提交历史
- [GH-F] github.com/Fancy0423/SIV-Bench（2025-05-14，README 写明 “official implementation of SIV-Bench”，是 VLMEvalKit 的 fork）
- [GH-H] github.com/kfq20/sivbench-hard（最后提交 2026-09-01 “Release official Hard mapping and video checksums”，Release v1.0.0-hard）
- [SRV] 服务器 /store/gaoshuxuan/datasets/SIV-Bench，以及 eval_audit/*.json（11-27 的审计结果）

## 1. 各版本题量与划分
| 版本 | 视频 | QA | 构成 | 来源 |
|---|---|---|---|---|
| arXiv v1 | 2,792 | **8,728**（结论段笔误写成 8,792） | Subset1 3,273（三个模型意见一致的题，经无视频过滤和难度打分）+ 3,096（意见不一致的题，人工验证）+ 2,359（人工新写） | [A1] §2.2 |
| arXiv v2/v3、ACL | 2,792 | **5,455** | 3,096 + 2,359；三个模型都答对的题被丢弃 | [A3] §2.2、[ACL]、[PP] |
| HF 当前 TSV（commit 79dda11c，2025-08-29） | 文件中 2,792 个 | **8,728 行** | 没有字段标记题目来自哪个子集 | [HF] |
| HF 数据预览 | – | 8,376 | – | [HF] 页面 `numRows` |

- 3,273 + 3,096 + 2,359 = 8,728，3,096 + 2,359 = 5,455。**5,455 等于 v1 去掉 Subset 1**。这一点由数字推出，论文没有直接写明。
- [GH-H] README 原文：“The public 8,728-row `SIV-Bench-QA.tsv` belongs to an earlier SIV-Bench data version … The ACL paper reports the later, human-verified 5,455-QA version.” **作者确认公开 TSV 是旧版本**。
- **5,455 版本的题目列表没有公开**，也无法从 TSV 重建，因为 TSV 没有子集字段。
- 两个版本没有单独的 train/test 划分。全部题目都是测试集。
- HF 历史：2025-06-11 的 TSV（md5 b5577c62）有 8 列，没有 `category`；2025-08-29 的版本（md5 aa0a3ac3）只新增了 `category` 列，8,728 道题的其他字段完全相同。官方 adapter 硬编码的 MD5 是 `98f7df3e…`，与这两个版本都不一致，来源未知。
- 公开 TSV 的分类计数与 [A1] 完全一致：SSU 1,113 / SSR 4,951 / SDP 2,664，Intent 2,132，Factual 1,449。它与 v2/v3 的 Figure 5 不对应。
- 8,376：csv、pandas、pyarrow 读同一个文件都得到 8,728 行，每行都是 9 列。这个数只出现在 HF 预览器中，原因未知，不是另一个数据版本。
- 8,239（此前本地记录）：上次 SIV 运行 evaluated=8,237，本地有视频的行是 8,247。8,239 很可能是这类“可评测行数”。这一点是推断。

## 2. 服务器本地数据
**/store/wormlk/datasets/BENCHMARK/ 无法访问**：MCP 只允许访问 /store/gaoshuxuan，所有命令都返回“路径位于 /store/gaoshuxuan 之外”。下面审计的是 /store/gaoshuxuan/datasets/SIV-Bench。
- 版本：`.cache/huggingface/download/SIV-Bench-QA.tsv.metadata` 记录 commit 79dda11c、etag 7a362329。从 HF 镜像下载的同一文件 git-blob-sha1 也是 7a362329，**本地文件就是 HF 当前版本**。
- 目录：`SIV-Bench-QA.tsv`、`origin/`、`w_sub/`、`wo_sub/`。三个目录下各有 14 个关系子目录，共 2,792 个 mp4，文件名一致。`wo_sub/` 另有 2,777 个 `*.mp4_transcript_english_english.srt`。数量与 HF 文件列表一致。
- 字段：`index, video_path, video, question_id, question, answer, options, correct_answer_index, category`。`options` 是单个字符串，格式为 `"A. …, B. …"`；`correct_answer_index` 是字母。
- 选项数：约 7,577 道 5 选 1；1,123 道关系题是 A–N 14 选 1，全部属于 Relation Inference。约 28 行选项被截断，其中 8 行的 GT 字母不在选项中：0103-4、0430-1、0580-1、1267-1、1340-4、1679-2、2029-1、2790-6。71 道题是中文。
- 子任务：SSU = Environment 418 / Human Attribute 121 / Facial Expression 218 / Action 356；SSR = Intent 2,132 / Emotion 1,083 / Attitude 497 / Relation 1,239；SDP = Factual 1,449 / Counterfactual 1,215。
- 视频与 QA 的映射：TSV 引用 1,144 个视频，每个视频 1–47 题。1,741 个视频没有题目。有 379 组 (video, question) 文字重复，但选项不同。
- **缺视频**：93 个被引用的视频、对应 481 道题，在三个目录中都没有。HF 文件列表同样缺这些视频，所以是**上游缺失**，不是下载问题。缺失集中在 caregiver-recipient（44 个）、classmates（23 个）和 teacher-student（11 个）。实际可评测的是 1,051 个视频、8,247 道题。
- 三个视频版本：2,755 个视频三版大小各不相同；33 个 origin 与 wo_sub 相同（推测原片没有屏幕文字）；4 个 origin 与 w_sub 相同。论文说明 -sub 用 video-subtitle-remover 去掉屏幕文字，+sub 是 Whisper-large-v3 转写、GPT 译成英文后烧录进视频 [A3]。srt 很可能就是这份转写，没有逐条核对。
- 音频：20 个抽样视频的三个版本都有音轨 [SRV audit_out.json]。
- `eval_audit/QA_src.json`（md5 50457f79）与 [GH-F] 中的 `evaluate/QA_src.json` 是同一个文件：8,728 道题，覆盖 2,792 个视频条目（其中 117 个没有题目），没有 `level` 字段。

## 3. 代码状态
| 仓库 | 状态 | 内容 |
|---|---|---|
| github.com/kfq20/SIV-Bench（项目页和 HF 卡片链接的地址） | 404（2026-11-28） | – |
| Fancy0423/SIV-Bench | 可访问，只有 2 个 commit（2025-05-14） | VLMEvalKit fork，含 `vlmeval/dataset/siv_bench.py`、`evaluate/evaluate_sivbench.py`、`evaluate/QA_src.json`、`config.json` |
| kfq20/sivbench-hard | 可访问 | 200 道 Hard 题、人工 GT、3 名标注员的解释、模型结果、推理脚本、judge 脚本；`videos.zip` 1.08 GB 在 Release 中，sha256 1a0ae93c… |
| kfq20/sivbench | 只有项目页源码 | – |
| VLMEvalKit 上游、Wayback | 本机连不上（raw.githubusercontent 和 archive.org 被重置），未核实 | – |

[GH-F] 对应 v1 时期的数据（8,728 题），没有 5,455 版本的代码或题表。

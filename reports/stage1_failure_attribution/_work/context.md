# Stage 1 shared context for research agents (read-only background)

Project: RSI pipeline for multimodal social-mind reasoning:
Student Evaluation -> Failure Attribution -> Failure Mechanism Discovery -> Video Retrieval -> Targeted QA Generation -> Quality Verification -> Training -> Re-evaluation.
Student: Qwen3-Omni-30B-A3B-Instruct (open weights, video+audio). Teacher: Gemini-class API model.

## Established facts (Teacher labels are unverified hypotheses)
- 790 IntentBench (SocialIQ-sourced, real-people video with audio) multiple-choice bad cases. Student output = option letter only, no reasoning trace.
- Teacher blind triage: 318/790 student_error_candidate; rest = GT ambiguous / Teacher disagrees with GT / benchmark defect.
- Teacher text-only matched GT 410/790 vs blind-with-video 409/790. This is TEACHER-side; no Student-side modality ablation has been run yet.
- Teacher coarse categories over 318: option_shortcut 117, social_reasoning 69, audio 66 primary (193 incl. secondary).
- K=5 local experiment: induced mechanism "Student anchors on sincere surface display, misses cues of playful non-literal humour"; retrieval in MIntRec2.0 gave 0/22 strong matches.
- MuMA-ToM targeted synthesis produced near-tautological QA; information visibility was never verifiable.

## Prior survey (2026-11-24) — DO NOT re-research these; cite them as already covered
reports/failure_guided_research/ (00 summary, 01-03, literature_index.md, _work/lit_RQ*.md). Verified papers:
Turpin 2023 (NeurIPS), Lanham 2023, ProcessBench (ACL 2025), Stan et al. 2504.14523 (Learning from Reasoning Failures via Synthetic Data Generation; AAAI 2026 unverified), Daily-Omni 2505.17862, EvalTree 2503.08893 (COLM 2025), CDS (Findings ACL 2025, body NOT read), GoalEx, LLooM, Domino, Skill-it, Deep Video Discovery, Video-RAG, ReasonIR, Promptriever, MomentSeeker.
FLARE (user-cited) could not be found.
You may reuse their notes from _work/lit_RQ*.md. Spend your budget on NEW papers.

## Method classes to tag each paper with (one or more)
D 描述性错误分类 | T 基于 Teacher 的事后解释 | I 基于 Student 行为干预的诊断 | M 基于内部模型信息的诊断 | V 具有后续训练验证的错误归因
Never treat an unverified Teacher explanation as the true error cause.

## Evidence labels (Chinese, exact)
【论文明确说明】 【已有实验支持】 【根据论文推断】 【针对当前项目的建议】 【尚未验证的研究假设】 and write "证据不足" where nothing direct was found.
Separate 直接证据 vs 间接借鉴 (adjacent fields).

## Per core paper, record all 9 fields
1 基本信息与发表来源 (title, authors, year, venue verified from arXiv Comments / Anthology / OpenReview / CVF; else "arXiv 预印本（未核实录用）"; link; code link + whether opened)
2 研究问题 3 归因方法与流程 4 所需输入与模型访问权限 (black-box API / logits / weights / gradients) 5 结果表示形式与粒度 6 可信度验证方式 7 是否支持多模态/视频 8 能否指导训练数据构造 9 对本项目的借鉴与局限
Also: 阅读深度 (全文 / 部分正文 / 核验级).

## Tools & rules
- WebSearch/WebFetch may be blocked. Use bash curl: arXiv API `https://export.arxiv.org/api/query?search_query=...`, abs pages `https://arxiv.org/abs/ID`, full text `https://arxiv.org/html/ID` (strip tags, grep the sections you need), ACL Anthology, OpenReview. Never invent papers, numbers, venues or repos. If a number is not verified in the text, don't state it.
- Budget: <= 3 search rounds; screen <= 12 new papers; keep 4-6 core; deep-read (Method+Experiments+Ablation) the 3-5 most relevant.
- No paid project APIs, no dataset downloads, no edits outside reports/stage1_failure_attribution/. Don't modify pipeline code.
- Write Chinese, plain direct style, tables welcome, no filler. Report body about 2500-4000 Chinese characters.

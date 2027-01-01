# Shared context for research agents (read-only background; do NOT modify pipeline files)

Project: Recursive Self-Improvement (RSI) for multimodal social reasoning / Theory of Mind.
Loop: Model Evaluation -> Failure Diagnosis -> Targeted Data Construction -> Quality Verification -> Training -> Re-evaluation.
Student/target model: Qwen3-Omni-30B-A3B-Instruct (video+audio). Teacher: Gemini-class API model.

Facts established so far (all Teacher labels are unverified hypotheses):
- Student bad cases: 790 IntentBench (SocialIQ-sourced) multiple-choice items answered wrong. Student output is ONLY the option letter (no reasoning trace), so failure steps can only be inferred.
- Teacher triage (blind answer with video): only 318/790 are "student_error_candidate"; 184 GT ambiguous, 131 Teacher disagrees with GT, 109 suspected benchmark defect.
- Text-only (no video) Teacher matched GT on 410/790 (~52%, chance 25%) - same as blind with video (409/790). Strong language-shortcut signal. Only ~102/318 candidates appear to need the video.
- Coarse Teacher categories over 318: option_shortcut 117, social_reasoning 69, audio 66 primary (audio implicated in 193 counting secondary).
- Local K=5 experiment: from 5 bad cases a common mechanism was induced ("Student anchors on sincere-looking surface display and misses cues that it is playful non-literal humour"). Retrieval in MIntRec2.0 (sitcom) found 0/22 strong matches: sitcom sarcasm is hostile, humour is audience-facing, sarcasm is spelled out in text (text-sufficient). Lesson: video pool distribution must match the mechanism; candidate verification must reject text-sufficient clips.
- MuMA-ToM training videos (973, silent household animations): targeted synthesis produced mostly near-tautological action-prediction QA, not ToM. Event parser misses object interactions; "information visibility" was never verifiable.
- Pain points: generating videos is not viable; must retrieve from real video pools; captions lose social/pragmatic info; audio matters; verifying evidence sufficiency is hard; cost of video API parsing.

Key prior reading by user: "Learning from Reasoning Failures via Synthetic Data Generation" (AAAI 2026); "CDS: Knowledge Component-Driven Data Synthesis Guided by Cognitive ..."; "FLARE: An Error Analysis Framework for Diagnosing LLM ...".

Evidence labels that MUST be used in every report (Chinese, exactly):
【论文明确说明】 【已有实验支持】 【根据论文推断】 【针对当前项目的建议】 【尚未验证的研究假设】
State "证据不足" explicitly where no direct evidence was found.

Rules:
- Verify every paper exists (title, authors, year, venue/acceptance status, arXiv/official link, code link) by actually fetching arXiv / OpenReview / ACL Anthology / CVF / GitHub pages. If venue cannot be confirmed, write "arXiv 预印本（未核实录用）". Never invent papers, numbers, or repos.
- For core papers read Method / Experiments / Ablations (arXiv HTML version, e.g. https://arxiv.org/html/XXXX.XXXXX or ar5iv), not only the abstract. Mark per paper whether you read full text or abstract only.
- Quality over quantity: ~10-20 well-analysed papers per report beats 50 shallow ones.
- Do not call any project API, do not download datasets, do not modify files outside reports/failure_guided_research/.
- Reports are written in Chinese (technical terms may stay English), plain direct style, tables welcome.

## Limits (revised 2026-11-24, override anything above)
- Exactly 3 research agents: RQ1 (attribution without Student CoT), RQ2 (shared mechanism induction), RQ3 (mechanism-guided real-video retrieval + evidence verification). Stay strictly in your RQ.
- At most 3 purposeful search rounds: (1) core search, (2) citation-chain follow-up, (3) key-evidence fill-in. Stop early once the core questions can be answered. If two searches in a row find nothing highly relevant, stop that direction.
- Screen at most 12 papers. Keep 4-6 core papers. Deep-read (Method + Experiments + Ablation) only the 2-3 most relevant; for the rest, verify existence/venue/link/code and the method details you cite.
- Report: about 1500-2500 Chinese characters, mostly comparison tables, minimal background. Mark unresolved questions "尚未找到充分证据".
- No new agents, no paid project APIs, no dataset downloads, no edits outside reports/failure_guided_research/.

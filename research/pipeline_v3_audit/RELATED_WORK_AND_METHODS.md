# Related Work and Methods Survey (Task C)

> **Survey Date:** 2026-12-08  
> **Scope:** Focused literature analysis across 7 research directions directly governing Pipeline V3, RL-preparatory SFT, difficulty-aware RLVR data selection, multimodal shortcut mitigation, and cost-aware synthesis. Generic multi-agent surveys are intentionally excluded.

---

## 1. Deep-Dive Audit of the 5 Core Target Papers

### 1.1 Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning (PEAR, arXiv:2602.01058)

- **Core Method:** Identifies a fundamental **SFT–RL distribution mismatch**: offline SFT trains on behavior-policy ($\pi_\beta$) demonstrations via unweighted cross-entropy, while online RL optimizes a target policy ($\pi_\theta$) on its own rollouts. Standard SFT over-optimizes likelihood on off-policy trajectories that RL rarely visits or struggles to explore from. The paper proposes **PEAR** (*Policy Evaluation-inspired Algorithm for Offline Learning Loss Reweighting*), using importance-sampling likelihood ratios between $\pi_\theta$ and $\pi_\beta$ at token, block, or sequence granularity to reweight SFT loss with minimal compute overhead.
- **Empirically Verified Conclusions:** Across verifiable reasoning games and math benchmarks (Qwen2.5/3 and DeepSeek-distilled models on AIME-2025), "stronger" standalone SFT checkpoints frequently **underperform** "weaker" SFT checkpoints after identical online RL. PEAR yields substantial post-RL improvements (+14.6% to +30 pp in `pass@8` over canonical SFT).
- **Applicability to Multimodal Social Mind:** **High (Conceptual & Diagnostic), Moderate (Algorithmic).** Our Qwen2.5-Omni Round-1 RL model is already an aligned multimodal policy; aggressive standard SFT on Gemini-3.8-Flash teacher prose risks collapsing its entropy and overwriting its existing RL policy distribution before Round 2 RL.
- **Directly Reusable Mechanisms:**
  1. Never evaluate SFT checkpoints solely by standalone SFT loss or single-shot accuracy — evaluate **pre-RL readiness** (`pass@8` coverage, entropy, and non-zero reward-variance rate on held-out prompts).
  2. Keep SFT light (low LR `2e-6–5e-6`, 1–2 epochs, short 1–2 sentence evidence targets) and prioritize **on-policy / student-compatible demonstrations** (short concise format matching the student's natural phrasing rather than verbose Teacher CoT).
  3. Optional ablation: lightweight sequence-level importance weighting (or KL-to-Round1 anchor) during Mixed SFT so high-divergence teacher tokens don't crush student policy support.
- **Inapplicable / Unsupported Parts:** Full token-level PEAR requires storing exact behavior-policy token log-probabilities $\log \pi_\beta(y_t|x,y_{<t})$, which closed-API Gemini-3.8-Flash does NOT expose. Using uncalibrated proxy ratios without behavior logprobs has no empirical backing; therefore, adopt PEAR's *design principles* + *pre-RL diagnostics* (and optional KL anchor to Round 1) rather than fabricating $\pi_\beta$ logprobs.

### 1.2 Selecting Diverse SFT Traces Improves Post-RL Generalization (arXiv:2609.33780)

- **Core Method:** Studies **route diversity** (structural diversity of reasoning step sequences in SFT traces) rather than answer correctness alone. Introduces a lightweight, **CPU-only rule-based fingerprint** over reasoning traces to select maximally diverse reasoning routes at zero inference cost.
- **Empirically Verified Conclusions:** Under fixed SFT+RL compute budgets, route-diverse SFT dramatically improves post-RL problem coverage and out-of-distribution generalization: **+16.9 points** `pass@8` on held-out synthetic environments (OLMo3-7B) and up to **+6.2 points** mean `pass@8` across 10 math benchmarks. Crucially, pre-RL diagnostics show that route-diverse SFT produces a healthier mix of successes and failures across more prompts (even if pre-RL `pass@1` dips slightly), giving group-relative RL (`GRPO`) richer non-zero advantages.
- **Applicability to Multimodal Social Mind:** **Very High.** V1/V2 questions and rationales suffered from severe template collapse (e.g., 17/19 V1 stems began with `"When the ... speaks in line N"`, and V2 CoTs follow identical 5-step elimination boilerplate). Training SFT on repetitive Teacher templates will collapse exploration in Round 2 RL.
- **Directly Reusable Mechanisms:**
  1. Build a **zero-cost CPU Route Fingerprint** for SFT demonstrations capturing: `(primary_skill, question_mechanism, evidence_modality_combo, reasoning_pattern ∈ {cue→state, contrast_elimination, cross_turn_link, belief_update, nonverbal_override}, sentence_structure_bucket, opening_trigram)`.
  2. Enforce greedy diversity-maximizing selection over the SFT candidate pool (150–250 items) so no single template or capability exceeds its quota.
  3. Track pre-RL **mixed-outcome prompt rate** (`0 < p̂ < 1`) after SFT as a primary gate before launching Round 2 RL.
- **Inapplicable / Unsupported Parts:** The paper's math/puzzle AST/step-sequence grammar cannot be copied verbatim to natural-language social evidence; our fingerprint must operate on structured card/evidence metadata + lexical-structural features instead.

### 1.3 Difficulty-Targeted Online Data Selection and Rollout Replay (DOTS + RR, arXiv:2506.05316)

- **Core Method:** Addresses compute waste in GRPO on prompts that are too easy ($\hat{p}=1$, zero advantage) or too hard ($\hat{p}=0$, zero reward). Introduces: (1) **DOTS** (*Difficulty-targeted Online Data Selection*), dynamically tracking model competence via rollouts on a small reference set and estimating difficulty of remaining prompts via attention-based similarity to prioritize **moderate-difficulty** prompts; (2) **Rollout Replay (RR)**, reusing recent rollouts across update steps to slash rollout generation cost.
- **Empirically Verified Conclusions:** Across 6 LLM-dataset pairs, cuts RL fine-tuning wall-clock time by **23%–62%** while matching standard GRPO accuracy.
- **Applicability to Multimodal Social Mind:** **High (Offline DOTS & Replay Buffer), Low (Attention-Proxy Online Estimator).** Multimodal video rollout (`Qwen2.5-Omni` / `Qwen3-Omni`) dominates training time (~80%+ of step latency), and `d:\omni_rsi\rl_train.py:199-204` produces zero RL gradient whenever a group is homogeneous (`all 0` or `all 1`).
- **Directly Reusable Mechanisms:**
  1. **Offline Student Pilot Difficulty Filtering (DOTS-lite):** Before Round 2 RL, run `k=8` Student Pilot rollouts to directly measure empirical pass rate $\hat{p}$ and reward variance $\hat{p}(1-\hat{p})$. Route `0.125 ≤ p̂ ≤ 0.875` (high variance) directly to **RLVR**, `p̂ = 0` (verified correct gold!) to **Boundary-case / Evidence Demo SFT**, and `p̂ = 1` (trivial) to **Holdout / low-weight Replay** (only small replay ratio to prevent forgetting).
  2. **Replay Buffer for Retaining Round 1 Skills:** Reserve a small replay slice (~10–15% of moderate/previously-solved diverse items) across Round 2 RL to prevent catastrophic forgetting of Round 1 capabilities.
- **Inapplicable / Unsupported Parts:** Attention-based reference-set difficulty prediction is unnecessary at our scale (500–800 RLVR prompts can be directly measured via Student Pilot in ~1–2 GPU hours); online off-policy Rollout Replay requires careful staleness/IS clipping (`rl_train.py` currently uses fixed on-policy windows with `policy_iterations=2`, which already reuses each rollout twice).

### 1.4 DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv:2503.14476)

- **Core Method:** Proposes four modifications to GRPO for reasoning RL:
  1. **Clip-Higher:** Asymmetric PPO clipping ($\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28$) to prevent entropy collapse by allowing low-probability exploratory tokens to increase faster.
  2. **Dynamic Sampling:** Discards prompt groups with zero reward variance ($\text{std}=0$, i.e., all correct or all wrong) and keeps sampling until a batch is filled with informative groups.
  3. **Token-Level Policy Gradient Loss:** Aggregates loss per token across the batch rather than averaging equally over short and long sequences.
  4. **Overlong Reward Shaping:** Soft length penalty near `max_response_length` to avoid truncation noise.
- **Empirically Verified Conclusions:** Boosted Qwen2.5-32B to 50 on AIME 2024 with far fewer steps than DeepSeek-R1-Zero; entropy remained healthy instead of collapsing early.
- **Applicability to Multimodal Social Mind:** **Selectively Applicable (2 of 4 mechanisms).**
- **Directly Reusable Mechanisms:**
  1. **Offline Dynamic Sampling via Student Pilot:** On a 500–800 prompt dataset, *online* dynamic sampling risks repeatedly rejecting groups and stalling batches (as noted in `reports/rsi_rl_training_plan_v1.md §2`). Performing **offline difficulty pre-filtering** (`0 < p̂ < 1`) achieves the exact variance benefit deterministically without stalling training.
  2. **Clip-Higher (`0.20 / 0.28`):** Trivial 1-line option for Round 2 RL (`rl_train.py:378`) if Round 1/2 logs show entropy collapse in `evidence` mode.
- **Inapplicable / Unsupported Parts:** **Overlong Reward Shaping** and **long-CoT Token-Level Loss** are largely unnecessary for our short-response regime (`direct` = 1 token, `evidence` = 30–80 tokens, `reasoning_tokens=128`). Also, removing KL entirely (`kl_beta=0`) is risky on small datasets (<1,000 items) where LoRA can rapidly overfit or forget general multimodal skills.

### 1.5 MovieRecapsQA: A Multimodal Open-Ended Video QA Benchmark (arXiv:2601.02536, CVPR 2026)

- **Core Method:** Builds ~8,200 open-ended multimodal VideoQA items from 60 YouTube movie recaps paired with aligned movie dialogue. Introduces: (1) explicit **Modality Dependency classification** (`Dialogue-Centric`, `Vision-Centric`, `Multimodal`), and (2) an **Atomic Facts Synthesis Pipeline** that decomposes scene summaries into discrete, verifiable atomic facts mapped to each QA for reference-free factuality verification.
- **Empirically Verified Conclusions:** Across GPT-4o, Claude 3.5 Sonnet, Qwen2.5-VL, and Gemini-2.5-Flash: (1) **Vision-centric questions yield the lowest scores across every MLLM** (perception bottleneck > reasoning bottleneck); (2) **Removing visual inputs or leaning on dialogue text frequently improves factuality** — proving MLLMs heavily over-rely on text/dialogue whenever dialogue suffices!
- **Applicability to Multimodal Social Mind:** **Very High.** Directly mirrors our V1/V2 experience on MIntRec2.0 sitcom dialogues (where 89% of V1 T3 questions were transcript-sufficient, and V2 had no empirical modality-dependency verification).
- **Directly Reusable Mechanisms:**
  1. **Explicit Modality Dependency Tagging Verified by Ablation:** Classify every generated QA into `dialogue_centric` (text/transcript sufficient — valid for T2 cross-turn/pragmatic reasoning), `audio_prosody_dependent` (fails transcript-only, passes AV), `vision_centric`, or `cross_modal` — verified empirically via selective **Transcript-Only ablation** rather than trusting the generator's self-reported `modality_requirement`.
  2. **Atomic Fact Grounding:** Reuse `in_scene_facts` + `observations` from Evidence Cards as discrete atomic facts against which Evidence Gate and SFT `evidence` demonstrations are verified (preventing hallucinated visual details in SFT rationales).
- **Inapplicable / Unsupported Parts:** Open-ended LLM-judge reference-free scoring (0–5 scale) is unsuitable as an online RLVR reward (high cost, reward hacking/drift); keep deterministic verifiable MC answers for RLVR and use atomic facts strictly for offline Evidence Gate & SFT demo verification.

---

## 2. Directly Relevant Multimodal Shortcut, Synthesis & ToM Literature

| Paper | Core Method & Empirical Result | Direct Reuse in Pipeline V3 / SFT | Inapplicable / Caveats |
|---|---|---|---|
| **MVP: Minimal Video Pairs** (arXiv:2506.09987) | 55K shortcut-aware VideoQA structured as minimal-change video pairs with identical questions and opposing answers; models exploiting text/visual shortcuts drop below random when scored on pair consistency. | Inspires V3's **Evidence-grounded Minimal Contrastive Pair** mechanism (same video, contrasting moment/speaker/mental-state anchor or contrastive option pair where flipping the targeted cue flips the unique answer) + **Option Permutation Consistency** in Student Pilot. | Physical-change pixel editing of sitcom clips is infeasible; we implement *within-scene contrastive anchor pairs* instead of synthetic video editing. |
| **VETO: Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning** (arXiv:2611.25776) | Proves standard VideoLLM SFT amplifies language-only shortcuts; projects LoRA/SFT updates orthogonal to text-only activation subspace to force visual grounding. | Strongly validates our **SFT shortcut risk hypothesis** and mandatory **`video_gain = acc_full - acc_blind`** evaluation metric across all SFT & RL experiments (if `acc_blind` rises without `video_gain` rising, training learned a text shortcut!). | Orthogonal subspace projection requires modifying forward hooks & calibrating text-only activation bases; defer to optional V3.1 ablation rather than complicating initial Qwen2.5-Omni SFT. |
| **Video-R1** (arXiv:2503.21776) | T-GRPO adds temporal-order contrast (`ordered > shuffled frames`) + SFT cold-start (165K CoT) before 260K RL; dropping SFT cold-start hurt Qwen2.5-VL base (`57.4 → 53.8`). | Confirms small/clean format+reasoning SFT can help unlock reasoning format before RL, **and** motivates temporal-swap distractors (`Temporal Swap`). | Video-R1's 165K long-CoT cold start was on a non-RL base VL model; our starting point is an already-aligned Round-1 RL `Qwen2.5-Omni` model, so long CoT SFT would overfit! |
| **MoMentS / ATOMS** (EMNLP 2025 Findings) | 7-category multimodal ToM framework (`intention, emotion, desire, belief, knowledge, percept, nonliteral_communication`), multi-label at question level. | **Already adopted** as our frozen `atoms_v1.json` in `d:\omni_rsi\research\skill_annotation\ontology\`. Reuse directly in V3 without inventing a competing ontology. | 26% of IntentBench items (e.g., pure behavioral lie detection or observable scene recall) are `unmapped` — preserve `unmapped` cleanly instead of forcing false labels. |
| **SOCIAL GENOME** (EMNLP 2025) | Separates low-level modal observations (`visual/verbal/vocal`) from high-level mental-state interpretations in step-by-step grounded social reasoning. | Direct template for V3 **Evidence Gate** & concise **Evidence Demonstration SFT** (1–2 sentences explicitly linking observable modal cue → mental state, zero speculative backstory). | Human step-by-step authoring doesn't scale; use Evidence Card verified facts to enforce the same separation automatically. |
| **CodecLM** (NAACL 2024 Findings) & **ReasVQA** (NAACL 2025) | CodecLM encodes target capability metadata + contrastive filtering (Teacher right, Student wrong); ReasVQA warns that correct final answers can still have hallucinated reasoning traces. | CodecLM directly informs V3's **Capability-aware Retrieval + Student Pilot routing**; ReasVQA justifies auditing SFT demonstrations against verified Evidence Card facts before SFT. | Do not use ReasVQA's noisy/imperfect reasoning trajectories as positive SFT targets in high-precision social mind tasks. |

---

## 3. Synthesis: Research-to-V3 Design Translation

| Research Direction | Key Takeaway for V3 | Concrete Design Decision |
|---|---|---|
| **1. SFT for RL** | Over-optimized or long-template SFT hurts post-RL generalization (`2602.01058`, `2611.25776`) | Short (1–2 sentence) evidence format + strict Format SFT / Mixed SFT comparison (`Arms A/B/C`); low LR (`2e-6–5e-6`), 1–2 epochs; evaluate pre-RL `pass@8` & `video_gain` |
| **2. SFT Trajectory Diversity** | Route diversity beats raw SFT accuracy for post-RL coverage (`2609.33780`) | Zero-cost CPU **Route Fingerprint** selector enforcing diversity across ATOMS skills, mechanisms, modalities, and rationale structures |
| **3. Difficulty-Aware RL Selection** | Zero-variance groups waste GRPO compute (`2506.05316`, `2503.14476`) | Offline **Student Pilot (`k=8`)** routes `0 < p̂ < 1` → RLVR, `p̂ = 0` (gold-verified) → Boundary/Demo SFT, `p̂ = 1` → low-ratio Replay / Holdout |
| **4. Multimodal Video QA Synthesis** | Ground every QA in atomic scene facts before generation (`2601.02536`, EMNLP'25 Social Genome) | Upgrade Evidence Card → structured **QuestionOpportunity** objects with verified facts & disjoint anchors |
| **5. Language Shortcut Mitigation** | Q-only and option-asymmetry shortcuts inflate accuracy without video grounding (`2506.09987`, `2611.25776`) | Fix upstream via structured swap/alignment distractors + strict Q-only gate + Student Pilot blind check (`p_full - p_blind > 0`) + option permutation consistency |
| **6. Modality Dependency Verification** | Sitcom/movie dialogue often makes visual/audio claims redundant (`2601.02536`) | Selective **Transcript-Only ablation** ONLY on claimed AV/nonverbal/T3b items — verify empirically instead of trusting generator self-report |
| **7. Cost-Aware Synthetic Data** | Uncascaded verification & un-reused cards waste 48%–76% of API budget (V2 audit + `2506.05316`) | Strict **Low-to-High Cascaded Verification** + **264-Card Reuse** + deterministic rules before any LLM call + global budget ledger |

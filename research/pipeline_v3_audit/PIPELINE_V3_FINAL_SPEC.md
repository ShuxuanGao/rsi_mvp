# Multimodal Social Mind Data Pipeline V3 — Final Specification (Track B)

> **Status:** Frozen Specification (Phase 0 Offline Implementation Complete)  
> **Date:** 2026-12-08  
> **Track Isolation:** **Track B (`track_b_external_teacher`) ONLY**, rooted in `D:\rsi_mvp`. Strictly isolated from **Track A (`D:\omni_rsi`, autonomous RSI)**.

---

## 1. Research Positioning & Hard Isolation Boundaries

| Boundary | Track A (Autonomous RSI) | Track B (External Teacher Post-Training — This Spec) |
|---|---|---|
| **Root Directory** | `D:\omni_rsi` (and remote `tom-gpu:/dataset-.../omni_rsi`) | `D:\rsi_mvp` (`configs/tqa_v3.yaml`, `src/rsi_mvp/v3/`, `outputs/tqa_v3/`) |
| **Research Question** | Parent self-diagnosis, self-generation, recursive self-promotion | External teacher data synthesis, RL-Preparatory SFT, and RLVR scaling |
| **Cross-Track Rule** | Read-only reuse ONLY of frozen `atoms_v1.json`, model/video loaders, and prompt/eval protocols | **NEVER** writes to `D:\omni_rsi`, **NEVER** injects V3 QAs/demos into Track A, **NEVER** consumes live Track A Parent/Candidate checkpoints, **NEVER** occupies Track A GPUs |
| **Student Base** | — | Locked to **Qwen2.5-Omni-7B** |
| **Video Source** | — | **MIntRec2.0 Train ONLY** (`871` dialogues; no second video source in this cycle); quality-first target band **650–800** total valid QAs (never relax thresholds to meet count) |

### 1.1 Historical Track B Starting Checkpoint Lineage Audit
From read-only audit of `D:\omni_rsi\docs\first_launch\RSI_FIRST_LAUNCH_AUDIT.md:L60-L66`:
- **Identified Historical Track B Run (remote `tom-gpu`):** `/dataset-2089190307977498624/gaoshuxuan/qwen25_mixed_grpo_20261201_083308`
- **Recorded Completion State:** `final/trainer_state.json` reports **234 question groups** (= 117 V2 QAs × 2 epochs) and **120 optimizer updates**; merged artifact noted at `.../models/mdpe_qwen25_omni_32k/merged_best_plus_rsi_rl_20261201`.
- **Mandatory Pre-GPU Verification Gate (UNVERIFIED locally on Windows):** Because `merged_best_plus_rsi_rl_20261201` references `mdpe_qwen25_omni_32k`, before launching ANY Track B GPU job (Student Pilot or Arms A/B/C), we MUST inspect `final/trainer_state.json` and `final/adapter_config.json` on `tom-gpu` to verify: (1) exact base model path (raw `/store/gaoshuxuan/qwen2.5_omni` vs MDPE-tuned base), (2) `signature.data` SHA-256 matches the 117 V2 external-teacher QAs, (3) zero Track A autonomous RSI lineage, and (4) LoRA `r=16, alpha=32` compatibility.

---

## 2. Finalized Data & Protocol Revisions

### 2.1 Mandatory 15 Protocol & Lineage Fields (`src/rsi_mvp/v3/__init__.py`, `pipeline.py`)
Every V3 exported record (`rlvr_candidates.jsonl`, `sft_candidates.jsonl`, `val_candidates.jsonl`) MUST contain:
`track_id`, `data_origin`, `generator_model`, `verifier_model`, `checkpoint_lineage`, `source_dataset`, `source_split`, `dialogue_id`, `video_unit_id`, `evidence_card_version`, `qa_verified`, `demonstration_verified`, `eligible_for_sft`, `eligible_for_rl`, `leakage_check_status`.

### 2.2 Independent SFT vs RLVR Admission (`src/rsi_mvp/v3/verify.py:decide_v3`)
- **`qa_verified` & `eligible_for_rl`:** Determined strictly by QA verification (`S0→S4`, `tier ∈ {valid_strict, valid_standard}`). **A failed `evidence_demo` NEVER discards an otherwise valid RLVR QA** (its `demonstration` field is exported as `""` and `eligible_for_sft=false`, while `eligible_for_rl=true`).
- **`demonstration_verified` & `eligible_for_sft`:** Requires `qa_verified=true` AND `tier == "valid_strict"` AND passing deterministic S0 demo checks (≤80 words, no option letters/line numbers/character names/CoT boilerplate) AND S4 `demo_audit` (`faithful_to_video`, `supports_answer`, `no_hallucinated_cue`, `concise_and_clean` all `"yes"`).

### 2.3 Fixed Batch-1 ATOMS Soft Capability Quotas (`configs/tqa_v3.yaml`, `retrieval.py`)
Batch 1 uses **fixed soft capability targets** completely decoupled from Track A's dynamic Skill Profile:
- `intention`: 20% | `emotion`: 20% | `belief`: 15% | `desire`: 10% | `knowledge`: 10% | `percept`: 10% | `nonliteral_communication`: 10% | `unmapped`: 5%.
- Soft targets ONLY — quality gates are never lowered to fill a quota.
- Raw MIntRec2.0 intent labels are used **strictly inside offline Registry retrieval** to rank candidate videos; they are NEVER exposed to text annotation, card extraction, QA generation, or verification, and NEVER copied as ATOMS Gold.
- Batch 2 quota adjustments rely strictly on **Track B's own Student Pilot, locked Train-Side Val, and existing Track B data distribution**.

### 2.4 Evidence Pool Recovery Policy (`registry.py`)
- **Immediate Priority Reuse:** 158 `P2` cached usable cards (0 V2 valid QAs) + 40 `P3a` already-annotated eligible dialogues + 100 `P4` DNS-recovered `batch_03` dialogues + 94 `P5` fresh coarse dialogues.
- **Tier R1 (`P7a`, 20 intact dialogues failing `raw_mb > 22 MB` only):** Prepared offline; re-encoding to 640×360 CRF 26 shrinks payloads to <3 MB.
- **Tier R2 (`P7b`, contiguous sub-windows with internal gap ≤15s, 6–25 lines, ≥2 speakers, ≤80s):** Strictly capped at **20 trial dialogues** (`P7b_tier_r2_trial`); remaining **167** stay `P7b_tier_r2_deferred` (`excluded`) until Trial yield & `needs_prior_context` rates are audited.

### 2.5 D3 Structural Scope & D5 Cascaded Verification (`evidence_gate.py`, `verify.py`)
- **D3 Evidence Gate Boundary:** Explicitly performs **structural opportunity admission only** (fixes `scene_verdict == "usable"` AND `verified_facts >= 2`, enforces anchor disjointness and distractor fact availability); does **NOT** claim deterministic proof of semantic correctness.
- **D5 Cascade (`S0 → S1 → S2 → S3 → S4`):**
  - `S0` Deterministic Precheck (`$0`) → hard fail routes to 1× rewrite without API verification.
  - `S1` Q-only 2× → 2/2 confident hit **short-circuits immediately before S2/S3/S4**; 20% of Q-only rejected items are exported to `qonly_rejected_audit_sample.jsonl` for human false-reject auditing.
  - `S2` Selective Transcript Ablation 2× (ONLY on `T3b` probes or 25% sampled claimed-AV items) → explicitly annotated with `transcript_ablation_scope_note`: measures transcript sufficiency only, NOT visual vs audio separation!
  - `S3` Student-Condition Blind Video 1× → fails short-circuit before S4 Audit.
  - `S4` Aligned Evidence Audit (`tqa_audit_v3.md` / `tqa_audit_v3.schema.json`) → 100% aligned V3 distractor role vocabulary, ATOMS v1 multi-label + `unmapped`, independent `demo_audit`.
  - **Rewrite:** `max_repairs = 1` strictly on `["shortcut:", "locate:", "format:"]`, re-entering FULL cascade from `S0`.
  - **Stats:** `incomplete_call` is strictly excluded from decided yield and repair-success denominators (`summarize_attempts_stats`).

### 2.6 Anti-Leakage Lock & Historical 117-QA `training_eligible=false` Audit
- **Pre-Production Val Lock:** 62 fresh coarse dialogues locked to `val` via contiguous show-stratified `Dialogue_id` blocks (0 of the 106 Round-1 `P1` dialogues in `val`; 0 cross-dialogue or cross-SHA overlaps). Explicitly records limitation: MIntRec2.0 CSV lacks `episode_id`/`scene_id`, so contiguous `Dialogue_id` blocks approximate episode-level isolation.
- **2-fps Short-Clip Fingerprint Patch (`fingerprint.py`):** Samples `<2s` utterance clips at 2 fps against 633 cached IntentBench fingerprints; 5-dialogue P1 smoke lifted `clip_coverage` from ~0.67 to **1.000** with 0 hits.
- **SIV-Bench Status:** Explicitly recorded as `sivbench_status: "unchecked"` (`leakage_check_status: "ib:...|siv:unchecked"`) because local `D:\dataset\SIV-Bench-missing\` has 0 video files.
- **Historical 117-QA `training_eligible=false` Provenance:**
  - Hardcoded `False` at V2 export (`tools/tqa_v2.py:904`).
  - Training loader behavior: `d:\omni_rsi\rl_train.py:114-115` skips `training_eligible != True` unless `--allow-ineligible` is passed (which the 2026-12-01 run used for 234 groups); `mounted.py:90` and `dataset.py:54` skip `training_eligible == False` unconditionally.
  - Real blocking conditions: (1) 0/117 human spot-check completed, (2) 113/117 partial 1-fps fingerprint coverage (`88/117 < 0.80`), (3) all 117 labeled `split="rl_train"` without val separation. **NEVER mechanically flipped to `true`** — cleared only via the 30-item stratified human spot-check (`tools/v3_spotcheck.py`) + full P1 2-fps fingerprint pass.

---

## 3. Dual-Mode Student Pilot & Training Experiment Interface (Interface Only — No GPU Execution)

### 3.1 Dual-Mode Student Pilot Contract (`pipeline.py:summarize_student_pilot_item`)
Must log **strictly separated** `direct` and `evidence` metrics per QA:
- `semantic_accuracy`, `strict_accuracy`, `format_valid_rate`, `pass_rate`, `reward_variance`, `blind_accuracy`.
- **Forbidden:** Mixing `direct` and `evidence` accuracies to judge a single GRPO group's difficulty.
- **Finite-Sample Caution:** All-correct (`k/k`) or all-wrong (`0/k`) at initial `k=4/mode` is tagged `all_correct_finite_sample` / `all_wrong_finite_sample` with `needs_adaptive_extra_sampling=true` (reserved adaptive hook up to `adaptive_max_k_per_mode=12`) rather than asserting true probability `1.0` or `0.0`.

### 3.2 Track B Main Controlled Training Interface (Implemented in Track B Only When GPU Approved)
Three comparable arms starting from the **verified historical Track B Mixed-GRPO checkpoint (`TB_R1_ckpt`)**, sharing identical RL dataset, reward function, evaluation protocol, and RL compute budget:
- **Arm A:** `TB_R1_ckpt → RL`
- **Arm B:** `TB_R1_ckpt → Format SFT → RL`
- **Arm C:** `TB_R1_ckpt → Mixed SFT → RL`

**Equal SFT Compute Control (Arm B vs Arm C):**
- Match **total supervised assistant tokens** AND **optimizer updates** (e.g., identical step count ~40 optimizer updates, matched token budget logged explicitly in `sft_budget_log.json`).
- **Evaluation Checkpoints:** Record full dual-mode (`direct` + `evidence`) + `blind` + `video_gain` metrics at **(1) Pre-SFT (`TB_R1_ckpt`)**, **(2) Post-SFT (plus Post-SFT Readiness Evaluation: `pass@1`, `pass@8`, `mixed_variance_rate`)**, and **(3) Post-RL**.
- **Strict Main-Control Rule:** Post-SFT Readiness Evaluation is diagnostic ONLY and **MUST NOT alter the RL dataset across Arms A/B/C** so comparisons remain strictly controlled. Adaptive post-SFT RL data selection is reserved for a separate follow-up experiment.

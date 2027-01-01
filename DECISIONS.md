# Frozen Decisions & Hard Constraints (Track B — Pipeline V3)

Authoritative source: `research/pipeline_v3_audit/PIPELINE_V3_FINAL_SPEC.md` and `configs/tqa_v3.yaml`.

## 1. Track & Model Isolation (Non-Negotiable)
- **Strict Track A / Track B Boundary:** Track B (`track_b_external_teacher`, `d:\rsi_mvp`) MUST NEVER write to `d:\omni_rsi`, inject V3 QAs/demos into Track A, consume live Track A Parent/Candidate checkpoints, or occupy Track A GPUs. Only read-only reuse of frozen `atoms_v1.json`, loaders, and eval protocols is permitted (`src/rsi_mvp/v3/config.py:assert_not_track_a`).
- **Locked Student Base:** `Qwen2.5-Omni-7B`.
- **Single Video Source (This Cycle):** MIntRec2.0 Train ONLY (`871` dialogues). Quality-first target band **650–800** total valid QAs — **never relax verification thresholds to hit counts**.
- **Safety Latches Default OFF:** `enable_paid_api: false`, `enable_gpu: false`, `allow_auto_flip_training_eligible: false` in `configs/tqa_v3.yaml`.

## 2. Data Protocol, Quotas & Pool Recovery
- **15 Mandatory Lineage Fields:** Every exported record (`rlvr_candidates.jsonl`, `sft_candidates.jsonl`, `val_candidates.jsonl`) must carry all 15 protocol/lineage fields (`src/rsi_mvp/v3/__init__.py`).
- **Independent RLVR vs SFT Admission (`verify.py:decide_v3`):**
  - `eligible_for_rl`: `qa_verified=true` (`tier ∈ {valid_strict, valid_standard}`). **A failed `evidence_demo` NEVER drops an otherwise valid RLVR QA** (`demonstration=""`, `eligible_for_sft=false`, `eligible_for_rl=true`).
  - `eligible_for_sft`: `qa_verified=true` AND `tier == "valid_strict"` AND S0 demo checks (`<=80` words, no option letters/line numbers/names/CoT boilerplate) AND S4 `demo_audit` all `"yes"`.
- **Fixed Batch-1 ATOMS Soft Quotas (`configs/tqa_v3.yaml`):** `intention 20%`, `emotion 20%`, `belief 15%`, `desire 10%`, `knowledge 10%`, `percept 10%`, `nonliteral_communication 10%`, `unmapped 5%` — soft targets only, decoupled from Track A.
- **No Label Leakage:** Raw MIntRec2.0 intent labels are restricted strictly to offline Registry retrieval ranking; never exposed to annot/card/generate/verify or copied as ATOMS Gold.
- **Tier R2 Hard Trial Cap:** `P7b_tier_r2_trial` is capped at **20** dialogues (`167` remain `P7b_tier_r2_deferred`) until Trial yield and `needs_prior_context` are audited.

## 3. Generation, Verification & Anti-Leakage Rules
- **D3 Structural Boundary (`evidence_gate.py`):** Admits structural opportunities only (`scene_verdict == "usable"` AND `verified_facts >= 2`, disjoint anchors, distractor fact availability); does not prove semantic correctness.
- **D5 Cascaded Verification (`S0 → S1 → S2 → S3 → S4`):**
  - `S0` deterministic precheck (`$0`); `S1` Q-only 2× (2/2 hit short-circuits and exports 20% sample to `qonly_rejected_audit_sample.jsonl`); `S2` selective transcript ablation 2× (T3b probes + 25% sampled AV items — explicitly measures **transcript sufficiency only**, NOT visual vs audio separation); `S3` blind video 1×; `S4` aligned V3 audit + `demo_audit`.
  - **Rewrite Cap:** `max_repairs = 1`, allowed ONLY on `["shortcut:", "locate:", "format:"]`, and MUST re-enter the full `S0 → S4` cascade independently.
  - **Clean Denominators:** `incomplete_call` is excluded from decided yield and repair-success rates.
- **Anti-Leakage & Historical 117-QA Lock:**
  - `62` fresh coarse dialogues are permanently locked to `val` (0 Round-1 `P1` dialogues in val; 0 cross-dialogue or cross-SHA overlaps).
  - Short `<2s` clips use 2-fps fingerprinting (`fingerprint.py`); SIV-Bench remains explicitly tagged `sivbench_status: "unchecked"` until media is verified.
  - Historical 117 V2 QAs (`training_eligible=false`) MUST NEVER be mechanically flipped to `true`; clearance requires `>=90%` gold agreement on the 30-item human spot-check + full P1 2-fps fingerprint pass.

## 4. Budget & Future GPU Training Controls
- **Track B Independent Budget Caps (`configs/tqa_v3.yaml`):** Pilot `$8` list / `700` calls; Global `$75` list / `6,000` calls; shared gateway quota floor `>= $50` remaining; T3b auto-pauses if Pilot T3b valid rate `< 20%`.
- **Dual-Mode Student Pilot & Controlled Arms A/B/C:** Never mix `direct` and `evidence` accuracy to judge a single GRPO group; tag finite-sample `k/k` or `0/k` instead of claiming probability `1/0`; Arm B vs Arm C must match supervised assistant tokens AND optimizer updates; Post-SFT readiness evaluation is diagnostic only and MUST NOT alter the RL dataset across Arms A/B/C.

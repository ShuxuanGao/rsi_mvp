# Multimodal Social Mind Data Pipeline V3 — Design Specification (Task D)

> **Design Date:** 2026-12-08  
> **Guiding Principle:** Maximize reuse of existing V2 (`d:\rsi_mvp`) and RSI (`d:\omni_rsi`) implementations. Add ZERO unnecessary agent layers or redundant LLM calls; replace heuristic/fragile steps with deterministic rules wherever possible; fix all V2 bugs identified in `CURRENT_PIPELINE_AUDIT.md`.

---

## 1. End-to-End V3 Architecture Overview

```mermaid
flowchart TD
    R["D1. Unified Video Registry (SQLite/JSONL, $0)"] --> RET["D2. Capability-Aware Retrieval (ATOMS v1 + Quota Targets, $0)"]
    RET --> |New Dialogue| ANN["Text Annotation (Reuse text_annot_v1 + Cache)"]
    RET --> |Cached Card Reuse: 264 Cards| EG
    ANN --> CARD["Evidence Card (Reuse tqa_card_v1 + Fixed Verdict Gate)"]
    CARD --> EG["D3. Evidence Gate -> QuestionOpportunity[] (Deterministic + Card Extraction, $0)"]
    EG --> |Rejected Opportunity| STOP0["Drop Early ($0 QA Gen Saved)"]
    EG --> |Valid Opportunity| GEN["D4. Skill & Mechanism-Conditioned QA Gen (tqa_generate_v3, 1-2 QAs/call)"]
    GEN --> V0["D5-S0. Deterministic Precheck ($0)"]
    V0 --> |Hard Format/Ref/Name| RW
    V0 --> |Pass| V1["D5-S1. Q-only Shortcut 2x (~$0.0086)"]
    V1 --> |2/2 Confident Hit| RW["Targeted Rewrite (Max 1 Attempt, Only Repairable Codes)"]
    V1 --> |Pass| V2["D5-S2. Selective Transcript Ablation (~$0.0046, ONLY if AV/T3b Claimed)"]
    V2 --> |T3b Fails AV Dep| REJ["Reject / Reassign to T3a (NO Rewrite)"]
    V2 --> |Pass or N/A| V3["D5-S3. Student-Condition Blind Video (~$0.0060)"]
    V3 --> |Anchor/Correctness Fail| RW
    V3 --> |Pass| V4["D5-S4. Aligned Evidence Audit (~$0.0120, Fixed Roles & ATOMS)"]
    V4 --> |Unsupported Evidence / Explicit| REJ
    V4 --> |Pass| EXP["Dedup + Balanced Export -> Candidate Pool"]
    RW --> |Re-enter Cascade at S0| V0
    EXP --> SP["D6. Local Student Pilot (k=8 Full Permuted + k=4 Blind, GPU Only, $0 API)"]
    SP --> SFT["Format / Evidence Demo / Boundary SFT"]
    SP --> RLVR["Moderate-Difficulty RLVR Pool"]
    SP --> REP["Replay / Holdout / Human Audit Queue"]
```

**What V3 Reuses Directly from V2 & RSI (No Rewrite Needed):**
- `d:\rsi_mvp\tools\tqa_v2.py`: `video()`, `utt_at()`, `precheck()`, `force_direct()`, `NetBreaker`, `discount_unbilled_dns()`, `student_blind()`, balanced export shuffling.
- `d:\rsi_mvp\tools\tqa_pilot.py`: `transcript_no_labels()`, `annot_check()`, `card_check()`, `blind_id()`, label-withholding assertion.
- `d:\rsi_mvp\src\rsi_mvp\teacher.py` & `cost.py`: `GeminiTeacher`, `Caller` content-hash cache, `CostLedger` (finally wired into V3!), `GatewayMeter`.
- `d:\omni_rsi\research\skill_annotation\ontology\atoms_v1.json`: Frozen 7-class ATOMS ontology.
- `d:\omni_rsi\providers.py` (`Models`) & `rl_train.py` (`prompt_text`, `parse_choice`, `video_input.py`): Local Qwen2.5-Omni Student Pilot inference.

---

## 2. D1. Video Registry (`建议新增`, Deterministic, `$0` API)

### 2.1 Motivation & Scope
In V2, dialogue state is scattered across 6 directories (`tqa_pilot_v1`, `tqa_scale_v1/batch_01`, `tqa_v2/{history,batch_01,batch_02,batch_03}`), causing separate cache trees, 100 stranded dialogues in `batch_03`, and 40 uncarded annotated dialogues. V3 unifies all video/dialogue assets into a single **Video Registry** (`outputs/tqa_v3/registry.sqlite` with deterministic JSONL snapshot `registry.jsonl`).

### 2.2 Registry Record Schema (One Row per Video Unit)

```json
{
  "unit_id": "mintrec2:train:d0111:full",
  "source_dataset": "mintrec2",
  "source_split": "train",
  "dialogue_id": 111,
  "window": {"kind": "full", "utt_start": 0, "utt_end": 11, "n_lines": 12, "max_gap_s": 4.2, "clip_total_s": 19.94},
  "show": "superstore",
  "n_speakers": 3,
  "video_sha256": "<sha256 of rendered 640x360 mp4 or null>",
  "rendered_video_path": "outputs/tqa_v2/videos/d111.mp4",
  "coarse_status": "pass",
  "recovery_tier": "none",
  "fingerprint": {"status": "no_overlap_found_partial", "clip_coverage": 0.833, "short_clip_2fps_checked": false, "hits": 0},
  "split_lock": "train",
  "split_lock_reason": "round1_rl_used",
  "cache_refs": {
    "text_annot": "outputs/tqa_pilot_v1/text_annot.jsonl#d111",
    "evidence_card": "outputs/tqa_pilot_v1/cards.jsonl#d111"
  },
  "evidence_summary": {
    "verdict": "usable",
    "n_candidate_points": 4,
    "n_verified_facts": 9,
    "n_dep_holds": 6,
    "n_confirmed_open": 1,
    "atoms_signals": ["intention", "emotion", "nonliteral_communication"],
    "used_anchor_utts": [[4, 5]]
  },
  "qa_inventory": {
    "total_generated": 2,
    "valid_strict": 1,
    "valid_standard": 0,
    "existing_qa_ids": ["tqa2-history-0111-q1"],
    "remaining_qa_capacity": 1
  },
  "cost_ledger": {"total_list_usd": 0.142, "total_actual_usd": 0.0355, "api_calls": 9}
}
```

### 2.3 Key Invariants Enforced by Registry
1. **Atomic Split Lock:** Once a `dialogue_id` (or `video_sha256`) enters `train` (e.g., all 106 Round-1 `P1` dialogues) or `train_val` (contiguous show-stratified ID blocks), no future QA from that dialogue can ever cross splits.
2. **Cross-Run Cache Resolution:** Resolves existing `text_annot` (350) and `evidence_card` (264) across `tqa_pilot_v1`, `tqa_scale_v1`, and `tqa_v2` before issuing any API call.
3. **Batch Reservation & Release:** Replaces V2's brittle `used_dialogues()` glob (`tqa_v2.py:585-593`). If a batch aborts before annotation (like `batch_03`), un-annotated reservations automatically revert to `available` instead of stranding 100 dialogues.

---

## 3. D2. Capability-Aware Retrieval (`建议新增`, Zero Incompatible Ontologies)

### 3.1 Canonical Ontology: Reuse Frozen ATOMS v1 (`atoms_v1.json`)
V3 **forbids creating a new incompatible ontology**. It adopts `d:\omni_rsi\research\skill_annotation\ontology\atoms_v1.json` directly:
- **7 Canonical ATOMS Skills (`primary_skill` + multi-label `skills[]`):**
  1. `intention` (goals, plans, motivations, reasons for acting — absorbs committed-plan side of V2 `social_goal`)
  2. `emotion` (affective state, emotional reaction, concealment, development)
  3. `desire` (wants, preferences, wishes to avoid — absorbs preference/want side of V2 `social_goal`)
  4. `belief` (what an agent takes to be true/false, mistaken assumptions, belief-driven action)
  5. `knowledge` (who knows/learned/lacks information)
  6. `percept` (what an agent witnessed, saw, heard, or failed to notice)
  7. `nonliteral_communication` (sarcasm, irony, joking, teasing, white lies, literal vs intended mismatch)
- **Allowed Non-Category Status:** `unmapped` (explicitly allowed for factual/referential cross-turn T2 questions that test pronoun/reply grounding without a mental-state target — **immediately eliminating the 35/51 false `tom:capability_mismatch` rejections caused by V2 forcing a mental-state label onto non-ToM T2 questions!**).

### 3.2 Orthogonal 3-Axis Retrieval Mapping: `Skill → Evidence Requirement → Question Mechanism → Video Candidate`

| Target ATOMS Skill (Priority from IntentBench Profile) | Required Evidence in Video / Card | Best Question Mechanisms (D4) | Deterministic / Metadata Retrieval Signals (from Registry + Text Annot + Card; Labels Never Exposed to Annotator!) |
|---|---|---|---|
| **`emotion`** (High Priority — Qwen3 Pilot 57.5%) | Observable affect shift / vocal tone / facial reaction + triggering turn (`≥2` cues) | `Mental State Swap`, `Causal Swap`, `Answer Misalignment` | Card `entries[].inferred_state.type == "emotion"` (339 ready!); `dependencies[].type == "reaction"`; MIntRec retrieval prior: `Complain, Praise, Comfort, Care, Apologise` |
| **`nonliteral_communication`** (Highest Priority — Qwen3 Pilot 42.9%) | Literal words conflict with prosody/face/context (`confirmed_open` OR cross-turn irony) | `Mental State Swap` (`transcript_reading` distractor), `Minimal Contrastive Pair` | Card `confirmed_open` (`nonverbal/both`: 250 ready!) + `sarcasm_spelled_out_at == []`; MIntRec retrieval prior: `Taunt (184), Joke (85), Flaunt (63)` |
| **`belief`** (High Priority — Qwen3 Pilot 66.7%) | Character states/acts on a proposition that differs from another character's view or scene fact | `Mental State Swap`, `Entity Swap`, `Partial Evidence` | Card `entries[].inferred_state.type == "belief"` (278 ready!); `dependencies[].type == "knowledge_update"`; MIntRec prior: `Doubt (473), Confirm, Oppose` |
| **`intention`** (Maintain — Qwen3 Pilot 76.5%, V2 over-represented) | Action/utterance driven by a multi-turn plan or interpersonal objective | `Answer Misalignment`, `Causal Swap`, `Temporal Swap` | Card `entries[].type ∈ {intention, social_goal}` (613 ready!); `events ≥ 4`, `dependencies[].type == "cause"` |
| **`desire`** (Fill Gap — 0 in V2) | Conflicting wants/preferences across turns or speakers | `Mental State Swap`, `Entity Swap` | Card `entries[].type == "social_goal"` with preference/avoidance verbs; MIntRec prior: `Refuse, Invite, Ask for help, Prevent` |
| **`knowledge` / `percept`** (Fill Gap — 4 in V2) | Info asymmetry (someone overhears, enters late, learns a fact, fails to see/hear) | `Entity Swap`, `Temporal Swap`, `Minimal Contrastive Pair` | `dependencies[].type == "knowledge_update"`, `n_speakers ≥ 3`, card `in_scene_facts` with `looks/overhears/enters/leaves` |
| **`unmapped`** (Capped ≤10%, Cross-Turn Grounding Only) | Multi-turn referent / reply / causal link across ≥2 speakers | `Temporal Swap`, `Entity Swap` | `dependencies[].type ∈ {reference, reply}` with `|from - to| ≥ 2` |

> **Label Leakage Firewall:** MIntRec native intent labels are used ONLY inside the offline Registry retrieval index to prioritize which unused dialogues to fetch next — they are **NEVER** passed into `text_annot`, `tqa_card`, `tqa_generate`, or verifiers (preserving V2's runtime label-leak assertion in `tqa_pilot.py:272`).

---

## 4. D3. Evidence Gate: Scene Card → Verifiable `QuestionOpportunity` (`修改/增强`)

### 4.1 Fixing V2's Scene-Level Bottleneck
In V2, `tqa_generate_v2` received the entire raw Evidence Card and invented questions freely, leading to: (a) 0% card-level rejection (`tqa_v2.py:639` `and` bug), (b) questions targeting weak/explicit moments (`tom:explicit_statement`: 14), and (c) inability to mine multiple non-overlapping questions per card.

V3 introduces a **deterministic zero-cost Evidence Gate** (`extract_opportunities(card, text_annot, dialogue_meta, existing_qas)`) that converts a Scene-level Evidence Card into explicit, ranked **`QuestionOpportunity`** objects *before* paying for QA generation.

### 4.2 `QuestionOpportunity` Schema & 7-Criterion Admission Checklist

Every `QuestionOpportunity` must pass all 7 deterministic/card-grounded checks before entering `D4 QA Generation`:

| # | Required Criterion | Deterministic / Card-Level Gate Rule | Failure Action |
|---|---|---|---|
| 1 | **Sufficient Evidence** | ≥2 verified observations/facts from the card (`verified == true` or `entries[].observations`), spanning ≥2 turns OR ≥2 modalities (`speech_content`, `prosody`, `face`, `gesture_body`). | Drop opportunity (`$0` spent) |
| 2 | **Unique Verifiable Answer** | Source card entry has `confidence ∈ {high, medium}` AND every `competing_interpretation` has `ruled_out_by != "not excluded"`. | Drop opportunity |
| 3 | **Plausible Distractor Material** | Card provides ≥3 verified `in_scene_facts` / alternative speakers / alternative moments / `competing_interpretations` from the *same scene* to construct grounded distractors (prevents weak fabricated distractors that cause Q-only shortcuts!). | Drop if `<3` verified scene facts/alternatives |
| 4 | **Clear Person & Event Anchors** | Target `anchor_utts` have visible person descriptors in `card.entries[].person` (not generic unlabeled speaker) and distinct event/action anchor; disjoint (`overlap < 0.5`) from `registry.used_anchor_utts`. | Drop / merge duplicate anchor |
| 5 | **Target ATOMS Skill Binding** | Explicitly binds `target_atoms_skill ∈ ATOMS_V1 ∪ {unmapped}` + compatible `question_mechanism` from D2 mapping table. | Re-route to valid mechanism |
| 6 | **Modality Dependency Tag** | Pre-tags expected modality: `av_required` (if `confirmed_open` with `kind ∈ {nonverbal, both}` OR visual-only `added_from_clips` fact is decisive) vs `dialogue_contextual` (if multi-turn speech + visual anchoring). | Governs whether D5-S2 runs Transcript Ablation |
| 7 | **Gap & Lore Independence** | `card.scene_verdict == "usable"` (**fixing `tqa_v2.py:639` `and` → `or`!**), `text_annot.flags.show_knowledge_needed == False`, `anchor_utts` not adjacent to an unbridged gap (`>15s` in window), and `needs_prior_context == False` on `anchor_utts`. | Hard reject opportunity |

**Immediate Impact:** On the 264 existing cards, this deterministic gate costs **`$0`** and filters the 921 raw `candidate_points` down to high-confidence, well-anchored opportunities with verified distractor pools *before* spending `$0.0385` per `tqa_generate` call.

---

## 5. D4. Skill-Conditioned QA Generation & T3 Re-Entry Protocol (`修改/增强`)

### 5.1 Seven Structured Question & Distractor Mechanisms

Instead of V2's generic T1/T2 prose prompts, `tqa_generate_v3` receives 1–2 pre-screened `QuestionOpportunity` objects from D3, each pinned to a specific `(target_atoms_skill, question_mechanism)` and a list of verified scene facts:

| Mechanism | Target Failure Mode Attacked | Construction Rule for Generator (`tqa_generate_v3.md`) | Distractor Role Tag (Aligned with V3 Audit!) |
|---|---|---|---|
| **1. `Answer Misalignment`** (Evolved V2 T1) | `option_shortcut` (117/318 IntentBench errors!) | Ask *why* or *what motive/state* drives a moment; include ≥2 distractors that are **verified true facts of the scene** that do NOT answer the asked question. | `true_fact_wrong_reason` |
| **2. `Entity Swap`** | Speaker/addressee confusion (`event_tracking`) | Bind a true mental state, action, or belief from **Person B** onto **Person A** (the target person), or swap addressee vs bystander. Requires ≥2 active speakers in card. | `wrong_person` |
| **3. `Temporal Swap`** | Turn-order & state-update confusion | Bind a mental state or event that is **true at an earlier or later moment** in the same scene onto the asked moment (ideal for emotion/belief shifts). | `wrong_time` |
| **4. `Causal Swap`** | Spurious causal attribution (`social_causality`) | Present another **real verified event** in the scene as the cause/trigger of the target remark/reaction when the actual cause is a different turn. | `wrong_cause` |
| **5. `Mental State Swap`** | Confusing adjacent ToM states (e.g., embarrassment vs anger, genuine worry vs playful teasing) | Construct distractors of the **exact same ATOMS grain and psychological depth** as the correct option (e.g., all 4 options are plausible hidden motives or all 4 are emotions), each ruled out by a cited observation. | `wrong_mind` |
| **6. `Partial Evidence`** | Jumping to conclusions from 1 turn (`single_utterance_inference`) | Require combining ≥2 non-adjacent turns (or cue A + reaction B); construct ≥1 distractor that is **fully consistent with Turn A alone** but refuted by Turn B. | `partial_evidence_trap` |
| **7. `Evidence-Grounded Minimal Contrastive Pair`** | Language/prior shortcuts (inspired by MVP `2506.09987`) | On rich dialogues (`≥12` turns, `≥2` distinct moments with contrasting states/speakers), generate a **linked pair** `(q1, q2)` with `pair_id`: near-identical stem frame targeting two contrasting moments/speakers whose options overlap symmetrically so a text-only solver cannot pick one over the other without watching. *(Restricted to ≤15% of pool in Pilot to measure ROI before scaling!)* | `contrastive_pair` (metadata `pair_id`) |

### 5.2 Anti-Shortcut Upstream Constraints (Targeting Q-only Failure Drop from 59.7% → <25%)
Why did 59.7% of V2 verification runs fail Q-only? Auditing rejected items shows three recurring generator habits: (1) **depth asymmetry** (correct answer is psychologically nuanced while distractors are literal/shallow), (2) **stem-clue leakage** (stem quotes a revealing phrase or describes the cause), and (3) **generic fabricated distractors** unrelated to the scene.
`tqa_generate_v3` fixes this upstream by:
- Requiring **symmetric option frames** (all 4 options start with identical syntactic framing and same abstractness level);
- Passing D3's exact **verified scene-fact list** and requiring ≥2 distractors to cite concrete `fact_ids` from the scene (no generic filler distractors);
- Adding a **brief 1–2 sentence student-compatible `evidence_demo`** field (strictly grounded in `observations`, NO option letters, NO line numbers, ≤60 words) alongside `evidence[]` so verified questions can directly supply clean SFT demonstrations without a separate Teacher API call!

### 5.3 Quantitative Re-Entry Conditions for T3 Social Mind

V1 paused T3 because 29/33 `T3b_nonverbal_mind` items were transcript-sufficient (`87.9%` failure). V3 splits T3 cleanly and sets strict quantitative gates before scaling:
- **`T3a_contextual_mind` (Re-enabled immediately under ATOMS `belief / knowledge / emotion / nonliteral_communication`):**
  - **Condition:** Multi-turn contextual inference (`≥2` turns, `≥2` speakers) where NO single line states the answer verbatim, even if the full transcript + AV supports it (`transcript_sufficient` is logged as metadata, NOT a hard reject). Uses `Partial Evidence` & `Mental State Swap`.
- **`T3b_nonverbal_mind` (Conditional Pilot Re-Entry ONLY — Max 15–20 Candidates in Pilot):**
  - **Entry Gate 1 (Card-level):** Must have `text_reading_check.verdict == "confirmed_open"` with `kind ∈ {"nonverbal", "both"}` AND `text_annot.flags.laugh_track_only_cue == False` AND `utt not in sarcasm_spelled_out_at`.
  - **Entry Gate 2 (Distractor Rule):** Must include an explicit `transcript_reading` distractor (the literal word-only reading) that is genuinely plausible from the transcript alone.
  - **Exit Gate (Empirical Modality Ablation in D5-S2):** MUST fail **Transcript-Only ablation** (0/2 or ≤1/2 low-conf correct) AND pass **Student-Condition Blind AV** (`answer == gold`, `anchor == unique`).
  - **Auto-Pause Rule:** If T3b valid yield in Pilot is `<20%` (`<3/15` valid after D5-S2), freeze T3b on MIntRec2.0 sitcoms (confirming sitcom scripts carry too much verbal redundancy) and route those `confirmed_open` opportunities into `T3a_contextual_mind` instead — zero wasted quota!

---

## 6. D5. Cascaded Verification & Failure Routing (`修改/增强`)

### 6.1 Low-to-High Cost Cascade (Eliminating V2's 47.8% Verification Waste)

| Stage | Verifier | Cost (List / Call) | Trigger Condition | Pass Rule |
|---|---|---:|---|---|
| **S0. Deterministic Precheck** | Code (`precheck` + `format` + `evidence` + `jaccard`) | **$0.0000** | 100% of generated/rewritten items | Zero `locate:internal_reference`, `format:character_name`, `format:option_length_ratio (>1.4×)`, `format:paraphrase_options (≥0.7)`, `depth:single_evidence`, `duplicate (>0.45 same-dlg / >0.60 global)` |
| **S1. Q-only Shortcut** | `gdqa_text_qonly` (2 runs, shuffled options) | **$0.0086** (2× $0.0043) | Passes S0 | **Strict:** 0/2 confident correct (`med/high`). **Standard:** ≤1/2 confident correct. **Hard Fail:** 2/2 confident correct → **STOP CASCADE IMMEDIATELY (save $0.0180!)** |
| **S2. Selective Modality Ablation** | `text_transcript` (2 runs, transcript + Q + options, NO video/audio) | **$0.0046** (2× $0.0023) | Passes S1 **AND** (`target == T3b` OR `claimed_modality ∈ {visual_needed, audio_needed, audio_visual}` on a 25% stratified audit sample) | For `T3b`: hard fail if 2/2 confident correct (`T3b:transcript_suffices`). For T1/T2/T3a: record empirical `modality_verified ∈ {text_sufficient, av_required}` metadata without rejecting valid multi-turn dialogue questions! |
| **S3. Multimodal Student-Condition Blind** | `student_blind_v2` (1 run, concatenated `d<did>.mp4` ONLY) | **$0.0060** | Passes S1 (& S2 if triggered) | `answer == gold`, `anchor == "unique"`, `answerable_from_video == True`, `other_defensible_options == []`. **Hard Fail → STOP BEFORE AUDIT (save $0.0120!)** |
| **S4. Aligned Evidence Audit** | `tqa_audit_v3` (**fixed** from `gdqa_audit_v1`!) | **$0.0120** | Passes S3 | Fixes BOTH V2 bugs: (1) checks exact V3 distractor roles (`true_fact_wrong_reason`, `wrong_person`, `wrong_time`, `wrong_cause`, `wrong_mind`, `transcript_reading`, `partial_evidence_trap`), (2) audits against **ATOMS v1 + `unmapped`** (multi-label match: pass if generator `primary_skill ∈ auditor.skills` — no more folk-psych synonym kills!). Also verifies `evidence_demo` faithfulness to clips! |
| **S5. Independent Secondary Check (Selective)** | Independent verifier / second model or human spot-check | **$0** (human) or selective | ONLY on: (a) 100% of `train_val` (80–120 QAs), (b) 100% of `SFT` candidates with Student `p̂ = 0`, (c) 15% stratified audit sample of `RLVR` | Confirms gold answer & zero leakage before setting `training_eligible = true` |

### 6.2 Explicit Failure-to-Action Routing Matrix (`Accept / Rewrite / Reassign / Reject`)

Never waste a `$0.030` rewrite call on unrepairable evidence or non-ToM defects!

| Failure Code(s) | Route Action | Max Attempts | Rationale |
|---|---|---:|---|
| No hard fails (`0/2` Q-only conf) | **Accept (`valid_strict`)** | 0 | Eligible for SFT / RLVR / Val |
| No hard fails (`1/2` Q-only conf) | **Accept (`valid_standard`)** | 0 | Eligible for RLVR ONLY if Student Pilot `p_blind ≤ 0.25` (NOT for Val or SFT!) |
| `locate:internal_reference`, `format:character_name`, `format:option_length_ratio`, `format:paraphrase_options` | **Rewrite (S0 → S0)** | 1 | Pure surface/format defect; cheap text-only fix before any paid verification |
| `shortcut:question_options_only` (sole fail at S1) | **Rewrite (`stem_and_options`, S1 → S0)** | 1 | Historically 37.2%–43.5% repair success; cascade avoids wasted video calls on attempt 0 |
| `locate:anchor_not_found`, `locate:anchor_several_candidates`, `format:identity_ambiguous` | **Rewrite (`stem_only`, S3 → S0)** | 1 | Stem locating ambiguity; fixable using card visual descriptors |
| `T3b:transcript_suffices` (at S2) | **Reassign (`T3b → T3a_contextual_mind`) OR Reject** | 0 | If multi-turn (`≥2` turns) & passes S3/S4, re-label as `T3a` (`dialogue_contextual`); if single-turn, **Reject** (do NOT rewrite!) |
| `correctness:blind_disagrees`, `correctness:other_option_defensible` | **Reject** (unless sole minor phrasing ambiguity in Pilot audit) | 0 | V2 audit showed `0/2` repair success on `blind_disagrees` in `batch_01`; usually reflects genuinely ambiguous scene evidence |
| `evidence:claim_unsupported`, `gap:audit`, `outside_knowledge:show`, `tom:explicit_statement`, `tom:label_classification`, `correctness:answer_not_unique` | **Reject Immediately** | 0 | Fundamental evidence/scene defect — rewriting text cannot invent video evidence |
| `verify:incomplete` / network error | **Defer (`incomplete_call`)** | Retry stage | Never counted as quality reject; never triggers rewrite |

---

## 7. D6. Student Pilot & Post-Verification Data Partitioning (`建议新增`, Local GPU Only, `$0` API)

### 7.1 Local Execution Protocol (Reusing `d:\omni_rsi` Inference Stack)
Reuse `d:\omni_rsi\providers.py` (`Models` loading the Round-1 RL Qwen2.5-Omni checkpoint + adapter), `d:\omni_rsi\video_input.py` (`build_inputs`, `nframes=64, max_pixels=200704, fps=4, use_audio_in_video=True`), and `d:\omni_rsi\rl_train.py` (`prompt_text`, `parse_choice`).
For every API-verified candidate QA (never touching held-out `IntentBench` or `MIntRec dev/test`):
- **Full Multimodal Rollouts (`k = 8`, `temperature = 0.8`, `top_p = 1.0`, matching `rl_train.py`):**
  - 4 rollouts under original option order (`order_0`) — 2 in `direct` mode (`max_new_tokens=8`), 2 in `evidence` mode (`max_new_tokens=128`);
  - 4 rollouts under cyclic-permuted option order (`order_1`, shifted by +2 positions) — 2 in `direct` mode, 2 in `evidence` mode.
- **Blind Text-Only Control Rollouts (`k = 4`, `video = None`, `temperature = 0.8`, `direct` mode):**
  - 2 under `order_0`, 2 under `order_1` (directly measures *the actual student's* language shortcut rate `p_blind`!).

### 7.2 Mandatory Logged Metrics per Item
1. `semantic_correctness`: Fraction of rollouts selecting gold answer (`p_full` overall, `p_direct`, `p_evidence`, `p_blind`, and `video_gain = p_full - p_blind`).
2. `format_validity`: Strict `parse_choice(text, mode) is not None` rate separately for `direct` (`fmt_direct`) and `evidence` (`fmt_evidence`).
3. `pass_rate` ($\hat{p}$): Empirical full-input pass rate across $k=8$ rollouts (`0/8` to `8/8`) plus unbiased `pass@8` indicator (`1[hits >= 1]`).
4. `wrong_option_distribution`: Histogram of which distractor role (`true_fact_wrong_reason`, `wrong_person`, `wrong_time`, `wrong_cause`, `wrong_mind`, `transcript_reading`) captured student errors — feeds directly back into Batch 02 generation quotas!
5. `option_permutation_consistency`: `|p(order_0) - p(order_1)|` and letter-position bias rate.
6. `reward_variance`: Empirical GRPO group variance $\text{Var}(r) = \frac{1}{k}\sum(r_i - \bar{r})^2$ (identifying items with non-zero GRPO gradient).

### 7.3 Deterministic Student Pilot Routing Rules

| Pilot Bucket | Exact Routing Criteria | Downstream Destination | Why |
|---|---|---|---|
| **1. `Reject / Shortcut-Pruned`** | `p_blind ≥ 0.75` OR (`p_full - p_blind ≤ 0.0` AND `p_full ≥ 0.50`) | **Reject** (do NOT train) | Student already solves it via text prior without watching video (`VETO` / `MovieRecapsQA` guard) |
| **2. `Human Gold Audit → Boundary-case SFT`** | `p_full == 0.0` (0/8 correct) AND `fmt_direct ≥ 0.5` | **Spot-check gold first** → if confirmed valid, route to **Boundary-case SFT** (or hard-demo Mixed GRPO) | `p̂ = 0` yields zero GRPO advantage (`rl_train.py:204`), and may indicate either an ambiguous label (must check!) or a genuine capability blind spot requiring SFT demonstration |
| **3. `Format SFT`** | `fmt_evidence < 0.75` OR `fmt_direct < 0.90` (even when `p_direct > 0`) | **Format SFT** pool | Fixes structural parsing errors (`-0.1` penalty in `rl_train.py:196`) before Round 2 RL |
| **4. `Evidence Demonstration SFT`** | `0 < p_full ≤ 0.50` AND `video_gain ≥ 0.25` AND `quality_tier == "valid_strict"` AND passes CPU Route-Diversity selector | **Evidence Demo SFT** pool (150–250 total SFT target, stratified by ATOMS skill) | Teaches concise multimodal cue→state reasoning on genuinely visual/audio-grounded items where the student is near the boundary (`2609.33780`) |
| **5. `RLVR (Primary Round 2 Pool)`** | `0.125 ≤ p_full ≤ 0.875` (`1/8` to `7/8` hits), `reward_variance > 0`, `video_gain > 0`, disjoint dialogues from SFT & Val | **Round 2 RLVR** (`500–800` target) | Maximum non-zero GRPO advantage without stalling (`2506.05316` DOTS / `2503.14476` DAPO) |
| **6. `Replay` (Anti-Forgetting)** | `p_full == 1.0` (`8/8` hits) AND `p_blind ≤ 0.25` AND `perm_diff ≤ 0.25` | **10–15% Replay Slice** (cap low; remainder to **Holdout**) | Retains learned skills without wasting 80% of GRPO steps on zero-variance trivial items |
| **7. `Independent Train-Side Val`** | Pre-locked contiguous `dialogue_id` blocks per show (NOT seen in Round 1 RL or SFT/RLVR Train), `valid_strict` + 100% human-verified | **Train-Side Val** (`80–120` QAs) | Clean model selection & `video_gain` monitoring completely isolated from `IntentBench` test |

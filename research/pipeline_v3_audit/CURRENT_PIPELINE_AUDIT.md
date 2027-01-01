# Current Pipeline Audit (Pipeline V2 Full Audit)

> **Audit Date:** 2026-12-08  
> **Scope:** Read-only code & data audit of the MIntRec2.0 Multimodal Social Mind Data Pipeline V2 (`d:\rsi_mvp`) and its V1 predecessors.  
> **Guardrails Verified:** Zero edits to original code/data; zero API calls; zero GPU usage.

---

## 1. Pipeline Location & Implementation Status Matrix

The actual MIntRec2.0 V2 data production pipeline resides under `d:\rsi_mvp` (specifically orchestrated by `tools/tqa_v2.py`, importing read-only helpers from `tools/tqa_pilot.py`, `tools/gdqa_pilot.py`, and `src/rsi_mvp/`). Training consumption resides separately under `d:\omni_rsi`.

| Subsystem | Actual File Path & Key Symbols | Status | Audit Verdict |
|---|---|---|---|
| **V2 Orchestrator** | `d:\rsi_mvp\tools\tqa_v2.py` (`cmd_history`, `cmd_batch`, `cmd_auto`, `cmd_export`, `cmd_stats`, `cmd_progress`) | **已实现** | Clean CLI, resumable `attempts.jsonl`, direct-network bypass; contains `cmd_stats()` miscounting bug on `incomplete_call` and `batch_03` stranding risk |
| **V2 Config** | `d:\rsi_mvp\configs\tqa_v2.yaml` | **已实现** | Clear parameters; `min_quota_remaining_usd: 5.0` is too low for shared-key safety |
| **Video Concatenation** | `d:\rsi_mvp\tools\tqa_v2.py:202-243` (`video()`, `utt_at()`) | **已实现** | Deterministic `ffmpeg` 640×360 / 25fps / CRF 26 + 0.5s black+silent gap; writes private `d<did>.json` segment index |
| **Coarse Filtering & Stratified Sampling** | `d:\rsi_mvp\tools\tqa_pilot.py:104-222` (`mintrec_by_dialogue`, `coarse_pool`, `stratified`, `fingerprint`, `cmd_select`) | **已实现** | Deterministic, fast; discards 327/871 train dialogues including 20 intact >22MB dialogues & 158 windowable gap dialogues |
| **Text Annotation (Label-Free)** | `d:\rsi_mvp\tools\tqa_pilot.py:226-285` (`transcript_no_labels`, `annot_check`, `cmd_annotate`); `prompts/text_annot_v1.md` | **已实现** | Properly withholds MIntRec intent labels (`intent_labels_withheld.json`) with runtime assertion (`tqa_pilot.py:272`) |
| **Task Assignment** | `d:\rsi_mvp\tools\tqa_pilot.py:289-348` (`open_moments`, `scores`, `cmd_rank`); `tools/tqa_v2.py:602-623` (`assign_targets`) | **部分实现** | V2 drops V1's T3 and targeted/random split; assigns T1/T2 50/50 by eligibility only; no ATOMS skill awareness |
| **Evidence Card** | `d:\rsi_mvp\tools\tqa_pilot.py:357-432` (`card_inputs`, `card_check`, `cmd_cards`); `prompts/tqa_card_v1.md` | **部分实现** | High-value asset (264/264 cards `usable`, 921 `candidate_points`), but `scene_verdict` gate is bypassed (`tqa_v2.py:639`) and cards are not reused across questions |
| **QA Generation (T1/T2/T3)** | `d:\rsi_mvp\tools\tqa_v2.py:626-665` (`generate_v2`), `prompts/tqa_generate_v2.md`; `tools/tqa_pilot.py:436-540` (`TARGET_BLOCKS`, `gen_check`) | **部分实现** | T1/T2 implemented in V2 with natural-language locating; T3 paused after V1 89.2% transcript-sufficiency failure; high Q-only shortcut rate (59.7% of verification runs) |
| **Code Pre-check** | `d:\rsi_mvp\tools\tqa_v2.py:247-287` (`internal_refs`, `speaker_names`, `precheck`) | **已实现** | Fast deterministic guard against line numbers, timestamps, evidence IDs, character names; skips paid verification when hard precheck fails (`tqa_v2.py:480`) |
| **Verification (Q-only, Blind, Audit)** | `d:\rsi_mvp\tools\tqa_v2.py:291-315` (`student_blind`, `verify`); `tools/gdqa_pilot.py:323-373` (`text_only`, `audit`) | **部分实现** | **Non-cascaded** (runs expensive video calls even after Q-only fails 2/2); **schema bug** (`gdqa_audit_v1.md` audits old GDQA distractor role names instead of TQA role names); no modality ablation |
| **Rewrite & Re-verification** | `d:\rsi_mvp\tools\tqa_v2.py:330-361, 400-498` (`rewrite`, `repairable`, `feedback_for`, `process_item`); `prompts/tqa_rewrite_v2.md` | **已实现** | Effective for Q-only shortcuts (37.2% new repair success, 53.8% history); never retries unrepairable `tom:*` or `evidence:*` |
| **Decision & Tiering** | `d:\rsi_mvp\tools\tqa_v2.py:365-397` (`decide`) → `tqa_pilot.py:578-617` → `gdqa_pilot.py:478-590` | **部分实现** | Split across 3 nested files (hard to maintain); `tom:capability_mismatch` kills valid T2 questions because generator is forced to pick 1 of 5 folk-psych labels |
| **Dedup & Export** | `d:\rsi_mvp\tools\tqa_v2.py:866-924` (`cmd_export`) | **已实现** | Content-word Jaccard >0.6 dedup; balanced A/B/C/D answer shuffling; exports `rlvr_train.jsonl` + per-item `audit/*.json`; all 117 items remain `training_eligible: false` |
| **API Caller, Cache & Cost** | `d:\rsi_mvp\src\rsi_mvp\teacher.py`, `cost.py`; `tools/tqa_v2.py:72-167` (`NetBreaker`, `force_direct`, `discount_unbilled_dns`) | **部分实现** | Strong content-hash caching & direct-HTTP fix; `CostLedger` (`cost.py:103`) is **NOT wired into `tqa_v2.py`** (uses ad-hoc `requests.jsonl` + overlapping `GatewayMeter` snapshots) |
| **Video Registry & Student Pilot** | — (partially in `d:\omni_rsi\pipeline.py:188-196`) | **未实现** (in V2 data pipeline) | **建议新增** for V3 |

---

## 2. Stage-by-Stage Code Audit

### 2.1 Data Organization & Video Concatenation Protocol

- **Raw Source:** `D:\dataset\MIntRec2.0\reports\annotation_audit\merged_annotations.csv` (15,040 utterances across 1,245 dialogues; media stored across `data/` [10,000 MP4s] and `data01/` [5,040 MP4s]).
- **Teacher Multimodal Input (Card / Generation / Audit):** `gdqa_pilot.py:66-85` (`dialogue()`) passes **individual per-utterance MP4 clips** as separate `Media("video", path, "video/mp4", label=...)` attachments, interleaved with line labels and a full transcript formatted as `{utt} | {start}-{end} | {gap:+.2f}s | {speaker} | {text}`.
- **Student / Student-Blind Video Protocol (`tqa_v2.py:202-235`, `video()`):**
  - Re-encodes each utterance clip with `ffmpeg`: `scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,fps=25,format=yuv420p`, H.264 (`libx264 -preset veryfast -crf 26`), AAC `44100 Hz` stereo `96 kbps`.
  - Inserts a `0.5s` black + silent separator (`color=black` + `anullsrc`) between consecutive utterances to explicitly signal temporal discontinuities (clips are non-continuous in MIntRec2.0).
  - Writes `outputs/tqa_v2/videos/d<did>.mp4` (198 videos currently rendered) and internal metadata `d<did>.json` storing exact `segments: [{utt, start_s, end_s}]` for `utt_at()` reverse-mapping (`tqa_v2.py:237-243`, tolerance `0.5s` for `relied_on`, `1.0s` for `anchor_time_s`).
  - **Strength:** Completely eliminates the V1 train/test mismatch where V1 exposed `line N` numbers in stems. The student sees ONLY one concatenated video with audio, the question, and 4 options.

### 2.2 Coarse Filtering Rules & Exact Rejection Causes

Implemented in `tools/tqa_pilot.py:115-136` (`coarse_pool`) using thresholds from `configs/tqa_pilot_v1.yaml:11-13`:
1. `did not in exclude_dialogues` (17 prior-pilot dialogues: 12 from `gdqa_pilot_v1`, 5 from `local_m2_v1`/`smqa_v1`).
2. `6 <= len(v) <= 25` (`min_lines: 6`, `max_lines: 25`).
3. `len({speaker_name}) >= 2` (`min_speakers: 2`).
4. `max(start_s[i+1] - end_s[i]) <= 15.0` (`max_gap_s: 15.0`).
5. `sum(video_dur_s) <= 80` (`max_clip_total_s: 80`) and all files exist on disk.
6. `sum(file_size) / 1e6 <= 22` (`max_request_mb: 22`).

**Exact Ground-Truth Audit on All 871 Train Dialogues (`merged_annotations.csv`):**
- Total `train` dialogues: **871** (9,989 utterances; Superstore 544, Friends 186, BigBang 141).
- Pass coarse rules **ignoring** `exclude_dialogues`: **559**.
- Pass coarse rules **applying** `exclude_dialogues` (17 prior-pilot IDs, 15 of which pass coarse rules): **544** (matches historical report exactly).
- **All-Reasons Rejection Counts (non-exclusive across the 327 rejected dialogues):**
  - `max_gap > 15s`: **220** (184 rejected *solely* for `max_gap`)
  - `too_few_lines < 6`: **76** (61 solely)
  - `request_mb > 22 MB`: **34** (20 rejected *solely* because raw 1080p clip sizes > 22 MB!)
  - `clip_total > 80s`: **28** (4 solely)
  - `too_many_lines > 25`: **25** (0 solely; always co-occurs with duration/MB/gap)
  - `exclude_dialogues`: **17** (15 pass all structural rules)
  - `single_speaker < 2`: **1** (`d381`)
  - `missing_video_file`: **0**

**Key Structural Finding:** Checking raw 1080p clip size (`max_request_mb: 22`) only mattered because Teacher API calls sent raw un-transcoded clips inline via base64. Re-encoding to 640×360 CRF 26 shrinks a 24 MB dialogue to ~2–3 MB, making those 20 `request_mb`-only dialogues trivially recoverable without altering scene content.

### 2.3 Text Annotation Prompt, Schema & Caching

- **Prompt:** `prompts/text_annot_v1.md`; **Schema:** `schemas/text_annot_v1.schema.json`; **Driver:** `tqa_pilot.py:254-285` (`cmd_annotate`).
- **Input:** Transcript without MIntRec intent labels (`transcript_no_labels`, `tqa_pilot.py:226-233`), explicitly asserted label-free (`tqa_pilot.py:272`). Withheld labels are saved separately in `intent_labels_withheld.json`.
- **Output Schema:**
  - `lines[]`: `{utt, text_reading, state_type, confidence, alternatives[], settled_by_later_line, needs_prior_context}`
  - `dependencies[]`: `{from_utt, to_utt, type ∈ {reply, reference, cause, knowledge_update, reaction}, what}`
  - `events[]`: `{utt, fact, actor}`
  - `flags`: `{show_knowledge_needed, laugh_track_only_cue, sarcasm_spelled_out_at[]}`
- **Validation (`annot_check`, `tqa_pilot.py:236-251`):** Verifies exact utterance coverage and valid utterance IDs in dependencies and `settled_by_later_line`.
- **Caching:** Content-addressed JSON under `outputs/tqa_pilot_v1/cache/tqa_annot/` (60 files) and `outputs/tqa_v2/cache/tqa_annot/` (200 files); note `tqa_scale_v1` wrote 90 annotations into `outputs/tqa_scale_v1/batch_01/text_annot.jsonl` (total **350 unique annotated dialogues**). Cache directories are **not shared** across `tqa_pilot_v1`, `tqa_scale_v1`, and `tqa_v2`, so V3 must unify cache lookup via the Video Registry.

### 2.4 Task Assignment Logic (V1 vs V2)

- **Scoring (`tqa_pilot.py:289-310`, `open_moments` & `scores`):**
  - `T1.eligible`: `len(events) >= 4` AND `len(event_actors) >= 2` AND `not show_knowledge_needed`.
  - `T2.eligible`: `len(long_deps) >= 2` (where `|from-to| >= 2` or type in `reply/reaction/reference`) AND `not show_knowledge_needed`.
  - `T3.eligible`: `len(open_moments) >= 1` (`state_type != "none"`, `confidence != "high"`, non-empty `alternatives`, `settled_by_later_line is None`, not in `sarcasm_spelled_out_at`, `not needs_prior_context`) AND `not show_knowledge_needed`.
- **V1 Assignment (`cmd_rank`, `tqa_pilot.py:313-348`):** Fixed `group_size` (6 in pilot → 30/60 assigned; 14 in scale_b01 → 70/90 assigned), prioritizing scarcest target first (`T3 → T2 → T1`) plus show-stratified random controls (`T1_random`, `T2_random`). Because of fixed `group_size`, **40 fully eligible annotated dialogues** (25 in `v1_pilot`, 15 in `v1_scale_b01`) were dropped without ever being carded!
- **V2 Assignment (`assign_targets`, `tqa_v2.py:602-623`):** Removes T3 and random controls; shuffles all annotated dialogues with fixed seed and greedily balances `T1_v2` / `T2_v2` at `t2_share: 0.5` among eligible dialogues. In `batch_01` (100 annotated → 83 assigned) and `batch_02` (100 annotated → 81 assigned), **100% of dropped dialogues (17 + 19 = 36)** were dropped strictly due to `show_knowledge_needed == True`.
- **Limitation:** Task assignment ignores ATOMS capability deficits entirely (e.g., cannot request `emotion`, `belief`, or `nonliteral_communication` opportunities).

### 2.5 Evidence Card Generation, Structure & Admission

- **Driver:** `tqa_pilot.py:399-432` (`cmd_cards`); **Prompt:** `prompts/tqa_card_v1.md`; **Schema:** `schemas/tqa_card_v1.schema.json`.
- **Structure:** Separates factual `observations` (`modality`, `clip_time_s`, `fact`) from `inferred_state` (`type`, `state`), records `competing_interpretations` (`plausible_from_transcript`, `ruled_out_by`), `in_scene_facts` (`verified: bool`), `text_reading_check` (`confirmed_open / actually_settled / not_a_mental_state`, `kind: contextual / nonverbal / both / none`), `dependency_check` (`holds: yes / no / unclear`), `candidate_points[]`, and `scene_verdict` (`usable / skip`).
- **Audit Finding 1 (Zero Skips / Admission Bug):** Across all **264** generated cards (V1+V2), **264/264 (100%)** were labeled `scene_verdict == "usable"`. Moreover, `tqa_v2.py:639` checks `if card["scene_verdict"] != "usable" and not any(f["verified"] for f in card["in_scene_facts"]):` — using `and` instead of `or`, meaning even a `"skip"` card would still trigger paid QA generation if any single transcript fact was verified!
- **Audit Finding 2 (Massive Unused Asset):** The 264 cards contain **921 `candidate_points`** (mean 3.49/card), **1,477 verified `dependency_check` (`holds="yes"`)**, and **261 `confirmed_open` moments** (137 `nonverbal`, 113 `both`, 11 `contextual`), yet **158 of 264 carded dialogues yielded 0 valid V2 questions**.

### 2.6 QA Generation (T1, T2, T3)

- **V2 Generation (`tqa_v2.py:626-665`, `generate_v2`, `prompts/tqa_generate_v2.md`):**
  - Sends all utterance clips + transcript + full Evidence Card JSON to `gemini-3.8-flash` (`max_output_tokens=32768`, `max_questions_per_dialogue=2`).
  - Uses `TARGET_BLOCKS["T1"]` (why/motive with ≥2 `true_fact_wrong_reason` / `wrong_cause` distractors) and `TARGET_BLOCKS["T2"]` (cross-turn reply/reference/reaction/knowledge_update requiring ≥2 turns by different speakers).
  - Enforces natural-language locating (no line numbers, timestamps, IDs, or character names) and same-level distractors.
  - **V1 T3 Pause Root Cause (Verified from `scored_questions.jsonl`):** Across `v1_pilot` (10 T3 QAs) and `v1_scale_b01` (27 T3 QAs), **33/37 (89.2%)** were `T3b_nonverbal_mind`, and **29/33 (87.9%)** failed `T3b:transcript_suffices` + `modality:claimed_av_but_transcript_suffices` because sitcom dialogue words already gave away the mental state! Only 4 `T3a_contextual_mind` questions were ever generated.
- **Structural Defect in `tqa_generate_v2.md` Rule 7:** Forces every question (including factual/referential T2 cross-turn questions) to declare `capability ∈ {belief, knowledge, intention, emotion, social_goal}`. Downstream, `gdqa_audit_v1` rejects these as `capability_judged="none"` → `tom:capability_mismatch` (**35 of 51** final `capability_mismatch` rejections!).

### 2.7 Verification: Q-only, Blind Answer & Evidence Audit

V2 runs `precheck()` (`tqa_v2.py:273-287`) first. If `pre["hard"]` is non-empty, paid verification is skipped and the item goes directly to repair (`tqa_v2.py:480-481`). Otherwise `verify()` (`tqa_v2.py:302-315`) executes **all 4 API calls unconditionally**:
1. **`text_qonly` (2 runs, `gdqa_pilot.py:323-342`, `prompts/gdqa_text_v1.md`):** Text-only model sees ONLY question + shuffled options (no video, no transcript). Cost: ~$0.0043/call ($0.0086 for 2 runs).
2. **`student_blind` (1 run, `tqa_v2.py:291-299`, `prompts/student_blind_v2.md`):** Multimodal call with ONLY concatenated `d<did>.mp4` + question + options (no transcript). Checks `answer`, `anchor` (`unique / several_candidates / not_found`), `anchor_time_s`, `other_defensible_options`, `answerable_from_video`, `relied_on`. Cost: ~$0.0060/call.
3. **`audit` (1 run, `gdqa_pilot.py:355-373`, `prompts/gdqa_audit_v1.md`):** Multimodal call with separate clips + transcript + question + intended answer + evidence claims + distractor roles. Checks `claims[]`, `distractor_checks[]`, `identity_consistent`, `answer_unique`, `requires_gap_info`, `requires_show_knowledge`, `tests`, `capability_judged/capability_match`, `probes_category`. Cost: ~$0.0120/call.

**Three Critical Bugs & Inefficiencies Found in Code:**
1. **Non-Cascaded Verification Waste (`tqa_v2.py:306-310`):** Across 387 completed V2 verification attempts, **231 (59.7%)** failed Q-only 2/2 (`shortcut:question_options_only`), yet V2 still ran `student_blind` + `audit` ($0.0180/item) on every single one — wasting **$4.16 list (~47.8% of all V2 verification spend)**!
2. **Audit Prompt Role-Name Mismatch Bug (`prompts/gdqa_audit_v1.md:5-9` vs `prompts/tqa_generate_v2.md:18-25`):** `tqa_generate_v2` generates distractor roles `{true_fact_wrong_reason, wrong_person, wrong_time, wrong_cause, wrong_mind, transcript_reading}`, whereas `gdqa_audit_v1.md` STILL instructs the auditor to verify the obsolete GDQA role names `{true_but_irrelevant, surface_echo, surface_reading, wrong_speaker_or_moment}`! Consequently, `distractor:role_does_not_hold` fired spuriously on **56/108 (51.9%)** items in `batch_01` and **65/103 (63.1%)** in `batch_02`.
3. **No Transcript/Modality Ablation in V2:** V2 dropped `text_transcript` (`tqa_v2.py:374`, `text_transcript: []`), so V2 does not measure whether audio-visual input is actually required over transcript text (`modality_requirement` is pure generator self-report).

### 2.8 Rewrite & Re-verification

- **Driver:** `tqa_v2.py:451-498` (`process_item`), `330-361` (`rewrite`), `400-431` (`repairable`, `feedback_for`); **Prompt:** `prompts/tqa_rewrite_v2.md`.
- **Policy:** `history_attempts: 2`, `new_attempts: 1`. Only triggered if ALL hard failure codes start with `repairable_prefixes: ["shortcut:", "locate:", "format:", "correctness:"]` and `"verify:incomplete"` is absent.
- **Note on `rewrite()` modality:** `rewrite()` is a **text-only** call (receives transcript + `card_notes` + current question + feedback, NO video!), costing `$0.0167` (`history`) to `$0.0314` (`batch_01`) because thinking tokens average ~7,000–7,600!
- **Real vs Misreported Repair Rates (Audit Bug Found in `tqa_v2.py:950-957`):**
  - `cmd_stats()` failed to exclude `incomplete_call` rows (from the 2026-11-30 DNS outage in `batch_02`, 136 rows), causing `stats.json` to falsely report `batch_02` as `first_attempt_valid: 0`, `repaired_items: 102`, `repair_success: 47`.
  - **True Decided Repair Performance:**
    - `history` (40 items): First-attempt valid **22/40 (55.0%)**; Repaired **13** (all `shortcut:question_options_only`); Repair success **7/13 (53.8%)**; Final valid **29/40 (72.5%)**.
    - `batch_01` (108 items): First-attempt valid **26/108 (24.1%)**; Repaired **51**; Repair success **15/51 (29.4%)** (15/49 on pure shortcut, 0/2 when combined with `correctness:blind_disagrees`); Final valid **41/108 (38.0%)**.
    - `batch_02` (103 items): First-attempt valid **20/103 (19.4%)**; Repaired **62**; Repair success **27/62 (43.5%)** (26/60 pure shortcut, 1/1 correctness+shortcut, 0/1 internal_ref); Final valid **47/103 (45.6%)**.
    - **Combined New V2 (`batch_01` + `batch_02`, 211 items):** First-attempt valid **46/211 (21.8%)**, Repaired **113**, Repair success **42/113 (37.2%)**, Final valid **88/211 (41.7%)**.

### 2.9 Strict, Standard, Rejected & Incomplete Decision Logic

Evaluated across three nested calls: `gdqa_pilot.decide()` → `tqa_pilot.decide()` → `tqa_v2.decide()` (`tqa_v2.py:365-397`):
- **Completeness Gate (`tqa_v2.py:388-390`):** Requires `len(text_qonly) == 2`, `student_blind is not None`, and `audit is not None`. Any non-budget API error forces `tier = "incomplete_call"` (`tqa_v2.py:488-491`).
- **Hard Rejections (`hard` non-empty → `tier = "rejected"`):**
  - Code format/precheck: `locate:internal_reference`, `format:character_name`, `format:option_length_ratio` (`max > 1.4 × min`), `format:paraphrase_options` (`Jaccard >= 0.7`), `depth:single_evidence` (`<2 items` or `<2 lines AND <2 modalities`), `gap:self_reported`, `T2:single_line_evidence`.
  - Q-only shortcut: `shortcut:question_options_only` (**ONLY if 2/2 runs are correct with `confidence ∈ {medium, high}`**; 1/2 confident hit is downgraded to review `shortcut:question_options_only_single_run` by `tqa_pilot.py:584-585`).
  - Student blind: `locate:anchor_not_found`, `locate:anchor_several_candidates`, `correctness:blind_disagrees`, `correctness:other_option_defensible`, `correctness:not_answerable_from_clips`.
  - Audit: `evidence:claim_unsupported`, `format:identity_ambiguous`, `correctness:answer_not_unique`, `gap:audit`, `outside_knowledge:show`, `tom:explicit_statement`, `tom:label_classification`, `tom:other`, `T2_cross_turn:single_utterance`, `tom:capability_mismatch`, `label:restates_intent_label`.
- **Tier Split among Valid (`complete and not hard`):**
  - **`valid_strict`**: Valid AND **0/2** Q-only runs are correct with `confidence ∈ {medium, high}` (low-confidence correct still allowed!).
  - **`valid_standard`**: Valid AND **exactly 1/2** Q-only runs is correct with `confidence ∈ {medium, high}` (still carries moderate shortcut risk!).

### 2.10 Deduplication, Export, API Mechanics & Resumability

- **Dedup (`tqa_v2.py:871-878`):** Sorts valid items (`history` first, then `iid`), computes stopword-filtered stemmed word set of `question + correct_option`, drops any item with Jaccard `> 0.6` against kept items. Across all 117 valid items, **0 duplicates** were found.
- **Export (`tqa_v2.py:879-923`):** Shuffles option letters deterministically (`export_seed: 20261130`) across balanced letter targets → exact distribution **A: 30, B: 28, C: 29, D: 30**. Records `intentbench_ngram_hits` (6-gram overlap) and `fingerprint` status. **All 117 rows are exported with `training_eligible: false`, `human_spot_check: "not_done"`, and `split: "rl_train"`** (no train/val split applied at export!).
- **API & Network (`teacher.py`, `tqa_v2.py:72-167`):** Uses Gemini-native `/v1beta/models/gemini-3.8-flash:generateContent` with inline base64 MP4s. V2 added `force_direct()` (`httpx.Client(trust_env=False)`) to bypass the local proxy (`127.0.0.1:7890`) which dropped silent >60s requests, `NetBreaker` (24 consecutive network errors → probe DNS + `/v1/usage` → stop), and `discount_unbilled_dns()` to credit back local DNS failures against `NeonBudget`.
- **Resumability:** Stage-level JSONL append (`text_annot.jsonl`, `cards.jsonl`, `generated.jsonl`, `attempts.jsonl`) plus SHA-256 content-addressed cache (`outputs/tqa_v2/cache/<task>/<key>.json`). Resuming `batch_02` after the DNS outage worked cleanly for items, though `batch_03` was prematurely opened and locked 100 dialogues before the stop rule was fixed.

---

## 3. Reconstructed Complete Production Funnel & Reconciliation of Historical Numbers

### 3.1 Reconciliation of 871 / 544 / 350 / 264 / 251 / 117

Every headline number in historical reports (`reports/rsi_pipeline_technical_report_v1.md`) was re-verified from raw files:

| Historical Number | Ground-Truth Verification | Status & Important Caveats |
|---:|---|---|
| **871** | Exact count of `split == "train"` dialogues in `D:\dataset\MIntRec2.0\reports\annotation_audit\merged_annotations.csv` (9,989 utterances) | **Accurate** |
| **544** | Exact count passing `coarse_pool()` after removing 17 `exclude_dialogues` (559 before exclusion; 15/17 excluded pass coarse rules) | **Accurate** |
| **350** | Exact count of unique dialogues with completed `text_annot.jsonl` (`v1_pilot` 60 + `v1_scale_b01` 90 + `v2_b01` 100 + `v2_b02` 100) | **Accurate for Annotated — Caveat:** `450` dialogues were *selected*, because `v2_b03` selected 100 dialogues (`selection_60.json`) that got 0 annotations during the DNS outage and are currently excluded by `used_dialogues()`! True remaining un-annotated coarse pool = **194** (94 never selected + 100 stranded in `batch_03`), NOT 94. |
| **264** | Exact count of unique dialogues assigned, carded, and generated (`30 + 70 + 83 + 81`) | **Accurate** (all 264 cards have `scene_verdict == "usable"`; 86 annotated dialogues were not carded: 40 V1 quota-dropped eligible + 46 `show_knowledge_needed`) |
| **251** | Exact count of candidate QA items entering V2 verification (`40 history + 108 batch_01 + 103 batch_02`) | **Accurate** (note V1 originally generated 162 QAs = 47 + 115, of which 40 valid T1/T2 entered `v2_history`) |
| **117** | Exact count of exported valid V2 RLVR QAs (`29 history + 41 batch_01 + 47 batch_02`; 74 `valid_strict` + 43 `valid_standard`; 106 unique dialogues) | **Accurate** (0 duplicates; 117/117 still `training_eligible: false` & `human_spot_check: "not_done"`) |

### 3.2 End-to-End Funnel Table (V1 + V2 Combined)

```text
MIntRec2.0 Full Corpus: 1,245 dialogues (15,040 utterances)
  ├── dev (125) + test (249) = 374 dialogues [HELD OUT / NEVER USED]
  └── train = 871 dialogues (9,989 utterances)
        ├── Excluded prior pilots (17; 15 pass coarse, 2 fail) + Structural coarse rejects (310) = 327
        └── Coarse-Filter Pass Pool = 544 dialogues
              ├── Never selected = 94 dialogues
              ├── Selected in batch_03 (DNS outage, 0 annotated) = 100 dialogues [RECOVERABLE]
              └── Text Annotated = 350 dialogues (v1_pilot 60, v1_scale 90, v2_b01 100, v2_b02 100)
                    ├── Not assigned to cards = 86 dialogues (40 V1-eligible quota drops + 46 show_knowledge_needed)
                    └── Assigned → Carded → Generated = 264 dialogues (all 264 cards usable)
                          ├── V1 (100 dialogues) → 162 QAs generated
                          │     ├── 37 T3 paused, 79 auto_rejected, 6 incomplete_checks
                          │     └── 40 V1 valid (T1/T2) ──► V2 history (40 items)
                          │                                      ├── 11 rejected
                          │                                      └── 29 valid (19 strict + 10 standard)
                          └── V2 new (164 dialogues: b01 83 + b02 81) → 211 QAs generated (108 + 103)
                                ├── 123 rejected (67 + 56)
                                └── 88 valid (55 strict + 33 standard)
                                      └── TOTAL V2 EXPORT = 117 valid QAs (74 strict + 43 standard)
                                                            across 106 unique dialogues (95×1 QA, 11×2 QAs)
```

---

## 4. Historical Failure Analysis & Production Cost Audit

### 4.1 Final Hard-Rejection Reasons Across All 251 V2 Items (134 Rejected)

| Hard Rejection Reason | `history` (40) | `batch_01` (108) | `batch_02` (103) | Total Occurrences | Repairable in V2? | Root Cause |
|---|---:|---:|---:|---:|---|---|
| `shortcut:question_options_only` | 5 | 49 | 44 | **98** | Yes (37.2% new fix rate) | Stem/option asymmetry; correct option deeper/more specific than distractors |
| `tom:capability_mismatch` | 5 | 29 | 17 | **51** (19 sole) | No | 35/51 judged `none` (forced 5-class tag on factual T2 QAs); 16/51 folk-psych overlap (`social_goal` vs `intention`) |
| `tom:explicit_statement` | 0 | 7 | 7 | **14** | No | Answer stated verbatim in a dialogue line |
| `evidence:claim_unsupported` | 1 | 2 | 2 | **5** | No | Generator hallucinated a visual/audio observation |
| `format:option_length_ratio` | 0 | 2 | 2 | **4** | Yes | Option length >1.4× shortest |
| `tom:other` | 0 | 1 | 3 | **4** | No | Auditor could not classify ToM test type |
| `correctness:other_option_defensible` | 0 | 0 | 3 | **3** | Yes | Ambiguous distractor |
| `correctness:blind_disagrees` | 2 | 0 | 0 | **2** | Yes | Student-blind chose different option |
| `format:identity_ambiguous` | 1 | 1 | 0 | **2** | Yes | Person reference matches multiple characters |
| `format:paraphrase_options` | 0 | 0 | 1 | **1** | Yes | Two options share ≥0.7 content Jaccard |
| `T2_cross_turn:single_utterance` | 0 | 0 | 1 | **1** | No | T2 solvable from one turn |

### 4.2 Exact Production Cost Breakdown (`gemini-3.8-flash`, `$0.75/M` in, `$3.75/M` out+thinking, actual = `0.25×` list)

| Run | Requests (`requests.jsonl`) | Local List Cost | Derived Actual (`0.25×`) | Valid V2 QAs | List / Valid QA | Actual / Valid QA | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `v1_pilot` (upstream for 13/40 history) | 384 | $3.97 | $0.99 | *(feeds history)* | — | — | 60 annot, 30 cards, 47 QAs |
| `v1_scale_b01` (upstream for 27/40 history) | 908 | $9.42 | $2.35 | *(feeds history)* | — | — | 90 annot, 70 cards, 115 QAs |
| `v2_history` | 260 | $2.34 | $0.59 | 29 | $0.081* | $0.020* | *Excludes V1 upstream cost ($13.39 list) |
| `v2_batch_01` | 953 | $11.97 | $2.99 | 41 | **$0.292** | **$0.073** | 100 annot, 83 cards/gen, 108 QAs, 51 rewrites |
| `v2_batch_02` | 978 | $12.32 | $3.08 | 47 | **$0.262** | **$0.066** | 100 annot, 81 cards/gen, 103 QAs, 62 rewrites |
| **V2 Only (`history + b01 + b02`)** | **2,191** | **$26.63** | **$6.66** | **117** | **$0.228** | **$0.057** | Local `requests.jsonl` ground truth |
| **Fully Loaded (`V1 + V2`)** | **3,483** | **$40.02** | **$10.00** | **117** | **$0.342** | **$0.086** | Includes all V1 upstream discovery & T3 exploration |

**Gateway Discrepancy Note:** Historical report `rsi_pipeline_technical_report_v1.md` cited `$11.59` gateway actual for V2 by summing `gateway_flash.actual` across `history` (`$2.31`), `batch_01` (`$4.00`), and `batch_02` (`$4.82`) = `$11.13`. Auditing `stats.json` quota timestamps reveals those three snapshot windows **overlapped** (`history`: quota `$264.10 → $246.29`; `batch_01`: `$259.59 → $243.92`; `batch_02`: `$255.90 → $236.99`), causing double-counting plus concurrent shared-key traffic. The exact per-request local cost (`$26.63` list / `$6.66` actual) is the clean baseline for V3 budgeting.

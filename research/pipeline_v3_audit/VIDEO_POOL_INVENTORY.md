# Video Pool Inventory (Read-Only Audit)

> **Audit Date:** 2026-12-08  
> **Primary Source Audited:** `D:\dataset\MIntRec2.0` (`reports/annotation_audit/merged_annotations.csv`, 15,040 utterances / 1,245 dialogues) + all V1/V2 outputs in `d:\rsi_mvp\outputs\`  
> **Policy:** Strict read-only inventory. No rejected videos are auto-restored by default; every recovery tier carries explicit preconditions.

---

## 1. MIntRec2.0 Full Split & Label Inventory

| Split | Dialogues | Utterances | In-Scope Intents | OOS (`UNK`) | Shows (`superstore` / `friends` / `bigbang`) | Usage Policy |
|---|---:|---:|---:|---:|---|---|
| **train** | **871** | **9,989** | **6,165** | **3,824** | 544 / 186 / 141 | **Training & train-side val/dev ONLY** |
| **dev** | 125 | 1,821 | 1,106 | 715 | 78 / 27 / 20 | Held out (never touched by V1/V2) |
| **test** | 249 | 3,230 | 2,033 | 1,197 | 155 / 53 / 41 | Held out (never touched by V1/V2) |
| **Total** | **1,245** | **15,040** | **9,304** | **5,736** | 777 / 266 / 202 | 0 missing media, 0 duplicate files, 0 duplicate dialogue texts |

### Verified Train-Only 30-Leaf Intent Distribution (Previously Unverified in `MINTREC_SKILL_ALIGNMENT_REPORT.md`)

Computed directly from `merged_annotations.csv` (`split == "train"`, 9,989 utterances):
- **OOS (`UNK`):** 3,824 (38.3%)
- **Top Goal/Info Intents:** `Inform` (603), `Explain` (484), `Confirm` (319), `Advise` (244), `Greet` (200), `Introduce` (192), `Arrange` (190), `Asking for opinions` (166), `Leave` (164), `Comfort` (153), `Plan` (123), `Ask for help` (102), `Prevent` (82), `Invite` (76)
- **Top Attitude/Emotion/Pragmatic Intents:** `Doubt` (473), `Complain` (345), `Oppose` (328), `Praise` (302), `Agree` (242), `Acknowledge` (199), `Thank` (193), `Taunt` (184), `Apologise` (177), `Care` (147), `Criticize` (129), `Joke` (85), `Refuse` (70), `Emphasize` (67), `Warn` (63), `Flaunt` (63)

> **Critical Reminder (from `MINTREC_SKILL_ALIGNMENT_REPORT.md`):** Native MIntRec2.0 labels are reliable **primary communicative intents** only (`Fleiss κ = 0.69`), NOT ground-truth emotion, belief, or deception labels. They may be used as **candidate retrieval signals** in V3, never copied mechanically as ATOMS gold labels or exposed to the text annotator.

---

## 2. Mutually-Exclusive Accounting of All 871 Train Dialogues

Every single one of the 871 MIntRec2.0 train dialogues is accounted for below without overlap:

| Pool Partition | Dialogues | % of 871 | Text Annotated | Evidence Carded | V2 Valid QAs | Round 1 RL Used | V3 Action Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **P1. V2 Accepted (Round 1 RL Pool)** | **106** | 12.2% | 106 | 106 | **117** (95×1, 11×2) | **Yes (106)** | **Locked to Train split** (may mine additional non-duplicate QAs ONLY into Train/SFT, never into Val!) |
| **P2. Carded & Generated, 0 V2 Valid QA** | **158** | 18.1% | 158 | 158 | 0 | No | **Immediate Tier-0 Reuse** (158 paid usable cards with ~540 unused `candidate_points`!) |
| **P3a. Text-Annotated, Eligible, Uncarded (V1 quota drops)** | **40** | 4.6% | 40 | 0 | 0 | No | **Immediate Tier-1 Reuse** (25 `v1_pilot` + 15 `v1_scale_b01`; skip Text Annotation cost!) |
| **P3b. Text-Annotated, `show_knowledge_needed=True`** | **46** | 5.3% | 46 | 0 | 0 | No | **Keep Excluded** (high risk of show-lore shortcut; 10 V1 + 36 V2) |
| **P4. Selected in `batch_03` (DNS Stranded, 0 Annot)** | **100** | 11.5% | 0 | 0 | 0 | No | **Immediate Fresh Pool** (already fingerprinted vs IntentBench, 0 hits!) |
| **P5. Coarse-Pass, Never Selected** | **94** | 10.8% | 0 | 0 | 0 | No | **Immediate Fresh Pool** (Superstore 67, Friends 16, BigBang 11) |
| **P6. Prior-Pilot Excluded (`exclude_dialogues`)** | **17** | 2.0% | 0* | 0* | 0 | No | **Audit before reuse** (12 `gdqa_pilot_v1` + 5 `local_m2/smqa`; 15 pass coarse; keep excluded unless needed to avoid prompt-tuning contamination) |
| **P7a. Coarse-Rejected — Recoverable via Re-encode (`mb > 22 MB` only)** | **20** | 2.3% | 0 | 0 | 0 | No | **Conditional Tier-R1 Recovery** (100% intact dialogues; 640×360 CRF 26 shrinks <3 MB) |
| **P7b. Coarse-Rejected — Recoverable via Contiguous Sub-Window** | **187** | 21.5% | 0 | 0 | 0 | No | **Conditional Tier-R2 Recovery** (158 `max_gap`-only + 7 `long`-only + 22 multi-reason; ONLY contiguous sub-segments with internal gap ≤15s, 6–25 lines, ≥2 speakers, ≤80s) |
| **P7c. Coarse-Rejected — Permanently Unusable** | **103** | 11.8% | 0 | 0 | 0 | No | **Permanently Excluded** (76 `<6 lines`, 1 `<2 speakers` [`d381`], 26 fragmented dialogues with no valid ≥6-line contiguous sub-window) |
| **TOTAL** | **871** | **100.0%** | **350** | **264** | **117** | **106** | — |

### Summary of Ready vs Conditional Dialogue Supply (Excluding P1 Round-1 Videos for Clean Val Split)

- **Immediately Available Without Relaxing Any Coarse Rule:**
  - **158** already-carded zero-valid dialogues (`P2`, $0 annotation, $0 card cost)
  - **40** already-annotated T1/T2-eligible dialogues (`P3a`, $0 annotation cost)
  - **194** un-annotated coarse-pass dialogues (`P4` 100 + `P5` 94)
  - **Subtotal = 392 clean, unused coarse-pass dialogues** (+ 106 `P1` dialogues already in Train that still hold unused `candidate_points`!).
- **Conditionally Recoverable (Strict Structural Preconditions, NOT Default):**
  - **+20** intact dialogues (`P7a`, re-encoding eliminates raw 1080p >22 MB limit)
  - **+187** strictly contiguous sub-windows (`P7b`, extracted by splitting on gaps >15s or slicing ≤25 turns/≤80s, subject to mandatory `needs_prior_context == false` check during Text Annotation so truncated openings do not introduce unanswerable context gaps!)
  - **Total Theoretical MIntRec2.0 Train Ceiling (with P1–P5 + P7a–P7b, excluding P3b/P6/P7c):** `106 + 392 + 207 = 705` usable dialogue units.

---

## 3. Evidence Card Reuse & Multi-Question Extraction Analysis

### 3.1 Existing Evidence Asset Inventory (264 Usable Cards)

| Metric Across 264 Cards | Count | Per-Card Mean | Distribution Highlights |
|---|---:|---:|---|
| `scene_verdict == "usable"` | **264** | 1.00 | 100% usable |
| `candidate_points` | **921** | **3.49** | 1: 4, 2: 33, 3: 100, 4: 87, 5: 37, 6: 3 |
| `dependency_check` (`holds == "yes"`) | **1,477** | **5.59** | ≥2 holds on 260/264 cards (98.5%) |
| `text_reading_check` (`confirmed_open`) | **261** | **0.99** | 154/264 cards have ≥1 (`nonverbal`: 137, `both`: 113, `contextual`: 11) |
| Card `entries` by `inferred_state.type` | **1,255** | **4.75** | `social_goal`: 352, `emotion`: 339, `intention`: 261, `belief`: 278, `knowledge`: 25 |
| Existing V2 Valid QAs on these 264 cards | **117** | 0.44 | 158 cards have 0 QAs; 95 have 1 QA; 11 have 2 QAs |
| **Unused `candidate_points` (`n_cand - n_valid`)** | **804** | **3.05** | Massive already-paid headroom! |

### 3.2 Can We Reuse Evidence Cards & Extract Multiple Independent QAs per Video?

**Yes — with 4 strict anti-duplication & split-isolation constraints:**
1. **Zero Extra Card Cost:** All 264 cards (`cards.jsonl` across `tqa_pilot_v1`, `tqa_scale_v1/batch_01`, `tqa_v2/batch_01`, `tqa_v2/batch_02`) already contain clip-verified `observations`, `in_scene_facts`, `dependency_check`, and `candidate_points`. Reusing them saves `$0.0135` (annot) + `$0.0197` (card) = **`$0.0332` list/dialogue**.
2. **Disjoint Anchor & Skill Constraint:** A second/third QA on the same dialogue MUST satisfy:
   - Disjoint primary `anchor_utts` (overlap ratio `< 0.5`), OR strictly different `(primary_skill, question_mechanism)` targeting a distinct speaker/moment;
   - Content-word Jaccard `< 0.45` (tightened from V2's `0.60`) against all existing QAs on the same dialogue;
   - Hard cap of **≤ 3 valid QAs per dialogue** (≤ 2 for short dialogues `< 10` turns; ≤ 3 for rich dialogues `≥ 12` turns with `≥ 4` `candidate_points`).
3. **Strict Dialogue-Level Split Lock:** All QAs sharing a `dialogue_id` (and same concatenated video SHA-256) MUST belong to the exact same split (`sft_train` / `rl_train` / `train_val` — note: the 106 `P1` dialogues already used in Round 1 RL MUST stay exclusively in `rl_train` / `sft_train`, NEVER in `train_val`!).
4. **Why Previous Attempts Failed on P2 (158 Cards):** On those 158 cards, V2 failed primarily due to fixable generation/prompting defects (`shortcut:question_options_only`: 98; `tom:capability_mismatch`: 51; V1 `T3_paused`: 37) rather than empty videos. Re-generating from those 158 cards using V3's Evidence Gate + aligned ATOMS schema + anti-shortcut constraints is the **highest-ROI immediate source** of new questions.

---

## 4. Duplicate, Overlap & Benchmark Leakage Risk Audit

| Risk Dimension | Empirical Evidence | Risk Level | Required V3 Mitigation |
|---|---|---|---|
| **Internal MIntRec2.0 Duplication** | 15,040 rows checked: `0` duplicate `video_file`, `0` duplicate dialogue utterance sequences across train/dev/test | **None** | Maintain `video_sha256` + `dialogue_id` primary key in Video Registry |
| **MIntRec2.0 vs IntentBench (Video)** | 450/871 train dialogues fingerprinted vs 633 IntentBench videos (`SocialIQ 300`, `EMER 133`, `MDPE 200`): **0 hits**. However, **430/450** are `no_overlap_found_partial` (mean `clip_coverage = 0.673`, `320/450 < 0.80`) because utterance clips `<2s` have `<2` frames at 1 fps | **Low (Domain disjoint, technically incomplete)** | Run free CPU 2-fps short-clip fingerprint patch (as planned in `rlvr_qa_scaleup_plan_v1.md §7`) on all `<2s` clips before marking `training_eligible=true` |
| **MIntRec2.0 vs IntentBench (Text N-gram)** | 44/117 exported V2 QAs triggered 6-gram hits; top hits are all visual clothing templates (`"why does the man in the"` ×17, `"the man in the plaid shirt"` ×8, `"why does the woman in the"` ×8) | **Negligible (False Positives)** | Replace raw 6-gram flag with clothing-template stop-list + content-noun overlap check |
| **MIntRec2.0 vs SIV-Bench** | Local `D:\dataset\SIV-Bench-missing\` has **0 videos** (only 93 missing filenames); cannot fingerprint locally | **Unverified** | Document as open verification item; verify SIV-Bench source list on lab server before claiming zero overlap |
| **MIntRec2.0 Sitcom Lore Leakage** | *Superstore*, *Friends*, *Big Bang Theory* are famous sitcoms; models may guess from character persona | **Moderate** | Keep `show_knowledge_needed` hard filter + character-name ban (`precheck`) + report eval metrics stratified by show |
| **Same-Episode Adjacent Dialogues** | Consecutive `Dialogue_id`s in MIntRec2.0 often come from the same TV episode | **Moderate (Train/Val Leakage)** | Partition `train_val` (80–120 QAs) by **contiguous blocks of `Dialogue_id` per show** (e.g., top 15% of `Dialogue_id` range per show, strictly excluding P1 Round-1 IDs), NOT random dialogue sampling! |

---

## 5. Skill Coverage, Gaps & External Pool Assessment

### 5.1 Current Skill Imbalance in the 117 Exported V2 QAs vs IntentBench Pilot Deficits

| Legacy V2 `capability` | V2 Count (117) | Share | Closest ATOMS v1 Skill | Qwen3 IntentBench Pilot Acc (`ATOMS_PILOT_ANNOTATION_REPORT.md`) | Gap Diagnosis |
|---|---:|---:|---|---:|---|
| `social_goal` | 47 | 40.2% | `intention` / `desire` | `intention` 76.5% (N=17) | Heavily over-represented |
| `intention` | 43 | 36.8% | `intention` | `intention` 76.5% (N=17) | Combined with `social_goal` = **77.0%** of V2! |
| `belief` | 13 | 11.1% | `belief` | `belief` 66.7% (N=15) | Under-represented despite 278 card entries |
| `emotion` | 10 | 8.5% | `emotion` | **Social-IQ `emotion` 57.5% (N=40)** | **Severe deficit** despite **339** emotion entries in existing 264 cards! |
| `knowledge` | 4 | 3.4% | `knowledge` | `knowledge` 100%* (N=4) | Very scarce (only 25 card entries) |
| *(missing)* | 0 | 0.0% | `desire` | `desire` 100%* (N=1) | Merged into `social_goal` in V2 |
| *(missing)* | 0 | 0.0% | `percept` | `percept` 100%* (N=1) | Not targeted in V2 |
| *(missing)* | 0 | 0.0% | `nonliteral_communication` | **NLC 42.9% (N=7)** | **Worst weakness**; paused with T3 despite 184 `Taunt` + 85 `Joke` train utterances & 261 `confirmed_open` moments |

### 5.2 Other Local Video Pools (Read-Only Summary from `reports/video_pool_audit.md`)

- **MuMA-ToM Train (`D:\dataset\MuMA-ToM\training_set\`, 973 videos):** Silent (no audio!), synthetic physical actions only; 803/973 flagged by v1 leak check vs MuMA eval (170 unflagged). Suitable ONLY as a secondary supplement for visual `belief`/`percept` if foreground leak check completes — **not recommended as primary V3 pool**.
- **IntentBench (`633 videos`) & MuMA-ToM Eval (`225 videos`):** **Evaluation-only — strictly prohibited from training/generation.**
- **Bottom Line for V3 Scale:** MIntRec2.0 Train (`392` unused coarse + `106` P1 multi-QA reuse + `207` conditionally recoverable = up to `705` dialogue units) can cleanly support **~650–950 valid QAs** at 1.3–1.8 valid QAs/dialogue without adding an external video source, while immediately rebalancing toward `emotion` (339 card entries ready!), `belief` (278 card entries ready!), `desire`, and `nonliteral_communication` (controlled T3a/T3b re-entry). If Batch 02 needs >1,000 QAs or non-sitcom realism (e.g., ECF/MECPE, IntentQA train, or MPIIGroupInteraction), external pool ingestion should be gated behind Batch 01 results.

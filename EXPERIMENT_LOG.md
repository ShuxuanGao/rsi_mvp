# Experiment Log (Track B — Pipeline V3)

## Exp 01: `val10` 10-Item Multimodal Validation (`v3_val10_neon`, 2026-12-08)

### Raw Artifact References
- Summary & export stats: `outputs/tqa_v3/pilot_val10/val10_summary.json`, `outputs/tqa_v3/pilot_val10/export/export_summary.json`
- Per-item candidates & full S0–S4 records: `outputs/tqa_v3/pilot_val10/candidates_10.json`, `outputs/tqa_v3/pilot_val10/verification_results_10.json`
- Q-only false-reject audit sample (20%, 2 items): `outputs/tqa_v3/pilot_val10/export/qonly_rejected_audit_sample.jsonl`
- Interactive HTML review pack: `outputs/tqa_v3/pilot_val10/review_val10.html`

### Setup
- **Sample:** 10 stratified candidates drawn from prepped Pilot `P2` dialogues (2 per stratum: `emotion`, `belief`, `intention`, `nonliteral_communication`, `T3b`).
- **Execution:** `run_id: v3_val10_neon` (`0` external paid API budget spent in `outputs/tqa_v3/cost/`); diagnostic run recorded full S0–S4 outputs even when `decide_v3` recorded `short_circuited_at: "S1_qonly"`; `0` rewrites executed.

### Headline Metrics
| Metric | Result | Notes |
|---|---:|---|
| Total / Decided / Incomplete | `10 / 10 / 0` | Schema errors: `0` across all stages |
| S0 Deterministic Hard Fail | `0 / 10` | `2/10` lexical review flags (`0016`, `0439`) |
| **S1 Q-only Hard Fail (`2/2` hit)** | **`10 / 10`** | **Primary failure mode; caused `0/10` final valid export** |
| S2 Transcript Ablation (`2/2` hit on tested) | `4 / 4` | Tested on `0101`, `0823` (AV sample) and `0365`, `0439` (T3b) |
| S3 Student Blind Video Agreement | `10 / 10` | All 10 unambiguous with video |
| **S4 Audit + `demo_audit` Clean Pass** | **`7 / 10`** | `answer_unique=yes` (`9/10`), zero unsupported claims & zero demo hallucinations (`7/10`) |
| S4 Hard Fail (Grounding / Gap / Demo) | `3 / 10` | `0008`, `0309`, `0365` |
| Final Valid / RL / SFT Exported | `0 / 0 / 0` | `10/10` `rejected` due to S1 Q-only |

### Per-Item Outcome Index (Details in `verification_results_10.json`)
| QA ID | Dialogue (Show) | Stratum / Mech | S1 Q-only | S2 Trans | S3 Blind | S4 + Demo | Triage |
|---|---|---|---|---|---|---|---|
| `tqa3-val10-0065-q1` | `d65` (superstore) | `emotion` / `causal_swap` | 2/2 FAIL | — | PASS | **PASS** (1 dist role warn) | **Rewrite (7)** |
| `tqa3-val10-0016-q1` | `d16` (superstore) | `belief` / `entity_swap` | 2/2 FAIL | — | PASS | **PASS** (2 dist role + lex warn) | **Rewrite (7)** |
| `tqa3-val10-0192-q1` | `d192` (superstore) | `belief` / `partial_evidence` | 2/2 FAIL | — | PASS | **PASS** (2 dist role warn) | **Rewrite (7)** |
| `tqa3-val10-0190-q1` | `d190` (superstore) | `intention` / `answer_alignment` | 2/2 FAIL | — | PASS | **PASS** (1 dist role warn) | **Rewrite (7)** |
| `tqa3-val10-0101-q1` | `d101` (superstore) | `nonliteral` / `mental_state_swap` | 2/2 FAIL | 2/2 hit | PASS | **PASS** (1 dist role warn) | **Rewrite (7)** |
| `tqa3-val10-0823-q1` | `d823` (bigbang) | `nonliteral` / `mental_state_swap` | 2/2 FAIL | 2/2 hit | PASS | **PASS** (2 dist role warn) | **Rewrite (7)** |
| `tqa3-val10-0439-q1` | `d439` (superstore) | `T3b` / `mental_state_swap` | 2/2 FAIL | 2/2 hit* | PASS | **PASS** (1 dist role + lex warn) | **Rewrite (7)** |
| `tqa3-val10-0008-q1` | `d8` (superstore) | `emotion` / `causal_swap` | 2/2 FAIL | — | PASS | **FAIL** (`answer_not_unique`, `gap:audit`, demo gap hallucination) | Exclude (3) |
| `tqa3-val10-0309-q1` | `d309` (superstore) | `intention` / `answer_alignment` | 2/2 FAIL | — | PASS | **FAIL** (`e2` contradicted, demo gaze/`manager's computer` hallucination) | Exclude (3) |
| `tqa3-val10-0365-q1` | `d365` (superstore) | `T3b` / `mental_state_swap` | 2/2 FAIL | 2/2 hit* | PASS | **FAIL** (`e3` contradicted, demo `watches her leave` hallucination) | Exclude (3) |

*\*Both T3b probes triggered `t3b:reassigned_to_t3a_contextual` via S2; however, S4 noted `0439`'s real audio cutoff & facial cue refutes noisy ASR transcript.*

### Root-Cause Analysis
1. **Primary Failure — Stem Trigger Leakage & Option Asymmetry (`10/10` S1 Q-only):** Stems explicitly described the key behavioral/verbal trigger (e.g., *"say she feels foolish while staring"*, *"steps between the two employees"*, *"tell him to name three more songs"*, *"calls the other man 'bro'"*), allowing a text-only solver to match classic social/sitcom tropes directly against unbalanced distractors without watching video.
2. **Genuine Video Grounding & Gap Violations (`3/10` S4 hard fail):**
   - `0008`: 8.2s gap and blocking jump between line 0 and line 1 breaks causal link; `evidence_demo` falsely claims immediate reaction.
   - `0309`: `e2` and `evidence_demo` hallucinate gaze turning toward the beside coworker and assume unstated *"manager's computer"*.
   - `0365`: `e3` and `evidence_demo` hallucinate *"watches her leave"* when the woman never leaves the frame.
3. **Distractor Role Drift (`9/10` review warning `distractor:role_does_not_hold`):** Many distractors were plausible but failed the strict claimed V3 role (e.g., `wrong_time` or `wrong_person` containing fabricated actions not grounded in another time/person).
4. **T3b Transcript Solvability (`2/2` T3b probes):** Sitcom dialogue text often remains informative enough for S2 transcript-only hits, reinforcing the Runbook's T3b auto-pause safeguard.

---

## Exp 02: `val10` 7-Item Targeted Rewrite & Independent Verification (`v3_val10_rewrite7_neon`, 2026-12-08)

### Raw Artifact References
- Rewrite records (`tqa_rewrite_v3.schema.json` + S0): `outputs/tqa_v3/pilot_val10_rewrite7/rewrites_7.json`
- Full independent S0–S4 verification records: `outputs/tqa_v3/pilot_val10_rewrite7/verification_results_7.json`
- Before/after summary & gate verdict: `outputs/tqa_v3/pilot_val10_rewrite7/rewrite7_summary.json`
- FAIL-gate root-cause & Q-only audit: `outputs/tqa_v3/pilot_val10_rewrite7/qonly_and_s4_root_cause_audit.json`
- Export summary & 20% Q-only sample (`tqa3-val10-0101-q1`): `outputs/tqa_v3/pilot_val10_rewrite7/export/{export_summary.json,qonly_rejected_audit_sample.jsonl}`
- Interactive side-by-side HTML review pack: `outputs/tqa_v3/pilot_val10_rewrite7/review_rewrite7.html`

### Setup
- **Scope:** Exact 7 S4-passing items from `val10` (`d65, d16, d192, d190, d101, d823, d439`); baseline `outputs/tqa_v3/pilot_val10/` kept untouched.
- **Execution:** Single-pass (`max_repairs = 1`, `mode: stem_and_options`) rewrite preserving original gold letters, ATOMS skills, mechanisms, `opportunity_id`, and V3 distractor roles. Re-verified in **18 fresh isolated subagent contexts** (`S1 × 2`, `S2 × 2` on `0101`/`0823`/`0439`, `S3 × 7` blind concatenated `.mp4`, `S4 × 7` separate per-line `.mp4` clips); `$0` paid API spend.
- **Gate Verdict:** **FAIL** (`S1` cleared `2/7` vs target `>=5/7`; net valid export `0/7` vs target `>=5/7`). Per `TASK.md`, `prompts/tqa_generate_v3.md` was **not** backported; full FAIL-gate audit completed.

### Headline Metrics (Before `val10` → After `rewrite7`, 7 Items)
| Metric | Before | After | Delta / Notes |
|---|---:|---:|---|
| S0 Hard Fail / Lexical Review | `0/7` / `2/7` | `0/7` / **`0/7`** | Both lexical flags (`0016`, `0439`) cleared; option len ratio `1.019–1.087` |
| **S1 Q-only Cleared (`<2/2` conf hit)** | `0/7` | **`2/7`** | `0192` (`0/2` strict) & `0016` (`1/2`); `5/7` remain `2/2` hits (**FAIL bar `>=5/7`**) |
| S1 High-Confidence Hit Runs (of 14) | `11/14` | **`1/14`** | Stem de-leaking slashed high-conf hits (`-91%`), leaving `medium`-conf meta-guesses |
| S2 Transcript Sufficient (tested 3) | `3/3` | `3/3` | `0101`, `0823`, `0439` (`t3b:reassigned_to_t3a_contextual`) |
| **S3 Student Blind Video Agree** | `7/7` | **`7/7`** | `100%` unique anchor & gold match — zero anchor loss from stem de-leaking |
| S4 Core QA (`answer_unique` & `skill_match`) | `7/7` | **`7/7`** | Zero QA uniqueness/identity/gap/show-knowledge failures |
| **S4 Distractor Role Fails (of 21)** | `10/21` | **`2/21`** | **`-80%` reduction**; `5/7` items now `3/3` clean roles (vs `0/7` before) |
| S4 Untouched Claims Clean / Demo 4/4 | `7/7` / `7/7` | `4/7` / `5/7` | Strict S4 caught pre-existing flaws in untouched claims on `0065`, `0016`, `0192` |
| **Final Valid / RL / SFT Exported** | `0/7` | **`0/7`** | `5/7` blocked by S1; the `2/7` clearing S1 (`0016`, `0192`) blocked by untouched claims |

### Per-Item Before → After Summary (`verification_results_7.json`)
| QA ID | S1 Before → After | S3 | Dist Fails | S4 Untouched Claims | Demo | Final `qa_hard` |
|---|---|---|---:|---|---|---|
| `tqa3-val10-0065-q1` | `2/2 (hi=1)` → `2/2 (hi=0)` | PASS | `1 → 0` | `e2,e3` contradicted (punt vs throw) | FAIL | `shortcut:qonly`, `evidence:claim_unsupported` |
| `tqa3-val10-0016-q1` | `2/2 (hi=2)` → **`1/2 (hi=0)`** | PASS | `2 → 0` | `e1` unsup (gap entrance), `e3` contra | FAIL | `evidence:claim_unsupported` |
| `tqa3-val10-0192-q1` | `2/2 (hi=2)` → **`0/2 (hi=0)`** | PASS | `2 → 0` | `e2` unsup (`sorry` in utt 7; hand wave) | PASS | `evidence:claim_unsupported` |
| `tqa3-val10-0190-q1` | `2/2 (hi=2)` → `2/2 (hi=1)` | PASS | `1 → 1` | clean (`e2` `cannot_see` review) | PASS | `shortcut:question_options_only` |
| `tqa3-val10-0101-q1`* | `2/2 (hi=0)` → `2/2 (hi=0)` | PASS | `1 → 1` | clean (`3/3` supported) | PASS | `shortcut:question_options_only` |
| `tqa3-val10-0823-q1` | `2/2 (hi=2)` → `2/2 (hi=0)` | PASS | `2 → 0` | clean (`3/3` supported) | PASS | `shortcut:question_options_only` |
| `tqa3-val10-0439-q1` | `2/2 (hi=2)` → `2/2 (hi=0)` | PASS | `1 → 0` | clean (`3/3` supported) | PASS | `shortcut:question_options_only` |

*\*`tqa3-val10-0101-q1` was auto-selected into the 20% `qonly_rejected_audit_sample.jsonl`.*

### FAIL-Gate Root-Cause Audit (`qonly_and_s4_root_cause_audit.json`)
1. **Option Template Meta-Shortcut (Primary S1 Root Cause, `5/7` fails):** Removing stem trigger leaks collapsed high-confidence Q-only hits (`11/14 → 1/14`) without harming S3 video anchoring (`7/7`). However, V3's distractor mix puts 1–2 off-moment/off-topic distractors (`wrong_time`, `wrong_cause`, `true_fact_wrong_reason`) alongside a 2-way contrast of **[naive literal surface reading vs layered sitcom/subtext punchline]**. Frontier Q-only solvers immediately discard the off-moment options and pick the layered subtext option via benchmark test-wiseness at `medium` confidence. By contrast, `0192` cleared S1 `0/2` (both runs picked wrong `D`) precisely because `A` and `D` were **two parallel non-literal pronoun misunderstandings** of equal pragmatic depth.
2. **S1 `gdqa_text_v1` Calibration:** `gdqa_text_v1.md` nudges forced guessing (*"Pick the option you think is most likely correct anyway"*) while `decide_v3` treats `2/2 medium` meta-guesses as identical to `2/2 high` shortcut leaks (`9/10` surviving hits in `rewrite7` were `medium` confidence).
3. **Untouched `evidence` Claim Fragility (`3/7` strict S4 claim fails, blocking both S1-clearing items `0016` & `0192`):** Fresh strict S4 auditors caught genuine pre-existing flaws in untouched `tqa_card_v1`-derived claims (`d65` utt 9 is a foot punt/kick, not a throw; `d16` utt 8 opens with Glenn already between them after an 11.98s gap; `d192` utt 6 is a hand wave and `"sorry"` is utt 7). Because `tqa_rewrite_v3` cannot revise `evidence` claims and `decide_v3` hard-rejects on any single unsupported claim even when `answer_unique=yes` and `n_independent_evidence>=2`, both S1-clearing QAs were rejected.
4. **Logical Role Conflict (`d101`):** Forcing a `transcript_reading` distractor is impossible when the gold answer itself is the literal sincere reading of the spoken lines.

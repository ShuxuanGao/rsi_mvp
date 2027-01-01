# Next-Stage Task: Resolve S1 Option-Template Meta-Shortcut, S1 Calibration & Evidence-Claim Grounding (Post-`val10_rewrite7` FAIL Gate)

## Context & Prior Gate Outcome
`Exp 02` (`v3_val10_rewrite7_neon`, `outputs/tqa_v3/pilot_val10_rewrite7/`) failed the `>=5/7` rewrite acceptance bar (`0/7` valid exported):
- **What worked:** Neutral stem de-leaking slashed S1 high-confidence hits from `11/14 → 1/14` (`-91%`), cleared S0 lexical flags (`2 → 0`), preserved `7/7` S3 Blind Video unique anchoring & agreement, and cut S4 distractor role failures `10/21 → 2/21` (`-80%`).
- **Why it failed (see `outputs/tqa_v3/pilot_val10_rewrite7/qonly_and_s4_root_cause_audit.json`):**
  1. **Option-template 2-way contrast tell (`5/7` S1 medium-conf hits):** Pairing off-moment distractors with a single `[naive literal foil vs layered sitcom/subtext gold]` contrast lets a frontier Q-only solver guess gold via test-wiseness. By contrast, `d192` cleared S1 `0/2` because two options (`A` and `D`) were parallel non-literal interpretations of equal depth, and `d16` cleared `1/2` because all 4 options were grounded same-topic disputes.
  2. **S1 calibration (`gdqa_text_v1.md` + `verify.py`):** `gdqa_text_v1.md` forces guessing (*"Pick the option you think is most likely correct anyway"*), and `decide_v3` hard-rejects on `2/2 medium` meta-guesses even when `0/2` are high-confidence.
  3. **Untouched pre-existing evidence-claim errors (`3/7` strict S4 fails, blocking both S1-clearing items `d16` and `d192`):** `tqa_rewrite_v3` cannot repair `evidence` claims inherited from `tqa_card_v1` (e.g., `d65` punt vs throw; `d16` unseen gap entrance; `d192` utt 6/7 split).
  4. **Logical distractor role clash (`d101`):** Forcing `transcript_reading` fails whenever the gold answer itself is the literal sincere reading.

## Decision & Design Scope (Before Any Pilot Launch)
1. **Prompt & Schema Design Updates (Offline, `$0` API):**
   - **Symmetric Option Construction (`prompts/tqa_generate_v3.md` & `prompts/tqa_rewrite_v3.md`):**
     - Require neutral visual/temporal stem anchoring (validated by `7/7` S3 pass in `rewrite7`).
     - Ban the `[naive literal foil vs single layered subtext gold]` 2-way giveaway: require at least **2 competing options of equal pragmatic/subtext sophistication** grounded in the same scene topic/moment (e.g., two plausible non-literal states, or two parallel misunderstandings like `d192`), and forbid assigning `transcript_reading` when the gold answer is itself literal/sincere.
   - **Evidence-Claim & Demo Grounding Repair (`prompts/tqa_rewrite_v3.md` & `schemas/tqa_rewrite_v3.schema.json`):**
     - Decide whether `tqa_rewrite_v3` should optionally revise `evidence` claims alongside `evidence_demo` (strictly grounded against clip frames, never crossing gaps) and tighten generator clip-level claim instructions in `prompts/tqa_generate_v3.md`.
   - **S1 Q-only Calibration Audit (`prompts/gdqa_text_v1.md`, `src/rsi_mvp/v3/verify.py`):**
     - Benchmark two calibration options on the 7 items (without relaxing genuine shortcut rejection):
       - (a) Symmetric-option redesign alone under unchanged `gdqa_text_v1` + `decide_v3` (strictest test);
       - (b) Explicit abstention guidance in `gdqa_text_v1` (do not use medium/high confidence for pure sitcom/benchmark meta-guessing) and/or student-scale Q-only comparison.
2. **Controlled Micro-Validation (`val7_v2`, isolated under `outputs/tqa_v3/pilot_val7_template_fix/`):**
   - Apply the updated option-template + claim-grounding rules on the same 7 dialogues (`d65, d16, d192, d190, d101, d823, d439`) with fresh independent `S0 → S4` verification (`$0` paid API).
   - **Pass Gate to Unlock 45-Dialogue Pilot Sign-Off:** `S1` cleared `>= 5/7`, `S3` `>= 6/7`, `S4 + demo_audit` clean `>= 6/7`, net valid export `>= 5/7`, and `tests/test_v3_offline.py` `100%` PASS.

## Hard Constraints (Unchanged)
- Keep `outputs/tqa_v3/pilot_val10/` and `outputs/tqa_v3/pilot_val10_rewrite7/` immutable as historical baselines.
- Do NOT flip `enable_paid_api`, `enable_gpu`, or `training_eligible`, do NOT launch the 45-dialogue Pilot, and do NOT modify Track A (`d:\omni_rsi`).

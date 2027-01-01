# Module Necessity Audit, Closed-Loop Design & Implementation Plan (Task G)

> **Audit Date:** 2026-12-08  
> **Anti-Bloat Rule:** Every module in V3 must justify its existence with an explicit downstream consumer, measurable benefit metric, and proof that a deterministic rule cannot replace it. Zero "architectural ornament" agents are permitted.

---

## 1. Module-by-Module Necessity & Closed-Loop Audit Table

| Module | Status | Input | Output | Downstream Consumer | Why Essential | Replaceable by Deterministic Rule? | Added Cost (List) | Metric for Real Gain | Failure Handling | Duplicate Call Risk |
|---|---|---|---|---|---|---|---|---|---|---|
| **1. Video Registry (`D1`)** | **建议新增** | `merged_annotations.csv`, V1/V2 JSONLs, cache dirs, fingerprint JSONL | `registry.sqlite` + `registry.jsonl` (split locks, cache pointers, cost ledger) | D2 Retrieval, D3 Gate, Export, RSI | Eliminates 100 stranded `batch_03` dialogues, unifies 350 annot & 264 card caches, prevents train/val leakage | **Already 100% deterministic** | `$0` | Cache hit rate (target 100% on 264 cards), 0 split leaks, 0 stranded dialogues | Atomic SQLite transaction; rollback reservation on preflight failure | None (eliminates duplicate calls!) |
| **2. Coarse Filter + Safe Windowing** | **保留+微改** | 871 train dialogues | Eligible full dialogues + conditional R1 (`mb`) & R2 (contiguous gap≤15s sub-windows) | D1 Registry | Recovers 20 intact + up to 187 contiguous dialogues without corrupting temporal continuity | **Already 100% deterministic** | `$0` | Eligible pool expansion (`544 → 705`), `needs_prior_context` reject rate on R2 | Drop any window failing `needs_prior_context` or `<6` lines | None |
| **3. Short-Clip 2fps Fingerprint Patch** | **建议新增** | `<2s` utterance clips + cached IntentBench fingerprints (`outputs/rsi_v1_leakcheck/fp/ib/`) | Updated `clip_coverage` & `hits` per dialogue | D1 Registry, `training_eligible` gate | V2 left 430/450 dialogues `partial` (coverage 0.673); required to unlock `training_eligible=true` | **Already 100% deterministic (CPU)** | `$0` | `clip_coverage ≥ 0.85` across 100% of train/val videos | Flag uncheckable `<0.5s` clips explicitly; exclude any hit | None |
| **4. Capability-Aware Retrieval (`D2`)** | **建议新增** | Registry + ATOMS deficit weights (from IntentBench / Student Pilot) | Ranked `(unit_id, target_atoms_skill, mechanism)` batch queue | Text Annot / D3 Gate | Fixes V2's 77% `intention/social_goal` skew; targets `emotion` (57.5%) & `nonliteral_communication` (42.9%) | **Already 100% deterministic** | `$0` | Skill entropy / min-skill share (`≥10%` each for core ATOMS skills) | Fallback to secondary under-represented skill if primary scarce | None |
| **5. Text Annotation (`text_annot_v1`)** | **保留** | Label-free transcript | `lines`, `dependencies`, `events`, `flags` (`show_knowledge_needed`) | D2/D3 Gate, Evidence Card | Cheaply filters 18% `show_knowledge_needed` scenes before expensive multimodal video calls | No (semantic `show_knowledge` & cross-turn dependency extraction) | `$0.0134`/new dlg (`$0` on 350 cached) | % invalid scenes filtered before multimodal card call | Defer on API error; cache by content hash | Zero (content-hash cache + Registry pointer) |
| **6. Evidence Card (`tqa_card_v1`)** | **保留** | Utterance clips + transcript + text_annot hypotheses | Verified `observations`, `in_scene_facts`, `candidate_points`, `text_reading_check`, `dependency_check` | D3 Evidence Gate, D4 QA Gen, S4 Audit | Grounds QA & distractors in verified visual/audio facts; reusable for 2–3 QAs per video | No (multimodal visual/prosodic fact verification) | `$0.0196`/new dlg (`$0` on 264 cached) | Claim unsupported rate `<2%`; multi-QA reuse ratio `≥1.8` QAs/card | Retry max 1× on schema fail; mark `skip` if 0 verified facts | Zero (content-hash cache + Registry pointer) |
| **7. Evidence Gate (`D3`)** | **建议新增** | Evidence Card + Text Annot + Registry `used_anchor_utts` | Validated `QuestionOpportunity[]` (7 criteria) | D4 QA Generation | Fixes `tqa_v2.py:639` `and` bypass bug; prevents generating QAs on weak/explicit/duplicate anchors | **Already 100% deterministic** | `$0` | Reduction in `tom:explicit_statement` & `evidence:claim_unsupported`; 0 intra-video dupes | Drop weak opportunity before paying `$0.0386` for generation | None (prevents wasted gen calls!) |
| **8. Skill-Conditioned QA Gen (`tqa_generate_v3`)** | **修改** | Clips + transcript + Card + 1–2 `QuestionOpportunity` specs | Structured QA + verified `fact_ids` distractors + concise `evidence_demo` | D5 Verification Cascade | Replaces V2 generic T1/T2 with 7 anti-shortcut mechanisms + ATOMS v1 + embedded SFT demo (no separate Teacher demo call!) | No (creative grounded MCQ + distractor synthesis) | `$0.0386`/dlg (`~$0.019`/cand) | Q-only hard-fail drop (`59.7% → <30%`); first-attempt valid lift (`21.8% → ≥38%`) | Skip slot on insufficient evidence; max 1 retry on schema fail | Low (Registry tracks `used_anchor_utts`) |
| **9. Deterministic Precheck (`D5-S0`)** | **保留+增强** | Generated/rewritten QA | Pass / Hard format fail codes | D5-S1 (or Rewrite) | Catches internal refs, character names, length ratio, paraphrases, dupes at `$0` before paid checks | **Already 100% deterministic** | `$0` | % malformed QAs caught before paid API calls | Route hard format fails directly to 1× rewrite | None |
| **10. Q-only Shortcut Gate (`D5-S1`)** | **保留 (提前短路)** | Question + shuffled options (2×) | `valid_strict` / `valid_standard` / hard reject | S2/S3 (if pass) OR Rewrite (if fail) | Primary defense against text-prior shortcuts; moving it to Stage 1 **saves 48% of verification spend** | No (measures LLM world/linguistic priors) | `$0.0084`/cand (cap `thinking_budget=2048`) | Dollars saved via early short-circuit; correlation with Student `p_blind` | 2/2 conf hit → stop cascade → 1× rewrite | Controlled (2 runs needed for permutation stability) |
| **11. Selective Transcript Ablation (`D5-S2`)** | **恢复 (仅选择性)** | Transcript + Q + options (2×, NO video) | Empirical `modality_verified` (`av_required` vs `text_sufficient`) | S3 Blind / T3b Gate | Only objective proof that T3b / claimed-AV questions truly require video/audio (`MovieRecapsQA` lesson) | No (measures transcript sufficiency) | `$0.0046` on ~25% of QAs (`~$0.0012` amortized) | False AV-claim detection rate; T3b precision | T3b fail → reassign to `T3a` or reject (0 rewrites) | Low (strictly gated to T3b + 25% audit sample) |
| **12. Student-Condition Blind (`D5-S3`)** | **保留 (移至S3)** | Concatenated `d<did>.mp4` + Q + options | `answer`, `anchor`, `anchor_time_s`, `other_defensible_options` | S4 Audit (if pass) | Tests exact student viewing conditions (no transcript, natural-language locating) | No (multimodal independent solve) | `$0.0060`/S1-survivor | Anchor uniqueness rate; blind agreement rate | `anchor` fail → 1× stem rewrite; `blind_disagrees` → reject (no rewrite!) | Zero (runs only after S1+S2 pass) |
| **13. Aligned Evidence Audit (`tqa_audit_v3`, `D5-S4`)** | **修改** | Clips + transcript + QA + evidence + `evidence_demo` | Claim verdicts, distractor role verdicts, ATOMS multi-label match, demo faithfulness | Export | Fixes V2's broken GDQA distractor-role prompt & 5-class capability mismatch; verifies SFT `evidence_demo` against video | No (fine-grained audiovisual claim & demo verification) | `$0.0120`/S3-survivor | Spurious `distractor:role_does_not_hold` drop (`57% → <15%`); spurious `capability_mismatch` drop (`20% → <5%`) | Hard evidence/explicit fail → Reject immediately (0 rewrites) | Zero (runs LAST in cascade!) |
| **14. Targeted Rewrite (`tqa_rewrite_v2`)** | **保留+限流** | Transcript + card notes + QA + failure feedback | Revised QA | Re-enters D5-S0 | Recovers 37%–44% of Q-only / locating failures cheaper than re-carding a new video | No (semantic distractor equalization) | `~$0.018`/repair (with `thinking_budget=4096`) | Repair success rate (target `≥40%`) vs cost of fresh candidate | Strictly max 1 attempt; **never** called on `evidence:*`, `tom:*`, or `blind_disagrees` | Zero (hard cap = 1 attempt) |
| **15. Local Student Pilot (`D6`)** | **建议新增 (GPU)** | Verified QAs + `R1_ckpt` Qwen2.5-Omni (`k=8` full + `k=4` blind) | `p_full, p_blind, video_gain, fmt_rate, perm_consistency, reward_var` | SFT / RLVR / Replay / Reject router | Directly eliminates zero-variance GRPO prompts (`p̂=0,1`) and student text-shortcuts (`2506.05316`, `2611.25776`) | No (measures actual target policy distribution) | **`$0` API** (~2–3 GPU-hr per 600 QAs) | Lift in Round-2 RL non-zero advantage group ratio & `video_gain` | Single-item inference error logged & retried; zero impact on API quota | None (cached per `(ckpt_sha, qa_id)`) |
| **16. CPU Route-Diversity SFT Selector** | **建议新增** | Pilot-routed SFT candidates | Diverse 150–250 SFT set | `sft_train.py` | Prevents Teacher template collapse and maximizes post-RL `pass@8` (`2609.33780`) | **Already 100% deterministic (CPU)** | `$0` | Pre-RL `pass@8` & mixed-rate; post-RL IntentBench gain | Deterministic greedy fallback | None |
| **17. Standalone Qwen2.5-Omni SFT Runner (`sft_train.py`)** | **建议新增** | SFT JSONL + `R1_ckpt` LoRA | Post-SFT PEFT adapter (`r=16, alpha=32`) | Round 2 `rl_train.py --parent-adapter` | Enables clean controlled comparison of Arms A / B / C without mutating `rl_train.py` | No (gradient updates) | **`$0` API** (~30 min on 4 GPUs) | Post-RL `acc_full` & `video_gain` delta (`Arm C vs B vs A`) | Atomic checkpointing; early stop on Epoch 1 if `pass@8` drops | None |

---

## 2. Explicitly Rejected / Deleted / Merged Components (Anti-Complexity Audit)

To strictly obey *"no modules designed merely to look architecturally complete"*:
1. **DELETE / MERGE Scattered Decision Layers:** Merge the 3-layer nested decision spaghetti (`gdqa_pilot.decide()` → `tqa_pilot.decide()` → `tqa_v2.decide()`) into **one single, transparent `decide_v3()` function**.
2. **DELETE Separate Teacher Demonstration Generation Call:** Instead of adding a new `$0.02/QA` Teacher API call to write SFT explanations after QA verification, emit the 1–2 sentence `evidence_demo` *inside* `tqa_generate_v3` (zero extra API calls!) and audit it *inside* `tqa_audit_v3` (zero extra API calls!).
3. **REJECT Extra Planner / Critic / Multi-Agent Debate Loops:** Do NOT add LLM-based Planner or multi-agent debate verifiers to the data pipeline. Deterministic retrieval quotas (`D2`) + cascaded single-model verification (`D5`) + local Student Pilot (`D6`) achieve higher signal at a fraction of the quota.
4. **REJECT Online Attention-Proxy DOTS & Token-Level PEAR:** At 500–800 RLVR prompts, direct offline Student Pilot (`k=8`) is exact and takes <1 hour; closed-API Gemini-3.8-Flash lacks behavior logprobs for exact token-level PEAR.
5. **REJECT LLM-as-a-Judge Online RL Reward:** Keep deterministic verifiable MC reward (`rl_train.py:194-196`) to eliminate reward hacking and GPU/API overhead.
6. **FIX `evaluate()` Protocol Blindspot in `d:\omni_rsi\pipeline.py:59-72`:** Extend evaluation to support both `mode="direct"` (`tokens=8`) and `mode="evidence"` (`tokens=128`), plus `modality="text"` blind control for `video_gain`.

---

## 3. V2 vs V3 Ablation Plan & Closed-Loop Training Feedback

### 3.1 Pipeline & Data Ablations (Executed Sequentially Only After Gate Passes)

| Ablation ID | Comparison | Dataset / Sample Size | Primary Success Metric | Cost |
|---|---|---|---|---:|
| **AB-1 (Cascade Savings)** | V3 Cascade (`S0→S1→S2→S3→S4`) vs V2 Uncascaded (counterfactual replay on V3 Pilot) | 60–100 Pilot candidates | ≥35% verification cost reduction with 0% false-accept increase | `$0` extra (computed from Pilot logs) |
| **AB-2 (V3 Prompt+Gate vs V2)** | V3 (`D3 Gate + tqa_generate_v3 + fixed tqa_audit_v3`) vs V2 baseline (`batch_01+batch_02`) on identical metric definitions | 60–100 Pilot candidates vs 211 V2 items | Q-only hard-fail `<35%` (vs 59.7%); overall valid yield `≥50%` (vs 41.7%); `$ list / valid QA ≤ $0.14` (vs `$0.276`) | Included in Pilot (`$8` list) |
| **AB-3 (T3b Re-Entry Gate)** | `T3b_nonverbal_mind` with strict `confirmed_open` + Transcript Ablation vs V1 T3 (89% transcript-sufficient) | 15–20 Pilot T3b candidates | T3b valid yield `≥20%`; if `<20%`, auto-pause T3b on sitcoms | Included in Pilot |
| **AB-4 (Student Pilot Routing)** | RLVR on Pilot-filtered moderate-difficulty items (`0 < p̂ < 1, video_gain > 0`) vs unfiltered valid items (same N) | 200-item matched RL slice (optional if GPU permits) | Higher `train_val` `video_gain` & non-zero advantage group rate | GPU only |
| **AB-5 (SFT-Before-RL Arms A/B/C)** | **Arm A** (`R1→R2 RL`) vs **Arm B** (`R1→Format SFT→R2 RL`) vs **Arm C** (`R1→Mixed SFT→R2 RL`) | 150–250 SFT + 500–800 RLVR + 80–120 Val + IntentBench | Post-RL `acc_full_direct`, `acc_full_evidence`, `video_gain`, `pass@8`, per-ATOMS skill accuracy | GPU only |

### 3.2 Closed-Loop Training Feedback Architecture (Batch 01 → Batch 02 & Round 2 → Round 3)

```text
[IntentBench ATOMS Profile (Aggregated Metrics ONLY — Zero Item Leakage!)]
                                  +
[Student Pilot Wrong-Option & Pass-Rate Matrix on Batch 01]
                                  │
                                  ▼
         Update D2 Retrieval Weights in Video Registry:
         - Boost under-performing ATOMS skills (e.g. emotion, NLC, belief)
         - Boost mechanisms that triggered highest student error rate
           (e.g., wrong_person / wrong_time / true_fact_wrong_reason)
         - Down-weight saturated skills/mechanisms (p̂ > 0.85)
                                  │
                                  ▼
             Generate Batch 02 (Targeted 350-500 Candidates)
                                  │
                                  ▼
           Student Pilot → SFT / RLVR / Replay → Round 2 RL
                                  │
                                  ▼
      Evaluate on Locked Train-Side Val + Held-Out IntentBench
      (Promote ONLY if acc_full ↑ AND video_gain ≥ baseline AND fmt ≥ 95%)
```

---

## 4. Sequenced Implementation Roadmap & Pre-Execution Gates

> **Current Phase:** Audit & Design COMPLETE. **STOP HERE** — await human review and sign-off before writing code, running generation, or launching GPU jobs.

| Step | Workstream | Deliverable / Action | Estimated Effort | API / GPU Cost | Gate to Proceed |
|---|---|---|---|---:|---|
| **Step 0** | **Human Sign-Off & 117-Item Spot Check** | Resolve open decisions (§5); human spot-check 30 stratified items from existing 117 V2 QAs (15 strict + 15 standard) and flip verified items `training_eligible=true` | 0.5–1 day | `$0` | Gold agreement `≥90%` on existing 117 |
| **Step 1** | **Offline Infrastructure (D1 + D2 + D3 + 2fps FP)** | Implement `registry.py` (ingest all 871 dialogues, 350 annots, 264 cards, unlock `batch_03`'s 100 dialogues), run 2fps short-clip fingerprint patch, lock contiguous `train_val` dialogue blocks, implement `evidence_gate.py` & `decide_v3()` + unit tests | 1–2 days | `$0` | All unit tests pass; 0 split leaks; `clip_coverage ≥ 0.85` |
| **Step 2** | **V3 Prompts, Cascade & CostLedger (D4 + D5)** | Write `tqa_generate_v3.md`, `tqa_audit_v3.md` (fixed roles + ATOMS v1), `tqa_v3.py` with S0→S4 cascade, `CostLedger`, pre-flight probe, `thinking_budget` caps, and mock selftest | 1–2 days | `$0` | Full mock selftest passes; schema & budget tests pass |
| **Step 3** | **V3 Pilot Run (60–100 Candidates)** | Run V3 Pilot on 40 `P2` cached-card dialogues (incl. 15 T3b probes); human audit 20 outputs; verify AB-1/AB-2/AB-3 metrics | 0.5 day | **`≤$8` list (`≤$2` actual)** | Q-only hard-fail `<35%`, yield `≥45%`, human gold `≥90%` |
| **Step 4** | **Batch 01 + Student Pilot (D6)** | Run Batch 01 (350–450 candidates across remaining `P2` + `P3a` + `P4`); run local Qwen2.5-Omni Student Pilot on `Batch 01 + 117 V2`; lock `train_val` (80–100 QAs) & draft SFT pool | 1–2 days | **`≤$32` list (`≤$8` actual)** + ~1.5 GPU-hr | `video_gain > 0` on `≥65%` of items; `0 < p̂ < 1` on `≥45%` |
| **Step 5** | **Batch 02 (Feedback-Guided Scale-Up)** | Update D2 weights from Batch 01 Student Pilot; run Batch 02 (350–500 candidates from `P5` + `P7a` + approved `P7b` sub-windows); run Student Pilot & CPU Route-Diversity selector | 1–2 days | **`≤$35` list (`≤$8.75` actual)** + ~2 GPU-hr | Reach target SFT (`150–250`) + RLVR (`500–800`) + Val (`80–120`) without quality drop |
| **Step 6** | **SFT + Round 2 RL Experiments (Arms A/B/C)** | Implement standalone `sft_train.py` + dual-mode `evaluate()` in `d:\omni_rsi`; run Arms A, B, C on Qwen2.5-Omni; report full metrics & `video_gain` | 2–3 days | `$0` API + GPU training | Compare post-RL `acc_full`, `video_gain`, `pass@8`, and ATOMS skill deltas |

---

## 5. Current Blockers & Decisions Requiring Human Sign-Off

1. **Human Spot-Check Deficit (`training_eligible: false` on all 117 V2 items):** 0/117 existing V2 items have completed `human_spot_check`, and 30 ATOMS IntentBench pilot review rows (`human_review_samples.csv`) are still awaiting review.
2. **Upper Target Volume vs Single-Source MIntRec2.0 Ceiling:** MIntRec2.0 alone cleanly supports ~620–800 total valid QAs (with Card Reuse + safe Tier R1/R2 recovery). Reaching `1,000–1,170` total QAs requires approving either (a) a second audio-visual video pool in Batch 02 (e.g., `IntentQA Train` / `ECF`), or (b) capping the MIntRec2.0-only cycle at ~700–800 high-quality QAs.
3. **Tier R2 Contiguous Sub-Window Recovery (`P7b`, 187 dialogues):** Approve whether Batch 02 may slice gap-separated contiguous sub-scenes (`gap ≤ 15s`, `6–25 lines`, `needs_prior_context == False`) after exhausting the 392 intact coarse-pass dialogues.
4. **Shared API Key Quota Floor & Post-2027-01-01 Pricing:** Confirm current gateway balance, approve raising `min_quota_remaining_usd` from `$5` to `$50` (or issuing an isolated sub-key with `$25 actual` cap), and confirm whether Pilot + Batch 01 will execute before `2027-01-01` (when `gemini-3.8-flash` list price doubles per `cost.py:347`).
5. **SIV-Bench Leakage Verification:** Local `D:\dataset\SIV-Bench-missing\` has 0 videos; confirm whether SIV-Bench contains *Superstore / Friends / Big Bang Theory* clips on the lab server before reporting SIV-Bench as a zero-overlap benchmark.
6. **Student Model Choice for D6 Pilot & Arms A/B/C:** Confirm whether Round 2 SFT + RL targets **Qwen2.5-Omni-7B** (`d:\omni_rsi\configs\qwen25.json`, 4×GPU — consistent with Task E) or **Qwen3-Omni-30B-A3B** (`configs\qwen3.json`, 8×GPU).

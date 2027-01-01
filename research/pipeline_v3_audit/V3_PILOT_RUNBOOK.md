# Track B Pipeline V3 — Pilot Runbook

> **Status:** READY FOR REVIEW — **DO NOT EXECUTE PAID PILOT UNTIL EXPLICIT HUMAN SIGN-OFF.**  
> **Scope:** Track B V3 Pilot (`45` cached-card `P2` dialogues → `85` D3-admitted candidate opportunities, including `20` `T3b_nonverbal_mind` probes).

---

## 1. Pre-Pilot Offline Checklist (Zero Cost, CPU Only)

Execute and verify ALL items below before flipping `enable_paid_api: true`:

### Step 1.1: Complete Human 30-Item Spot-Check of Historical 117 V2 QAs
1. Open `d:\rsi_mvp\outputs\tqa_v3\spotcheck_117\review_117_spotcheck.html` in a local browser (or fill `spotcheck_30.csv`).
2. Watch each local video (`outputs/tqa_v2/videos/d<did>.mp4`) before grading gold; export `human_spotcheck_results.jsonl`.
3. Score results (read-only; never auto-flips `training_eligible`):
```powershell
Set-Location d:\rsi_mvp
python tools\v3_spotcheck.py score --results outputs\tqa_v3\spotcheck_117\human_spotcheck_results.jsonl
```
- **Gate:** `gold_correct_rate >= 0.90` across all 30 reviewed items.

### Step 1.2: Finish 2-fps Short-Clip Fingerprint Patch on P1 + Pilot + Val Dialogues (CPU Only, `$0`)
```powershell
Set-Location d:\rsi_mvp
python tools\tqa_v3.py fingerprint-patch --partitions P1_round1_rl
python tools\tqa_v3.py fingerprint-patch --partitions P2_cached_card_zero_valid
```
- **Gate:** `hits == 0` against all 633 IntentBench videos; `mean_clip_coverage >= 0.95`. (`sivbench_status` remains `"unchecked"` until lab-server SIV-Bench verification.)

### Step 1.3: Verify Offline Tests & Dry-Run Plan
```powershell
Set-Location d:\rsi_mvp
python tests\test_v3_offline.py -v
python tools\tqa_v3.py plan-pilot
```
- Confirm `outputs/tqa_v3/pilot_plan_dryrun.json` shows:
  - `planned_dialogues: 45` (100% `P2_cached_card_zero_valid`)
  - `cache_hits_expected`: `text_annot: 45`, `evidence_card: 45` (`$0` annot/card cost!)
  - `admitted_opportunities: 85`, `admitted_t3b_probes: 20`.

---

## 2. Pilot Call Volume & Budget Estimate

Because all 45 Pilot dialogues come from `P2_cached_card_zero_valid`, **Text Annotation (`45×`) and Evidence Card (`45×`) are 100% cache hits (`$0`)**.

| Stage | Expected Calls (85 Opportunities) | Unit List Cost (`gemini-3.8-flash`) | Projected List Cost | Reference `0.25×` Actual* |
|---|---:|---:|---:|---:|
| `tqa_annot` / `tqa_card` | 0 API (45+45 cached) | `$0.0000` | **$0.00** | $0.00 |
| `tqa_generate_v3` | ~45 calls (1–2 opps/call) | `$0.0386` | **$1.74** | $0.43 |
| `S1: gdqa_text_qonly` (2×, initial + ~30 rewrites) | ~230 calls | `$0.0042` | **$0.97** | $0.24 |
| `S2: tqa_transcript_ablation` (2× on 20 T3b + ~12 AV sample) | ~64 calls | `$0.0023` | **$0.15** | $0.04 |
| `S3: student_blind` (survivors of S1/S2, ~80 calls incl. rewrites) | ~80 calls | `$0.0060` | **$0.48** | $0.12 |
| `S4: tqa_audit_v3` (survivors of S3, ~72 calls) | ~72 calls | `$0.0120` | **$0.86** | $0.22 |
| `tqa_rewrite_v3` (max 1× on ~30 repairable items, `think<=4096`) | ~30 calls | `$0.0180` | **$0.54** | $0.14 |
| **Projected Pilot Total** | **~521 API calls** | — | **~$4.74 list** | **~$1.19 actual*** |
| **Hard Configured Cap (`configs/tqa_v3.yaml`)** | **700 calls** | — | **$8.00 list** | **~$2.00 actual*** |

*\*Actual spend is strictly governed by real gateway billing; note `cost.py:347` indicates `gemini-3.8-flash` list price doubles on 2027-01-01.*

---

## 3. Pilot Launch Protocol (Requires Human Approval First)

Once Phase 0 is signed off and the real API driver hook in `tools/tqa_v3.py:cmd_run_pilot` is enabled:

1. **Free Pre-Flight Probe:** Verify gateway DNS + `/v1/usage` returns HTTP 200 and remaining quota `>= $50.0` (`min_quota_remaining_usd`).
2. **Flip Latch Explicitly:** Set `safety.enable_paid_api: true` in `configs/tqa_v3.yaml` (keep `safety.enable_gpu: false`).
3. **Launch Pilot:**
```powershell
Set-Location d:\rsi_mvp
python tools\tqa_v3.py run-pilot --approved
```
4. **Reset Latch Immediately After Pilot:** Set `safety.enable_paid_api: false` in `configs/tqa_v3.yaml`.

---

## 4. Automatic Stop Conditions & Recovery

| Condition | Threshold (`configs/tqa_v3.yaml`) | System Behavior |
|---|---|---|
| **Pilot List Budget Cap** | `> $8.00` list OR `> 700` calls | Raises `BudgetExceeded`, flushes ledger, releases unfinished Registry reservations cleanly |
| **Global Track B Cap** | `> $75.00` list OR `> 6,000` calls | Hard stop across all batches |
| **Shared Key Quota Floor** | Gateway remaining `< $50.00` | Immediate stop so concurrent Track A / other jobs are never starved |
| **Network Breaker** | `12` consecutive transport/timeout errors | Probes DNS + `/v1/usage`, logs `incomplete_call`, pauses batch; run `release_incomplete_batch` on resume |
| **API Failure Share** | `unresolved_call_share > 0.15` | Stops as **API failure** (never misclassified as low data yield) |
| **Quality Yield Floor** | `valid_rate_over_decided < 0.25` after `>= 30` decided QAs | Pauses Pilot for prompt/gate inspection before burning remaining budget |
| **T3b Auto-Pause Rule** | `< 20%` valid rate on Pilot T3b probes (i.e., `< 4/20` surviving S2 Transcript Ablation + S3/S4) | Freezes `T3b_nonverbal_mind` on MIntRec2.0 sitcoms for Batch 01/02 and routes `confirmed_open` opportunities to `T3a_contextual_mind` |

---

## 5. Post-Pilot Human Review Entry Points (Required Before Batch 01)

After Pilot completes, inspect **two** mandatory human review queues before approving Batch 01:

1. **Valid QA & Demonstration Spot-Check (20 Stratified Pilot Items):**
   - Source: `outputs/tqa_v3/pilot/export/{rlvr_candidates.jsonl, sft_candidates.jsonl}`
   - Verify: (a) gold answer agreement **`>= 90%`**, (b) `eligible_for_sft` demonstrations contain zero hallucinated visual/vocal cues, (c) ATOMS primary skill labels match human judgment.
2. **Q-only Rejected False-Reject Audit (`qonly_rejected_audit_sample.jsonl`):**
   - Automatically exports 20% of `shortcut:question_options_only` rejections (`pipeline.py:export_v3_datasets`).
   - Human checks whether Q-only is rejecting genuinely good multimodal questions (if false-reject rate `> 25%`, calibrate `gdqa_text_v1` prompt/confidence threshold before Batch 01).
3. **Go / No-Go Gate to Batch 01:**
   - Q-only hard-fail rate **`< 35%`** (vs V2 `59.7%`);
   - Decided QA valid yield **`>= 45%`** (vs V2 `41.7%`);
   - List cost per valid QA **`<= $0.14`** (vs V2 `$0.276`);
   - Human 20-item gold agreement **`>= 90%`**.

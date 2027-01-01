# Quota, Cost Model & Scale-Up Plan (Task F)

> **Plan Date:** 2026-12-08  
> **Cost Basis:** Ground-truth per-request token & cost logs from `outputs/tqa_v2/{history,batch_01,batch_02}/requests.jsonl` using `gemini-3.8-flash` (`$0.75/M` input, `$3.75/M` output+thinking; gateway actual = **`0.25×` list**).  
> **Important Pricing Alert (`src/rsi_mvp/cost.py:347-348`):** `gemini-3.8-flash` list price is noted in `cost.py` to double on **2027-01-01** (`2.0×`). All figures below are shown at **current Dec 2026 rates** (with a `2.0×` post-Jan-1 contingency note).

---

## 1. Ground-Truth Historical Unit Costs (V2 Measured)

| Pipeline Stage (`task`) | V2 Calls (`b01+b02`) | Avg Input Tok | Avg Output Tok | Avg Thinking Tok | Measured List / Call | Measured Actual / Call (`0.25×`) | V3 Optimization |
|---|---:|---:|---:|---:|---:|---:|---|
| `tqa_annot` | 202 | 1,538 | 1,354 | 1,914 | **$0.0134** | $0.0034 | Skip on 350 cached dialogues (100% cache hit!) |
| `tqa_card` | 167 | 5,856 | 2,747 | 1,304 | **$0.0196** | $0.0049 | Skip on 264 cached cards (100% cache hit!) |
| `tqa_generate` | 165 | 8,784 | 1,254 | 7,292 | **$0.0386** | $0.0097 | Up to 2–3 pre-gated opportunities/call → `$0.019–$0.024`/candidate |
| `gdqa_text_qonly` (2 runs) | 636 | 614 | 56 | 942 | **$0.0084** (2×) | $0.0021 | Runs FIRST in cascade (S1); stops 25%–35% before video calls |
| `text_transcript` (2 runs, V1 ref) | 315 | 820 | 60 | 397 | **$0.0046** (2×) | $0.0012 | Selective S2 ONLY on T3b + 25% AV audit sample (~$0.0012 amortized) |
| `student_blind` | 325 | 4,320 | 228 | 506 | **$0.0060** | $0.0015 | Runs ONLY after S1+S2 pass (S3) |
| `gdqa_audit` → `tqa_audit_v3` | 323 | 5,737 | 554 | 1,503 | **$0.0120** | $0.0030 | Runs ONLY after S3 pass (S4) |
| `tqa_rewrite` | 113 | 2,469 | 279 | 7,340 | **$0.0303** | $0.0076 | Triggered ONLY on repairable S0/S1/S3 fails; cap `thinking_budget` to cut 7.3k thinking bloat (~$0.015–$0.020 target) |

### V2 Baseline vs V3 Projected Funnel Yield & Cost per Valid QA

| Metric | V2 Actual (`batch_01 + batch_02`) | V3 Conservative Estimate (New Dialogue) | V3 Card-Reuse Estimate (158 P2 + P1 Cards) |
|---|---:|---:|---:|
| Text-Annot Cache Hit Rate | 0% | 17% (40 `P3a` / 234 fresh) | **100%** |
| Evidence-Card Cache Hit Rate | 0% | 0% | **100%** |
| Candidate QAs / Carded Dialogue | 1.29 (`211/164`) | **1.8 – 2.2** (multi-opportunity gate) | **1.8 – 2.2** |
| First-Attempt Valid Rate | 21.8% (`46/211`) | **38% – 45%** (upstream anti-shortcut + fixed ATOMS audit) | **38% – 45%** |
| Repair Trigger Rate | 53.6% (`113/211`) | **35% – 40%** (repairable only) | **35% – 40%** |
| Repair Success Rate | 37.2% (`42/113`) | **40% – 45%** | **40% – 45%** |
| **Overall Candidate → Valid Yield** | **41.7%** (`88/211`) | **52% – 60%** (plan on **55%**) | **52% – 60%** (plan on **55%**) |
| **Valid QAs / Dialogue** | **0.54** (`88/164` carded; `0.44` selected) | **1.00 – 1.25** | **1.00 – 1.25** |
| **Expected List Cost / Candidate QA** | `$0.115` | **`$0.068`** | **`$0.048`** |
| **Expected List Cost / Valid QA** | **`$0.276`** (`$0.069` actual) | **`$0.124`** (**`$0.031` actual**) | **`$0.087`** (**`$0.022` actual**) |

> **Why V3 Cuts Unit Cost by ~55%–68%:** (1) Reusing 264 paid cards saves `$0.033`/dialogue; (2) Fixing `tom:capability_mismatch` recovers ~15–20% yield immediately; (3) Cascaded verification eliminates `$0.018` video calls on every Q-only failure; (4) Pre-gated multi-opportunity extraction lifts candidates/dialogue from 1.29 → ~2.0, amortizing card+gen costs.

---

## 2. Target Volume Feasibility vs MIntRec2.0 Video Supply

Planning targets (strictly subordinate to quality — **never relax quality gates to hit counts**):
- **SFT Pool:** `150–250` independent questions
- **Round 2 RLVR Pool:** `500–800` independent questions (includes existing usable portion of 117 V2 QAs after Student Pilot filtering, est. ~70–85 surviving `0 < p̂ < 1`)
- **Independent Train-Side Val:** `80–120` questions (100% `valid_strict`, contiguous dialogue blocks per show, human-verified)
- **Combined Valid QA Target:** **`730–1,170` total valid QAs** → **`613–1,053` NEW valid QAs** on top of the existing 117 V2 QAs.

### Exact Supply Math on MIntRec2.0 Train (`871` Dialogues)

| Source Tier (from `VIDEO_POOL_INVENTORY.md`) | Dialogue Units | Expected New Candidates (1.8–2.2/dlg) | Expected New Valid QAs (50%–58% yield) | Estimated List Cost | Estimated Actual Cost (`0.25×`) |
|---|---:|---:|---:|---:|---:|
| **Tier 0: Card Reuse (`P2` 158 zero-valid + `P1` ~70 multi-QA headroom)** | 158–228 | 300–420 | **165–240** | $14.40–$20.20 | $3.60–$5.05 |
| **Tier 1: Uncarded Fresh Coarse (`P3a` 40 annot + `P4` 100 `batch_03` + `P5` 94)** | 234 *(~195 after ~17% `show_knowledge` drop)* | 350–430 | **190–250** | $23.80–$29.20 | $5.95–$7.30 |
| **Subtotal (Zero Coarse-Rule Relaxation)** | **353–423** | **650–850** | **355–490** (+117 V2 = **472–607 total**) | **$38.20–$49.40** | **$9.55–$12.35** |
| **Tier R1: Intact `mb > 22MB` Re-encode Recovery (`P7a`)** | 20 *(~17 eligible)* | 30–38 | **16–22** | $2.10–$2.60 | $0.53–$0.65 |
| **Tier R2: Strict Contiguous Sub-Window Recovery (`P7b`)** | 187 *(~140 eligible after `needs_prior_context` & `show_knowledge`)* | 240–300 | **130–175** | $16.50–$20.50 | $4.13–$5.13 |
| **MIntRec2.0 Full Ceiling (All Safe Tiers + 117 V2)** | **~510–580** | **920–1,188** | **501–687 new** (**618–804 total**) | **$56.80–$72.50** | **$14.20–$18.13** |

**Honest Capacity Conclusion (Critical Finding!):**
- Using **MIntRec2.0 alone** (even with Card Reuse + Tier R1/R2 safe window recovery), we can cleanly and cheaply reach the **lower-to-mid planning band (`~620–800` total valid QAs, costing only `$14–$18` actual USD!)** — enough for **~150–180 SFT + ~400–520 RLVR + ~80–100 Val** without compromising quality!
- Reaching the **upper band (`1,000–1,170` total valid QAs)** *without* over-mining >3 QAs per sitcom dialogue or relaxing shortcut gates will **require onboarding a second audio-visual video pool in Batch 02** (e.g., `IntentQA Train` or `ECF/MECPE`, verified leak-free vs IntentBench) OR accepting a slightly tighter high-quality RLVR target (`450–550` RLVR + `180` SFT + `90` Val = `720–820` total). **Never lower verification standards to hit 1,170 on MIntRec2.0 alone.**

---

## 3. Phased Execution Plan (Pilot → Batch 01 → Adaptive Batch 02)

| Phase | Source Dialogues | Target Candidates | Expected Valid QAs | API Budget Cap (List / Actual) | Go / No-Go Gate to Next Phase |
|---|---|---:|---:|---:|---|
| **Phase 0: Offline Prep** | All 871 indexed in Registry; 2-fps short-clip fingerprint patch; lock `train_val` dialogue blocks | 0 | 0 | **$0 / $0** | Registry unit tests pass; 0 split overlaps; ≥95% clip fingerprint coverage |
| **Phase 1: V3 Pilot** | 40 dialogues from `P2` (cached cards, mix of `emotion`, `belief`, `intention`, `desire`, + 15 `T3b` probes) | **60–100** | **35–60** | **$8.00 list** (`$2.00` actual) | (1) Q-only hard-fail rate **< 35%** (down from V2 59.7%); (2) overall valid yield **≥ 45%**; (3) unit list cost **≤ $0.15/valid QA**; (4) 20-item human spot-check gold agreement **≥ 90%**; (5) decide T3b keep vs pause (`≥ 20%` T3b yield) |
| **Phase 2: Batch 01** | Remaining `P2` cards (~118) + `P3a` (40) + `P4` (`batch_03` 100) → ~230 eligible | **350–450** | **190–260** | **$32.00 list** (`$8.00` actual) | Run **Student Pilot** on `Batch 01 + 117 V2` (~320–380 QAs); verify `video_gain > 0` rate **≥ 65%** & `0 < p̂ < 1` rate **≥ 45%**; lock `train_val` (80–100 QAs) and first SFT set (~150–180 QAs) |
| **Phase 3: Batch 02 (Adaptive)** | `P5` (94) + `P7a` (20) + targeted `P7b` sub-windows (up to 140) + optional external pool if upper-band target approved | **350–500** *(sized by Batch 01 yield & ATOMS gaps)* | **190–290** | **$35.00 list** (`$8.75` actual) | Allocate 100% of Batch 02 retrieval weights using **Student Pilot wrong-option & ATOMS deficit matrix** from Batch 01! |
| **Total Planned Envelope** | ~450–550 dialogues | **760–1,050** | **415–610 new** (+117 V2 = **532–727**; up to ~800 with P1 reuse) | **$75.00 list** (**$18.75 actual**; `$37.50` actual if after 2027-01-01) | Strict per-batch manual sign-off before advancing |

---

## 4. Student Pilot GPU Cost Estimate (`Qwen2.5-Omni 7B`, Local GPU Only, `$0` API)

- **Workload per Candidate QA:** `k = 8` full multimodal rollouts (4 `direct` @ 8 tok + 4 `evidence` @ ~70 avg tok) + `k = 4` text-only blind rollouts (8 tok).
- **Estimated Latency (`Qwen2.5-Omni-7B` BF16, 4×GPU data-parallel inference, `nframes=64, max_pixels=200704`):**
  - Video decode + prefill (`build_inputs` cached once per `(video, mode)`!): ~1.5–2.5s per video;
  - 4 `direct` + 4 `evidence` generations on 1 GPU: ~8–12s/QA;
  - Across **4 GPUs** (sharded by `dialogue_id` with zero inter-GPU sync!): ~**2.5–3.5s/QA effective throughput** (~1,000–1,400 QAs/hour).
- **Compute Budget:**
  - Pilot (`50 QAs`): **< 5 minutes** on 4 GPUs (or ~15 min on 1 idle GPU).
  - Batch 01 + V2 (`~380 QAs`): **~20–30 minutes** on 4 GPUs (~1.5 GPU-hours total).
  - Full Pool (`~800 QAs`): **~45–60 minutes** on 4 GPUs (~3–4 GPU-hours total).
- **Zero Impact on Active RSI Training:** Student Pilot is completely decoupled and runs ONLY during scheduled idle GPU windows (or on 1 dedicated spare GPU) after offline/API generation completes.

---

## 5. Global Budget Ledger, Stop Rules & Concurrent RSI Resource Isolation

### 5.1 Unified Global Budget Ledger (`src/rsi_mvp/cost.py:CostLedger` Wired into V3)
- Wire `CostLedger` directly into V3's `Caller` (fixing V2's omission where `tqa_v2.py` didn't instantiate `CostLedger` and relied on contaminated overlapping `GatewayMeter` deltas).
- Every single attempt (including cache hits, retries, and `MAX_TOKENS` truncations) appends an immutable row to `outputs/tqa_v3/cost/global_ledger.jsonl` with: `run_id`, `unit_id`, `qa_id`, `stage`, `task`, `primary_skill`, `cached`, `prompt_tokens`, `candidates_tokens`, `thoughts_tokens`, `list_usd`, `derived_actual_usd`, `response_id`, `error_kind`.
- Enforce **four hard guards**:
  1. **Per-Batch List Cap:** Pilot `$8`, Batch 01 `$32`, Batch 02 `$35` (hard stop before dispatch).
  2. **Per-Stage Call Cap & Retry Cap:** `max_attempts = 2` (down from 3 — saves retries on schema failures), `max_repairs = 1`, explicit `thinking_budget` cap on `tqa_rewrite` (`4096`) and `gdqa_text_qonly` (`2048`) to prevent runaway thinking bills (remember Text-only thinking runaway wasted 23% in Neon audit!).
  3. **Shared-Key Quota Floor:** Raise `min_quota_remaining_usd` from V2's dangerous `$5.0` back to **`$50.0`** (or dedicated sub-key with isolated cap) so V3 can NEVER starve concurrent RSI runs!
  4. **Pre-Flight 3-Probe Health Check & Fixed Stop Rules (Preventing V2's `batch_03` Outage Bug):**
     - Before opening any new batch or calling `annotate`, run 1 free `/v1/usage` + DNS probe (0 quota) and verify `HTTP 200`; if down, abort **before** reserving dialogues!
     - `NetBreaker`: 12 consecutive transport/timeout errors → trip & pause (down from 24 to fail faster).
     - `max_unresolved_call_share: 0.15` → stops as **API failure** (never counted as low yield; never advances to next batch).
     - `min_valid_rate_over_decided: 0.25` (checked every 50 decided candidates) → triggers automatic quality pause for human inspection instead of burning the remaining batch!

### 5.2 Resource & Quota Isolation While RSI Runs Concurrently
1. **CPU/Network-Only Data Generation:** V3 stages D1–D5 use **zero GPU** (only CPU `ffmpeg` + HTTP API calls), so they never contend with RSI's GPU memory or NCCL communication.
2. **File & Directory Isolation:** V3 reads V1/V2 outputs **strictly read-only** and writes exclusively under `d:\rsi_mvp\outputs\tqa_v3\`. No writes to `d:\omni_rsi\`, `outputs\tqa_v2\`, or live training manifests.
3. **API Quota Isolation:** Use `CostLedger`'s per-request local accounting as the authoritative V3 spend cap (never rely on key-wide `/v1/usage` delta alone, which gets contaminated when RSI or ATOMS annotation uses the same key); if a dedicated sub-key is available on the gateway, assign V3 its own `$25 actual` sub-key cap.
4. **GPU Scheduling for D6 Student Pilot:** Run Student Pilot strictly as an offline batch job between RSI training rounds (or via `CUDA_VISIBLE_DEVICES` pinned to an unassigned GPU) using read-only checkpoint paths.

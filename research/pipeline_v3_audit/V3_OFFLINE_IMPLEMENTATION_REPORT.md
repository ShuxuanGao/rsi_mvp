# Pipeline V3 Offline Implementation Report (Phase 0A / 0B / 0C)

> **Date:** 2026-12-08  
> **Track:** Track B (`track_b_external_teacher`, `D:\rsi_mvp`)  
> **Safety Confirmation:** 0 paid API calls, 0 GPU jobs, 0 modifications to Track A (`D:\omni_rsi`) or V1/V2 historical code/outputs.

---

## 1. Implementation Status Summary

### Completed (Phase 0A + 0B + 0C)
1. **Isolated V3 Configuration & Safety Latches:** Created `configs/tqa_v3.yaml` and `src/rsi_mvp/v3/config.py` with `enable_paid_api: false`, `enable_gpu: false`, `allow_auto_flip_training_eligible: false`, and hard `assert_not_track_a()` path guard.
2. **SQLite Video Registry + JSONL Snapshot (`src/rsi_mvp/v3/registry.py`):** Built live `outputs/tqa_v3/registry.sqlite` and `outputs/tqa_v3/registry.jsonl` covering all **871** MIntRec2.0 Train dialogues with mutually exclusive partitions (`P1: 106`, `P2: 158`, `P3a: 40`, `P3b: 46`, `P4_batch03_recovered: 100`, `P5: 94`, `P6: 17`, `P7a_tier_r1: 20`, `P7b_tier_r2_trial: 20`, `P7b_tier_r2_deferred: 167`, `P7c: 103`), historical cache index (`350` text annotations, `264` evidence cards, `117` V2 valid QAs, `198` rendered video SHA-256 hashes), Split Lock (`476` train, `62` val, `0` cross-dialogue/cross-SHA/Round-1 leaks), and atomic batch reservation/release.
3. **2-fps Short-Clip Fingerprint Patch (`src/rsi_mvp/v3/fingerprint.py`):** Verified via CPU smoke on 5 `P1_round1_rl` dialogues — lifted mean `clip_coverage` from ~0.67 to **1.000 (5/5 full)**, **0** IntentBench hits, `sivbench_status="unchecked"`.
4. **Independent Track B Global Budget Ledger (`src/rsi_mvp/v3/budget.py`):** Append-only ledger with batch (`$8 / $32 / $35` list) and global (`$75` list, `6000` calls) hard pre-call stops.
5. **D2 ATOMS Capability Retrieval (`src/rsi_mvp/v3/retrieval.py`):** Fixed Batch-1 soft quotas (`20/20/15/10/10/10/10/5`), MIntRec labels strictly restricted to offline retrieval priors, Pilot dry-run (`outputs/tqa_v3/pilot_plan_dryrun.json`) planned **45** `P2` cached-card dialogues (`90` slots, **100%** annot/card cache hit, **85** D3-admitted opportunities, exactly **20** T3b probes).
6. **D3 Evidence Gate (`src/rsi_mvp/v3/evidence_gate.py`):** Fixed V2's `scene_verdict` bypass bug, enforced disjoint anchors, distractor fact support, ≤1 T3b probe/dialogue, and structural-only scope boundary.
7. **V3 Prompts, Schemas, D5 Cascaded Verification & Unified `decide_v3` (`prompts/tqa_*_v3.md`, `schemas/tqa_*_v3.schema.json`, `src/rsi_mvp/v3/verify.py`, `pipeline.py`):** Exact V3 distractor-role alignment, ATOMS v1 multi-label + `unmapped`, S0→S4 early short-circuit, single-attempt targeted rewrite, independent `eligible_for_rl` vs `eligible_for_sft`, `incomplete_call`-free stats, Q-only rejected audit sampling, 15 mandatory lineage fields, and dual-mode Student Pilot metric contract.
8. **Historical 117-QA Stratified Spot-Check Pack & Review Tool (`tools/v3_spotcheck.py`):** Generated 30 stratified items (`15 valid_strict + 15 valid_standard`, `29` unique dialogues, across all 3 runs, 3 shows, 2 targets, 5 capabilities) into `outputs/tqa_v3/spotcheck_117/{spotcheck_30.jsonl, spotcheck_30.csv, review_117_spotcheck.html}` without touching `training_eligible=false`.
9. **Phase 0C Offline Test Suite (`tests/test_v3_offline.py`):** **11/11 tests PASS** in 1.73s.

### Not Yet Completed (Intentionally Deferred / Gated)
- Real Gemini API execution wiring inside `tools/tqa_v3.py:cmd_run_pilot` (blocked by design until Phase 0 sign-off & `enable_paid_api=true`).
- Full-pool CPU 2-fps fingerprint run across all `106` P1 + `45` Pilot + `62` Val dialogues (verified on 5 P1 dialogues; full batch ~5–10 min CPU ready to run offline via CLI).
- Track B standalone `sft_train.py` + dual-mode `evaluate()` compatibility implementation (deferred to pre-GPU stage after Pilot & remote checkpoint audit).
- Human completion of the 30-item 117-QA spot-check (`outputs/tqa_v3/spotcheck_117/review_117_spotcheck.html`).

---

## 2. Active Blockers

1. **Remote `tom-gpu` Checkpoint Lineage Verification (UNVERIFIED locally):** Must inspect `/dataset-2089190307977498624/gaoshuxuan/qwen25_mixed_grpo_20261201_083308/final/{trainer_state.json,adapter_config.json}` on `tom-gpu` to confirm base model (`qwen2.5_omni` vs `mdpe_qwen25_omni_32k`) and zero Track A contamination before any Track B GPU training.
2. **Human 117-QA Spot-Check Pending:** Historical 117 QAs remain `training_eligible=false` until the 30-item spot-check reaches `≥90%` gold agreement AND full P1 2-fps fingerprinting finishes.
3. **SIV-Bench Media Missing Locally:** `D:\dataset\SIV-Bench-missing\` contains 0 MP4s; all units remain marked `sivbench_status="unchecked"`.
4. **Live Gateway Quota Check Pending:** Must confirm current shared key balance and whether Pilot runs before `2027-01-01` (2× price increase note in `cost.py:347`).

---

## 3. Complete File Change Manifest (Track B Only)

| File Path | Action | Role / Downstream Consumer |
|---|---|---|
| `d:\rsi_mvp\configs\tqa_v3.yaml` | Created | Isolated Track B V3 config, quotas, budget caps, safety latches |
| `d:\rsi_mvp\src\rsi_mvp\v3\__init__.py` | Created | Shared ATOMS v1, distractor roles, mechanisms, 15 lineage constants |
| `d:\rsi_mvp\src\rsi_mvp\v3\config.py` | Created | Config loader & API / GPU / Track A safety guards |
| `d:\rsi_mvp\src\rsi_mvp\v3\budget.py` | Created | Global + per-batch Track B budget ledger (`GlobalBudgetLedger`) |
| `d:\rsi_mvp\src\rsi_mvp\v3\fingerprint.py` | Created | 2-fps short-clip dHash/color IntentBench overlap + SHA-256 |
| `d:\rsi_mvp\src\rsi_mvp\v3\registry.py` | Created | SQLite Video Registry, cache index, split lock, batch reserve/release |
| `d:\rsi_mvp\src\rsi_mvp\v3\retrieval.py` | Created | D2 fixed-quota ATOMS candidate retriever |
| `d:\rsi_mvp\src\rsi_mvp\v3\evidence_gate.py` | Created | D3 structural `QuestionOpportunity` extractor |
| `d:\rsi_mvp\src\rsi_mvp\v3\verify.py` | Created | D5 S0→S4 cascade, unified `decide_v3`, 1× rewrite, clean stats |
| `d:\rsi_mvp\src\rsi_mvp\v3\pipeline.py` | Created | Export lineage builder, dedup, Q-only audit sample, dual-mode Pilot contract |
| `d:\rsi_mvp\prompts\tqa_generate_v3.md` | Created | Opportunity-driven 7-mechanism QA + embedded `evidence_demo` prompt |
| `d:\rsi_mvp\prompts\tqa_audit_v3.md` | Created | Fixed V3 role + ATOMS v1 multi-label + independent `demo_audit` prompt |
| `d:\rsi_mvp\prompts\tqa_rewrite_v3.md` | Created | Single-attempt targeted rewrite prompt |
| `d:\rsi_mvp\schemas\tqa_qa_v3.schema.json` | Created | Strict JSON schema for V3 generator |
| `d:\rsi_mvp\schemas\tqa_audit_v3.schema.json` | Created | Strict JSON schema for V3 auditor (roles matched 100% with generator) |
| `d:\rsi_mvp\schemas\tqa_rewrite_v3.schema.json` | Created | Strict JSON schema for V3 rewrite |
| `d:\rsi_mvp\tools\tqa_v3.py` | Created | Track B V3 CLI (`init-registry`, `plan-pilot`, `fingerprint-patch`, gated `run-*`) |
| `d:\rsi_mvp\tools\v3_spotcheck.py` | Created | Stratified 30-item spot-check builder & human score CLI |
| `d:\rsi_mvp\tests\test_v3_offline.py` | Created | 11-test Phase 0C offline verification suite |
| `d:\rsi_mvp\outputs\tqa_v3\registry.sqlite` & `registry.jsonl` | Generated | Live Track B 871-dialogue SQLite Registry & JSONL snapshot |
| `d:\rsi_mvp\outputs\tqa_v3\pilot_plan_dryrun.json` | Generated | Dry-run Pilot plan (45 P2 cached cards, 85 opportunities, 20 T3b probes) |
| `d:\rsi_mvp\outputs\tqa_v3\spotcheck_117\*` | Generated | 30-item spot-check JSONL, CSV, manifest, standalone HTML review page |
| `d:\rsi_mvp\outputs\tqa_v3\fingerprints\d*_2fps.json` | Generated | 5 P1 smoke 2-fps fingerprint cache files |

**Original V1/V2 files modified:** `0`. **Track A (`D:\omni_rsi`) files modified by Track B:** `0`.

---

## 4. Phase 0C Offline Test & Dry-Run Results

```text
Command: python tests\test_v3_offline.py -v
test_01_registry_counts_and_historical_caches ... ok   (871 total, 350 annot, 264 cards, 117 V2 QAs, 100 batch_03, 20 R2 trial)
test_02_batch_reservation_and_release_on_interrupt ... ok
test_03_split_integrity_no_leakage ... ok              (476 train, 62 val, 0 cross-did, 0 cross-sha, 0 P1 in val)
test_04_qonly_short_circuit_blocks_video_calls ... ok  (2 Q-only calls; 0 video calls; short_circuited_at=S1_qonly)
test_05_schema_role_and_atoms_alignment ... ok         (gen_roles - {correct} == aud_roles == DISTRACTOR_ROLES)
test_06_rewrite_cap_and_full_reverification ... ok     (strictly <=1 rewrite; re-enters S0->S4)
test_07_incomplete_call_excluded_from_stats ... ok     (decided=2, incomplete=1, repair_success_rate=1.0)
test_08_independent_sft_rl_admission_and_lineage_and_pilot ... ok  (failed demo -> eligible_for_rl=True, eligible_for_sft=False; 15 lineage fields; separated direct/evidence Pilot)
test_09_budget_cap_hard_stop ... ok                    (raises BudgetExceeded cleanly; cache hits = $0)
test_10_safety_latches_and_track_a_isolation ... ok    (paid API, GPU, and D:\omni_rsi writes raise SafetyBlockedError)
test_11_evidence_gate_verdict_fix_and_quotas ... ok    (skip card rejected; 100 soft quotas exact; Pilot T3b <= 20)
Ran 11 tests in 1.734s — OK
```

- **CLI Safety Verification:** Both `python tools\tqa_v3.py run-pilot --approved` and `python tools\tqa_v3.py run-student-pilot` immediately exited with `SafetyBlockedError`.
- **2-fps Fingerprint Smoke (5 P1 Dialogues, CPU Only):** `checked_dialogues=5`, `hits=0`, `mean_clip_coverage=1.000`, `full_coverage_count=5`, `sivbench_status="unchecked"`.

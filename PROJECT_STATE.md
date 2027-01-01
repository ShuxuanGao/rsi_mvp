# Project State (Track B — Pipeline V3)

- **Updated:** 2026-12-08
- **Workspace:** `d:\rsi_mvp` (`track_b_external_teacher`, strictly isolated from Track A `d:\omni_rsi`)
- **Current Stage:** Phase 0 offline implementation & 45-dialogue Pilot prep **DONE**; `val10` (`0/10` exported) and `val10_rewrite7` single-pass rewrite (`0/7` exported; **FAIL gate**: S1 cleared `2/7`, S3 `7/7`, distractor role fails `-80%`, `3/7` strict S4 flags on untouched pre-existing evidence claims) **DONE**. Paused for option-template / S1-calibration / evidence-claim-grounding fix before any Pilot prompt backport or 45-dialogue Pilot launch.

## Completed Milestones
1. **V3 Specification & Offline Stack (Phase 0A/0B/0C):**
   - Frozen spec, offline implementation report, and pilot runbook completed.
   - Core V3 package (`src/rsi_mvp/v3/`), V3 prompts/schemas, CLI (`tools/tqa_v3.py`), and 11 offline unit tests (`tests/test_v3_offline.py`: **11/11 PASS**).
2. **871-Dialogue Video Registry & Split Lock:**
   - Live SQLite registry (`outputs/tqa_v3/registry.sqlite`) + JSONL snapshot covering all 871 MIntRec2.0 Train dialogues (`476` train, `62` locked val, `0` cross-dialogue/cross-SHA/Round-1 leaks).
   - Historical caches indexed: `350` text annotations, `264` evidence cards, `117` V2 valid QAs, `198` rendered video SHA-256 hashes.
3. **Pilot Offline Prep (`outputs/tqa_v3/pilot_prep_report.json`):**
   - `45/45` Pilot dialogues (`P2_cached_card_zero_valid`, `85` D3-admitted opportunities, `20` T3b probes) ready: `45/45` annot & card cache hits, `45/45` videos rendered (`0.705–3.071 MB`, none `>22 MB`), `45/45` 2-fps IntentBench fingerprint checks passed (`0` hits, `1.000` clip coverage).
4. **Historical 117-QA Spot-Check Pack:**
   - 30 stratified items (`15 valid_strict + 15 valid_standard`) generated in `outputs/tqa_v3/spotcheck_117/`.
5. **`val10` 10-Item Multimodal Validation (`run_id: v3_val10_neon`):**
   - Completed 10 stratified candidates (`5` strata × `2`) with full S0–S4 diagnostic outputs and standalone HTML review page (`outputs/tqa_v3/pilot_val10/review_val10.html`). See `EXPERIMENT_LOG.md`.
6. **`val10_rewrite7` 7-Item Targeted Rewrite & Independent Verification (`run_id: v3_val10_rewrite7_neon`):**
   - Completed `max_repairs=1` rewrites (`stem_and_options`) + 18-subagent isolated S0–S4 re-verification on all 7 S4-passing `val10` items (`outputs/tqa_v3/pilot_val10_rewrite7/`).
   - Outcome (**FAIL gate**): S0 lexical flags `2→0`; S1 high-conf runs `11/14→1/14`; S1 cleared `2/7` (`0192` 0/2, `0016` 1/2); S3 blind `7/7`; distractor role fails `10/21→2/21` (`-80%`); net valid export `0/7` (`5/7` S1 meta-contrast hits + `3/7` strict S4 flags on pre-existing untouched evidence claims blocking `0016`/`0192`). `prompts/tqa_generate_v3.md` intentionally left unmodified pending FAIL-gate remediation.

## Key Asset Paths
| Category | Path |
|---|---|
| Frozen V3 Spec | `research/pipeline_v3_audit/PIPELINE_V3_FINAL_SPEC.md` |
| Phase 0 Report & Runbook | `research/pipeline_v3_audit/V3_OFFLINE_IMPLEMENTATION_REPORT.md`, `research/pipeline_v3_audit/V3_PILOT_RUNBOOK.md` |
| V3 Config (Safety Latches) | `configs/tqa_v3.yaml` |
| V3 Core Modules | `src/rsi_mvp/v3/{__init__,config,budget,fingerprint,registry,retrieval,evidence_gate,verify,pipeline}.py` |
| V3 Prompts & Schemas | `prompts/tqa_{generate,audit,rewrite}_v3.md`, `schemas/tqa_{qa,audit,rewrite}_v3.schema.json` |
| CLI & Offline Tests | `tools/tqa_v3.py`, `tools/v3_spotcheck.py`, `tests/test_v3_offline.py` |
| Video Registry & Pilot Prep | `outputs/tqa_v3/registry.sqlite`, `outputs/tqa_v3/pilot_plan_dryrun.json`, `outputs/tqa_v3/pilot_prep_report.json` |
| `val10` Raw Outputs & Review | `outputs/tqa_v3/pilot_val10/{candidates_10.json,verification_results_10.json,val10_summary.json,review_val10.html}` |
| `val10` Export & Q-only Sample | `outputs/tqa_v3/pilot_val10/export/{export_summary.json,qonly_rejected_audit_sample.jsonl}` |
| `val10_rewrite7` Outputs & Audit | `outputs/tqa_v3/pilot_val10_rewrite7/{rewrites_7.json,verification_results_7.json,rewrite7_summary.json,qonly_and_s4_root_cause_audit.json,review_rewrite7.html}` |
| `val10_rewrite7` Export & Sample | `outputs/tqa_v3/pilot_val10_rewrite7/export/{export_summary.json,qonly_rejected_audit_sample.jsonl}` |
| Historical 117 Spot-Check | `outputs/tqa_v3/spotcheck_117/{spotcheck_30.jsonl,spotcheck_30.csv,review_117_spotcheck.html}` |

## Active Blockers
1. **S1 Option-Template Meta-Shortcut & Calibration (`5/7` S1 fails in `val10_rewrite7`) + Untouched Evidence-Claim Fragility (`3/7` strict S4 fails):** Stem de-leaking cut S1 high-confidence hits `11/14→1/14` with `7/7` S3 preservation, but `5/7` items still failed S1 at `medium` confidence via a 2-way `[naive literal foil vs layered sitcom subtext gold]` template tell under `gdqa_text_v1`'s forced-guessing prompt. Separately, strict independent S4 audits caught pre-existing flaws in untouched `evidence` claims (`0065`, `0016`, `0192`), blocking the 2 S1-clearing items (`0016`, `0192`) from export. Must resolve option-template symmetry, S1 calibration policy, and claim-repair/grounding before Pilot prompt backport or 45-dialogue Pilot launch.
2. **Historical 117-QA Human Spot-Check & P1 2-fps Fingerprinting Incomplete:** `117` V2 QAs remain `training_eligible=false` (`0/30` human spot-check reviewed; only `5/106` `P1_round1_rl` dialogues have completed 2-fps fingerprinting).
3. **SIV-Bench Media Missing Locally:** `D:\dataset\SIV-Bench-missing\` has 0 MP4s; all units remain `sivbench_status: "unchecked"`.
4. **Remote `tom-gpu` Starting Checkpoint Unverified Locally:** Before any Track B GPU job, must inspect `tom-gpu:/dataset-2089190307977498624/gaoshuxuan/qwen25_mixed_grpo_20261201_083308/final/{trainer_state.json,adapter_config.json}` to verify base model (`qwen2.5_omni` vs `mdpe_qwen25_omni_32k`) and zero Track A lineage.
5. **Safety Latches & Paid Pilot Hook Locked:** `configs/tqa_v3.yaml` keeps `enable_paid_api: false`, `enable_gpu: false`, `allow_auto_flip_training_eligible: false`; real API driver inside `tools/tqa_v3.py:cmd_run_pilot` and live gateway quota check remain gated until sign-off.

# Teacher Diagnosis v2: blind pilot and full-run readiness (2026-11-17)

Decision: **conditional GO** for the 790-case run as hypothesis generation. **NO-GO** for treating any label as confirmed or using it for training.
The full run has NOT been started.

## What was run (fixed 30-case sample, no re-sampling)
- blind: video + question + options only. The prompt has no GT and no Student fields (checked against the template placeholders).
- textonly: question + options, no video (format-leak probe).
- attribute: frozen blind evidence + GT + Student, no video.
- Offline comparison was done after all blind answers were saved.
- Pilot usage: 96 API calls, 412k tokens (312k input, 100k output+thinking), about $0.66 at unverified prices. 6 schema/JSON retries, all resolved; 0 failed cases.

## Findings
| Check | Result |
|---|---|
| GT anchoring in V1 | Confirmed. V1 called GT "supported" in 22 cases. Blind answered GT in only 16 of them. All 6 flips went to the Student's option (2hLcCnZzRtY, ahcAFnY6iAY, fV1o_g6uzuI, g8cyMIFcC_g, h-H1LddWxo8, yDDRstyk9Dg). V1 agreed with GT 22/30; blind agrees 18/30. |
| Answer-format leakage | Mild. Text-only (no video) matches GT 12/30 (40%) vs 25% chance. The longest option is GT only 17%. Text-only equals the blind answer in 11/30 cases. Text-only is a covariate, not a blocker. |
| Evidence hallucination | Not established either way. All 59 evidence items are "clear" and all 30 answers "high" confidence, so the self-reports carry no signal. Timestamps pass range checks (0 <= start <= end <= duration + 1s). Visual claims were not checked against frames, and audio claims cannot be checked offline. |
| Schema/format | 30/30 valid after retry. 5 of 30 first attempts failed option coverage or JSON. |

Blind triage of the 30 cases: 16 Student-error candidates, 10 GT not supported by the blind pass, 3 suspected benchmark defects, 1 GT ambiguous.
The blind pass agrees with the Student on 10 of 30 "wrong" cases. Whether that is GT noise or a Teacher blind spot shared with the Student cannot be separated without human review.

## Protocol changes made for the full run
- Attribution runs only for blind-triaged Student-error candidates (`attribute_only_candidates: true`). In the pilot, attribution on GT-problem cases produced misleading "option_shortcut" labels.
- Only one API-calling process per output directory (`RUN.lock`), so the budget cap is global.

## Full-run safeguards
- Resume: finished case_ids are skipped per stage.
- Dedup: manifest drops duplicate (video hash, question, options); 0 duplicates in 790.
- Cache: shared with the pilot, so the 30 pilot cases are free.
- Raw responses: every response, including rejected ones, goes to `raw_responses.jsonl`.
- Budget: hard caps checked before every attempt, retries included. Caps are 3,000 calls, 14M tokens, $40.
- Retries: 3 attempts with backoff. Cases that fail are logged to `progress.jsonl` and re-run by re-running the command.
- Status: attribution rows are `teacher_hypothesis`, `human_review_status=pending`, `confirmed=false`.

## Projection for the remaining 760 cases (measured per-call usage from the pilot)
| Task | calls | input tokens | output+thinking tokens | cost (unverified) |
|---|---|---|---|---|
| blind | 760 | 5.30M | 0.97M | $7.52 |
| textonly | 760 | 0.40M | 0.36M | $2.02 |
| attribution (upper bound, all 760; about half expected) | 760 | 1.15M | 1.00M | $5.58 |
| **total** | 2,280 | 6.85M | 2.34M | **$15.12 (about $16.6 with 10% retries)** |

Expected actual is about $12-15 because attribution is gated. Prices are unverified, so check the billing console.

## Launch
`python tools/teacher_diagnosis_v2.py --run full all`
(prepare, blind, textonly, attribute, compare, report; re-run the same command to resume). Output: `outputs/teacher_diagnosis_full_v1/` (`report.md`, `report.json`, `comparison.json`).

## Before any label is used
Human-review a stratified sample of at least 30 cases, covering student-error candidates by attribution category and all benchmark-defect and GT-not-supported cases.

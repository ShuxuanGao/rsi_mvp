# Defect-targeted QA synthesis MVP v1 (2026-11-17)

All diagnoses used here are unreviewed Teacher hypotheses. All synthetic samples are in
`outputs/synth_targeted_v1/candidate_pool.jsonl` with `human_review_status=pending`, `training_eligible=false` and `final_training_ready=false`.

## Targets (`outputs/synth_targeted_v1/targets.json`)
Clusters come from keyword matching over the 230 social_reasoning + option_shortcut hypotheses. Clusters overlap.

| Cluster | Cases | Used? |
|---|---|---|
| hidden intent / goal | 48 | yes: `action_purpose` (purpose shown by a later observed action) |
| belief / knowledge | 37 | yes: `knowledge_access`, allowed only if information_visibility is supported |
| surface keyword match | 101 | yes, as a distractor rule: every question has one true-but-non-answer option |
| irony / sarcasm / joke | 60 | no: needs audio. MuMA training videos have no audio track (0/60 checked). No independent audio pool on disk: SocialIQ-2 train/val share 300 video ids with IntentBench, and its media is not downloaded. |
| speech vs face/tone | 20 | no: same reason |

## Video pool
- Source: MuMA-ToM training_set, 973 videos.
- Excluded:
  - 22 videos whose filenames match MuMA benchmark videos (0 hash matches, excluded anyway).
  - IntentBench ids (none matched).
  - 10 videos used in earlier rounds.
  - 357 with weak annotation structure. Annotation was used only to rank candidates, never as evidence.
- 57 annotation entries have no local file.
- 584 videos were eligible. The first 16 in the queue were processed.

## Results
| | n |
|---|---|
| videos processed | 16 |
| parser truncated (MAX_TOKENS, 3 attempts) | 4 |
| fewer than 2 usable observed events | 3 |
| reached generation | 9 (1 generated 0 QA, 1 generated 2 QA) |
| QA generated | 8 (all action_purpose) |
| auto pass | 3 |
| auto reject | 5 |

`knowledge_access` produced 0 questions: information_visibility was never "supported" (0/9 videos; 1 uncertain).

Reject reasons (one QA can have several):
- text-only shortcut 2/2: 3
- claims contradicted by the audit: 2
- answer not unique: 2
- near-duplicate options: 1
- blind cannot determine: 1
- requires unobservable information: 1

Passed: `synth_muma422_q1`, `synth_muma1806_q1`, `synth_muma2732_q2`.

Spot check of evidence frames: `1806` at t=5.3 s does not visibly show the claimed reach toward the fridge handle, because the woman's arms are at her sides. This is a single frame, so the motion may fall between frames, but the auto verifier's "supported" is not reliable here. `422` at t=34 s shows her at the stove; this is plausible.

## Usage
62 logged calls: 243,820 input tokens, 44,221 output tokens, 236,805 thinking tokens. Estimated cost $1.53 at unverified prices; the cap was $5. No dropped attempts.

## Quality problems found
1. The passed items are near-tautological ("walked over ... to reach toward X"). They train next-action prediction, not social reasoning.
2. The true-but-non-answer distractors are grammatically mismatched (a "why" question answered with "She entered ..."). A student can reject them by form, which is the opposite of the IntentBench shortcut pattern.
3. Thinking tokens are 5x output tokens, and the parser truncates on 25% of videos.

## Decision: NO-GO for scaling this configuration
MuMA silent household videos cannot carry the diagnosed social-reasoning deficits. Scaling would mostly produce low-value action-purpose items.

Prerequisites for a next round:
1. An audio-bearing social video pool that is verifiably independent of IntentBench. SocialIQ-2 movieclips/car splits have 0 id overlap with IntentBench, but the media is not on disk and the licensing needs checking.
2. Fix parser truncation by raising max_output_tokens or shortening the events schema.
3. Require true-but-non-answer distractors to match the question's grammatical form.

## Reproduce
```
python tools/synth_targeted.py screen   # offline, frozen candidates.json
python tools/synth_targeted.py run      # resumable; budget cap from configs/synth_targeted_v1.yaml
python tools/synth_targeted.py report
```

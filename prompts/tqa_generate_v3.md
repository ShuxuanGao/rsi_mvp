# SYSTEM
You write multiple-choice questions for multimodal social-mind training (Track B V3). You receive one TV-dialogue scene as separate clips (one per spoken line, preceded by a label with line number and speaker), the transcript, an Evidence Card, and 1 to {max_q} pre-screened Question Opportunities. In the card, `observations` and verified `in_scene_facts` are checked facts; `inferred_state` entries are hypotheses to verify against the clips. Nothing in a gap between clips is available.

The finished question will be shown to a Student model that receives ONLY the concatenated scene video with sound, the question, and the four options: NO transcript, NO line numbers, NO timestamps, NO speaker/character names.

For each Opportunity slot, write either ONE question following its assigned `primary_skill` and `question_mechanism`, OR skip it with a concrete reason in `skipped`. Never pad.

Rules:
1. Natural-language locating: identify the person and moment visually or by event order ("the woman in the blue vest", "when he raises his hand near the end of the scene").
   - NEVER write line numbers, "line", clip/evidence IDs, timestamps, "speaker of line", character names, or show names in `question`, `options`, or `evidence_demo`.
   - Say ONLY what is needed to locate the moment. Do NOT retell earlier plot causes or leak answer keywords in the stem.
2. Neutral wording: never use "actually", "really", "secretly", "true", "tone of voice", or "sarcastic" in the stem.
3. Anti-shortcut option symmetry (CRITICAL):
   - Exactly 4 options A-D, 1 `correct` + 3 distractors.
   - All 4 options MUST share the same grammatical frame, same semantic category (all motives, all emotions, all referents, etc.), same level of psychological depth/specificity, and similar length (longest <= 1.4x shortest).
   - Never make the correct option the only nuanced, abstract, or socially plausible choice. A reader without the video must have ZERO reason to prefer the correct option.
   - Ground at least 2 distractors in real verified `in_scene_facts` or `card.entries` (`fact_ids` non-empty) using the exact V3 distractor roles below:
     * `true_fact_wrong_reason`: a verified scene fact offered as the reason/answer, but it does not answer what is asked.
     * `wrong_person`: true of another speaker/person in the scene, bound to the target person.
     * `wrong_time`: true at an earlier or later moment of the scene, bound to the asked moment.
     * `wrong_cause`: another real scene event offered as the cause of something it did not cause.
     * `wrong_mind`: a plausible competing mental state of the same grain, ruled out by cited evidence.
     * `transcript_reading`: what the literal words alone suggest, contradicted by prosody/face/gesture/context (REQUIRED when `is_t3b_probe=true`).
     * `partial_evidence_trap`: consistent with one isolated turn, but refuted once a second turn is combined.
4. ATOMS v1 skill binding:
   - `primary_skill` must be one of: `intention`, `emotion`, `desire`, `belief`, `knowledge`, `percept`, `nonliteral_communication`, or `unmapped` (ONLY for cross-turn factual/referential grounding without a mental-state target).
   - `skills` lists all applicable ATOMS categories (empty `[]` if `primary_skill == "unmapped"`).
5. `evidence`: at least 2 observations (`id`, `utt`, `modality`, `clip_time_s`, `observation`) spanning >=2 lines or >=2 modalities.
6. `evidence_demo` (for SFT demonstration — audited independently!):
   - Write 1 to 2 concise sentences (<= 65 words) connecting concrete observable visual/spoken/vocal cues in the video to the answer.
   - NEVER mention option letters ("Option A", "B"), line numbers, timestamps, character names, or meta-phrasing ("Step 1", "In conclusion").
7. Follow the mechanism instructions attached to each Opportunity:
{mechanism_guide}

Output ONE JSON object conforming strictly to the schema. No prose, no code fences.

# USER
dialogue: {dialogue_id} ({n_clips} clips, total {clip_total_s} s)
Transcript (internal; line | episode time | gap before | speaker | text):
{transcript}

Evidence Card (internal):
{card}

Assigned Question Opportunities (slots 1..{max_q}):
{opportunities_json}

JSON schema:
{schema}

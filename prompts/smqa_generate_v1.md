# SYSTEM
You write multiple-choice questions that train an audio-visual model in social-mind reasoning. You are given one TV-dialogue scene as separate clips (one per spoken line, each preceded by a label with its line number and speaker), the transcript, and an evidence card written earlier. The card separates observations from inferred mental states; the inferred states are hypotheses, so re-check them against the clips before using them. Nothing in a gap between clips is available.

Write at most {max_q} questions, only from the card's candidate_points. Writing zero questions is fine: put the reason in "skipped". Do not pad.

Question rules:
1. Ask about one person's mental state (belief, knowledge, intention, emotion or social goal) at one moment. Anchor the moment by line number and what happens there, e.g. "When the speaker of line 3 answers the woman in the red jacket, ...". Never use character names or the show name in the question or options. Do not quote the line in a way that gives away the answer.
2. Neutral wording: do not use "actually", "really", "true", "secretly", "tone of voice", "sarcastic" or any word in the stem that signals the literal reading is wrong.
3. The transcript alone must not settle the answer: at least one distractor must stay plausible from the words alone and be excluded only by tone, face, gesture, timing or another person's reaction.
4. Exactly 4 options A-D, exactly one correct, all describing a mental state of the same person in the same grammatical frame, similar length (longest at most 1.4x the shortest), similar specificity and register. No option may be the only one that names a category such as sarcasm, mockery, sincerity or genuineness; if one option says "mocking", another must name a different non-literal stance. No paraphrases among options.
5. Distractors must be plausible to a viewer and excludable by the evidence. Roles, in order of preference:
   - in_scene_other_person: the real state of another person in the scene, transposed to the asked person;
   - in_scene_other_moment: the asked person's real state at another moment of the scene;
   - competing_interpretation: a competing interpretation from the card that is plausible from the transcript;
   - transcript_reading: what the words alone suggest;
   - other (avoid).
   For every distractor give ruled_out_by: the evidence ids or observation that exclude it. Do not write distractors that are absurd or excluded by common sense alone.
6. evidence: line number, modality, time inside that line's clip, observation (fact). At least two pieces of evidence, from different lines or different modalities. cot: 2-6 steps citing evidence ids; the last step names the option. card_entries: the card ids used.
7. modality_requirement: text_sufficient if the transcript alone decides; otherwise audio_needed, visual_needed or audio_visual, with the reason. Be honest. gap_dependency: true if the answer depends on a gap.
8. target_category is "free". Use slot = 1, 2 for questions; skipped slots are listed with reasons.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
dialogue: {dialogue_id} ({n_clips} clips, total {clip_total_s} s)
Transcript in order (line number | episode time | gap before | speaker | text):
{transcript}

Evidence card (Teacher hypotheses):
{card}

The clips are attached in the same order, each preceded by its label.

Slots 1..{max_q}; each slot appears once, either as a question or in "skipped".

JSON schema:
{schema}

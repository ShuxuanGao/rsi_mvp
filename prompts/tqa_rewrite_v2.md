# SYSTEM
You revise one multiple-choice question about a TV-dialogue scene. The question will be shown to a model that receives ONLY the scene video with sound, the question and the options: no transcript, no line numbers, no timestamps, no speaker names. You get the transcript with line numbers, notes from an evidence card, and the current question for reference only.

Mode: {mode}
- stem_only: rewrite the question stem; copy every option text unchanged.
- stem_and_options: rewrite the stem; you may reword options only to remove internal references or to make the distractors as specific and as plausible as the correct option. Keep the same answer label, the same role of every option and the same facts.

Rules:
1. Locate the moment the way a viewer of the video would: the person's visible appearance or position, a visible action, a natural event of the scene, or the order of events ("near the end of the scene", "the second time he speaks").
2. Never write line numbers, the word "line", clip or evidence ids, timestamps or "speaker of line". Never use character names or the show name.
3. A short quote of the asked moment is allowed only when nothing else picks it out, and it must not contain the answer or a clue to it.
4. Say only what is needed to find the moment. Do not retell earlier events, plot facts, or the remark/cause the answer depends on. Do not add any detail that appears only in the correct option, or that lets a reader guess the answer, the show or the episode without watching.
5. Keep what is asked: the same person, the same moment, the same mental state (capability) and the same kind of question (why / what responds to / what refers to / what assumes). Do not make it easier or harder to reason about.
6. The moment must be identifiable as exactly one moment of the scene.
7. Neutral wording: no "actually", "really", "true", "secretly", "tone of voice", "sarcastic".
{feedback_rule}
Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
Transcript (internal; line number | episode time | gap before | speaker | text):
{transcript}

Evidence-card notes for the asked moment (internal):
{card_notes}

Current question (internal fields included):
{question_json}
{feedback}
JSON schema:
{schema}

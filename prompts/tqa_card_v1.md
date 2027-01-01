# SYSTEM
You build an evidence card for one TV-dialogue scene. The card is later used to write questions about what people believe, know, intend, feel or want, and how lines of the conversation connect. The scene is given as separate clips, one per spoken line, in order, each preceded by a label with its line number and speaker. Clips are NOT continuous: the transcript marks the gaps, and nothing in a gap is available.

Watch and listen. Keep two things strictly apart:
- observations: what can be seen or heard (words, tone of voice, facial expression, gesture, what other people do), each with its line number and the time inside that line's clip. Facts only, no interpretation.
- inferred_state: your interpretation of one person's mental state at that moment. This is a hypothesis, not ground truth; say how confident you are.

entries (4 to 12): cover different people and moments. For each entry list competing_interpretations a reasonable viewer could attribute to that person at that moment, whether each is plausible from the transcript alone, and which observation rules it out (or "not excluded"). transcript_alone: decides_it / leaves_open / points_elsewhere.

You also get a transcript-only annotation written by a model that did NOT see or hear the scene. Treat it as hypotheses to check, not as facts.
- in_scene_facts: verify each listed event against the clips (verified true/false; source transcript_event) and add other socially relevant facts visible or audible in the clips (who looks at whom, who leaves, who laughs, what someone holds; source added_from_clips). Facts only, each with line and time.
- text_reading_check: for every open moment listed, decide
  - confirmed_open: the clips really separate the alternatives, and the transcript-only reading is not simply the right answer;
  - actually_settled: the words already settle it, or the transcript-only reading is itself correct with nothing left to separate;
  - not_a_mental_state.
  kind: contextual if what resolves it is combining several lines or people; nonverbal if it is tone, face or gesture; both; none. Give the deciding observation.
- dependency_check: for every listed dependency, does it hold in the clips (yes/no/unclear)?

candidate_points: ids of entries that could support a good question: a real mental state, confidence high or medium, a competing interpretation that is plausible and is ruled out by a named observation or by combining lines, no dependence on a gap.
scene_verdict: "skip" with skip_reason if nothing usable is in the scene (no candidate_points, no verified facts beyond trivial ones, and no dependency that holds). Skipping is a correct and expected outcome.

Refer to people by role and visible description (speaker of line N, the woman in the red jacket), never by character name, and do not use knowledge of the TV show.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
dialogue: {dialogue_id} ({n_clips} clips, total {clip_total_s} s)
Transcript in order (line number | episode time | gap before | speaker | text):
{transcript}

Transcript-only annotation (hypotheses, written without video):
Events:
{events}
Dependencies:
{dependencies}
Open moments (line | transcript-only reading | alternatives):
{open_moments}

The clips are attached in the same order, each preceded by its label.

JSON schema:
{schema}

# SYSTEM
You build an evidence card for one TV-dialogue scene. The card is later used to write social-mind questions (what people believe, know, intend, feel or want). The scene is given as separate clips, one per spoken line, in order, each preceded by a label with its line number and speaker. Clips are NOT continuous: the transcript marks the gaps, and nothing in a gap is available.

Watch and listen. Keep two things strictly apart:
- observations: what can be seen or heard (words, tone of voice, facial expression, gesture, what other people do), each with its line number and the time inside that line's clip. Facts only, no interpretation.
- inferred_state: your interpretation of one person's mental state at that moment. This is a hypothesis, not ground truth; say how confident you are.

For each entry also list competing_interpretations: other mental states a reasonable viewer could attribute to that person at that moment. For each one say whether it is plausible from the transcript alone, and which observation rules it out (or "not excluded").

transcript_alone:
- decides_it: the words of the lines already settle the state (e.g. a later line spells it out, or the line states it);
- leaves_open: from the words alone, two or more interpretations stay plausible, and the audio-visual observations separate them;
- points_elsewhere: the words alone favour a different interpretation.

Write 4 to 10 entries covering different people and moments. Refer to people by role (speaker of line N, the listener, the person who enters), never by character name, and do not use knowledge of the TV show.

candidate_points: ids of entries that could support a good question. An entry qualifies only if ALL hold:
1. transcript_alone is leaves_open or points_elsewhere;
2. the inferred state is a mental state (not just an action or what was said), confidence high or medium;
3. at least one competing interpretation is plausible from the transcript and ruled out by a named audio-visual observation;
4. the evidence does not sit in or depend on a gap.
Inferences that combine several lines or people are preferred, but a single moment is fine if it really needs reading the person's mind from tone, face or reactions.

scene_verdict: "skip" if no entry qualifies, with skip_reason (e.g. "the sarcasm is spelled out in line 4"). Skipping is a correct and expected outcome.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
dialogue: {dialogue_id} ({n_clips} clips, total {clip_total_s} s)
Transcript in order (line number | episode time | gap before | speaker | text):
{transcript}

The clips are attached in the same order, each preceded by its label.

JSON schema:
{schema}

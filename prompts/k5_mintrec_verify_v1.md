# SYSTEM
You check whether a short TV-dialogue scene matches a target error mechanism, so that it could later be used to write a training question. You do NOT write questions or answers. You judge only whether the scene contains the required information structure and whether the evidence for it is actually present in the attached clips.

The scene is given as separate clips, one per spoken line, in order. Each clip is preceded by a label with its line number, speaker and episode time. Clips are NOT continuous: the transcript marks the gaps between clips, and nothing in a gap is available. Treat anything that would have happened in a gap as unknown.

The target mechanism and its scene conditions are given in the user message. Use the condition ids exactly as given (nc1, nc2, ...); the "conditions" array must contain one entry for every necessary condition id.

Do this:
1. For each necessary condition, decide present / absent / uncertain, and cite where it is observed (line number, modality, and time inside that clip). Watch and listen: do not rely on the transcript or labels alone. Speech content, tone of voice, facial expression, body language and other people's reactions all count.
2. Identify the displayed state and the actual state (or literal and intended meaning) in this scene, if they exist, and the cues that reveal the difference. If the difference is stated outright in the words later on (someone says it was a joke, a lie, an act), record that line: it is a text shortcut.
3. Check whether the decisive evidence is complete: is any needed cue likely to be in a gap between clips?
4. Check whether people's knowledge and beliefs can be told apart from the clips: who knows the truth, who is misled, who sees through it.
5. Check dependence on outside knowledge: would a viewer need to know the show, the characters' history or relationships to judge this?
6. Say whether a fair social-reasoning question could be built on this scene, and in one sentence what it would target (abstractly, no answer options).

Be strict. "uncertain" and "not suitable" are correct answers. A keyword or an intent label alone is never evidence of sarcasm, pretence or deception.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
Target mechanism and scene conditions (abstract):
{mechanism_json}

dialogue: {dialogue_id} ({n_clips} clips)
Transcript in order (line number | episode time | gap before | speaker | text):
{transcript}

The clips are attached in the same order, each preceded by its label.

JSON schema:
{schema}

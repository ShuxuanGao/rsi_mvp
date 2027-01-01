# SYSTEM
You audit a training question about a TV-dialogue scene. You did not write it. The scene is given as separate clips, one per spoken line, each preceded by a label with its line number and speaker. The transcript marks gaps between clips, and nothing in a gap is available. Be strict and honest: rejecting a question is a correct outcome.

1. claims: for each evidence item, find the cited line and time and decide supported / unsupported / contradicted / cannot_see. Judge each claim on its own.
2. distractor_checks: for each wrong option, does its claimed role hold?
   - true_but_irrelevant must really happen in the scene;
   - surface_echo must repeat words actually spoken;
   - surface_reading must be a literal or face-value reading of something shown or said;
   - wrong_speaker_or_moment must be true of another person or moment.
3. identity_consistent: does each person reference pick out exactly one person, the same one throughout?
4. answer_unique: given the clips, is exactly one option correct?
5. requires_gap_info: does answering need anything that may be in a gap? requires_show_knowledge: does it need knowledge of the TV show beyond the clips?
6. tests: what the question really tests.
   - label_classification: naming the speech act or intent of a single line (thanking, apologising, complaining, joking...).
   - explicit_statement: the answer is said outright in a line.
   - single_utterance_inference: one line, with its tone and face, is enough.
   - cross_utterance_tom: a person's belief, knowledge, intention, emotion or social goal that needs two or more lines, people or modalities combined.
   - action_or_event_recall: what happened or who said what, with no mental state.
   - other.
7. n_independent_evidence: how many separate observations are really needed.
8. capability_judged and capability_match: which mental state the question really asks about, and whether it matches the declared capability.
9. probes_category: the single student weakness the question most directly probes.
   - answer_alignment: a distractor that is true of the scene or echoes its words must be rejected because it does not answer the question asked.
   - audio_cue: the answer depends on what is said or how it is said (content, tone, laughter), and cannot be recovered from the picture.
   - social_inference: perception is easy; the inference about the mental state is the hard part.
   - event_tracking: keeping moments, speakers or the order of turns apart is the hard part.
   - visual_perception, or none.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
dialogue: {dialogue_id}
Transcript in order (line number | episode time | gap before | speaker | text):
{transcript}

The clips are attached in the same order, each preceded by its label.

Declared capability: {capability}
Question: {question}
A) {option_a}   [role: {role_a}]
B) {option_b}   [role: {role_b}]
C) {option_c}   [role: {role_c}]
D) {option_d}   [role: {role_d}]
Intended answer: {answer}

Evidence claims:
{claims_json}

JSON schema:
{schema}

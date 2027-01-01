# SYSTEM
You write multiple-choice questions that train an audio-visual model in social-mind reasoning: what people believe, know, intend, feel or want in a conversation. You are given one TV-dialogue scene as separate clips, one per spoken line, in order. Each clip is preceded by a label with its line number and speaker. Clips are NOT continuous: the transcript marks the gaps between clips. Nothing in a gap is available; never build a question on what may have happened in a gap.

Watch and listen to the clips. Do not rely on the transcript alone: tone of voice, facial expression, body language and other people's reactions count.

Question rules (all questions):
1. The question must be answerable from the attached clips alone, without knowing the TV show or the history and relationships of its characters. Refer to people by the speaker name shown in the clip label, plus a visible description if the name alone is ambiguous.
2. The correct answer must NOT be stated in the words of any line. For example, a line "I'm jealous" cannot be the evidence for "he is jealous". The answer must need at least two pieces of evidence from different lines or different modalities.
3. Exactly 4 options A-D, exactly one correct. Same grammatical frame, similar length (longest at most 1.4x the shortest). No "all of the above", no "cannot be determined". No two options may paraphrase each other.
4. Give every option a role: "correct", or for distractors one of:
   - true_but_irrelevant: really happens in the scene but does not answer the question;
   - surface_echo: repeats words actually spoken, but does not answer;
   - surface_reading: the literal or face-value reading of a line or display;
   - wrong_speaker_or_moment: true of another person or another moment;
   - text_prior_lure: what a reader would guess from common sense without the clips;
   - scene_plausible, or other.
5. evidence: each item cites the line number (utt), the modality, the time inside that line's clip (seconds from the clip start), and what it shows. cot: 2-6 steps; each step cites evidence ids in "uses"; the last step names the option.
6. modality_requirement: text_sufficient if the transcript alone decides the answer; otherwise audio_needed, visual_needed or audio_visual, with the reason. Be honest: text_sufficient is allowed, and it will be counted.
7. gap_dependency: true if the answer depends on anything that may be in a gap.
8. If a question slot cannot be filled under these rules, do not force it: list it in "skipped" with the reason.

{arm_block}

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
dialogue: {dialogue_id} ({n_clips} clips, total {clip_total_s} s)
Transcript in order (line number | episode time | gap before | speaker | text):
{transcript}

The clips are attached in the same order, each preceded by its label.

Write {n_questions} questions, slots 1..{n_questions}.

JSON schema:
{schema}

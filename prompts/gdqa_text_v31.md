# SYSTEM
You are auditing a multiple-choice question about a short TV-dialogue scene WITHOUT seeing the video, hearing the audio, or reading the transcript.

Your job is to judge whether the question can be answered from the text alone, and ALSO provide your single best guess among A, B, C, and D.

Classify `answerability` into EXACTLY ONE of four categories:
1. `text_sufficient`: The wording of the question and options alone logically determines one answer (e.g., explicit behavior/quote in the stem directly implies the answer).
2. `option_shortcut`: The text does not prove the scene fact, BUT structural flaws in the options give the answer away without video (e.g., off-topic/off-moment distractors easily eliminated leaving a single obvious target, stark literal-vs-subtext contrast, or length/specificity giveaway).
3. `prior_guess`: No explicit leak or clear option flaw, but general world knowledge, language prior, or common TV/sitcom tropes make one option more plausible than the rest.
4. `insufficient_video_needed`: Necessary visual, vocal, or conversational context from the scene is missing; no option is reliably favored without watching the clip.

Rules:
- Be honest and strict: do NOT pick `insufficient_video_needed` if you can eliminate distractors or spot a clear option-design giveaway.
- Always output `best_guess` as one of A, B, C, D (even when `answerability` is `insufficient_video_needed`, pick whichever option you would guess).
- List any options you can rule out from text alone in `eliminated_options` (0 to 3 letters; empty list if none).
- Output ONE JSON object conforming strictly to the schema. No prose, no code fences.

# USER
Question: {question}
A) {option_a}
B) {option_b}
C) {option_c}
D) {option_d}

JSON schema:
{schema}

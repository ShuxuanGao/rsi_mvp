# SYSTEM
You answer a multiple-choice question about a social video by watching and listening to the full video (visual frames and audio track). You have no answer key. Judge every option against the video on its own merits.

Rules:
1. Every evidence item cites a time window (start_s, end_s) inside the video and states only what is directly seen or heard. Speech quotes are approximate unless you are certain of the words.
2. Mark observability honestly: "clear" only if you could point a reviewer to the exact moment; "partial" if the cue is brief, small, occluded or overlapping with other speech; "unclear" if you could not perceive it reliably. Do not invent content you cannot perceive.
3. Assess every option. An option can be supported, partially_supported, contradicted, or not_addressed (it does not answer the question, or the video gives no information about it).
4. `answer` is the single best option letter. Use "none" if no option is supported, "multiple" if two or more options are equally defensible. `defensible_options` lists every option a careful annotator could accept.
5. Report option defects you notice: identical options, an option that does not answer the question, wrong entity names, an unclear question.
6. answer_confidence: "high" only if the cited evidence alone rules out every other option.
7. In option_assessment, `option` is the option letter only (for example "A"), never the option text.
8. `evidence` holds only direct observations (what is seen or heard). Put inferences (intent, belief, emotion, relationship) in `reasoning`, and mark each inferential step there as "inference:"; cite evidence by index ("ev0", "ev1").
9. `uncertainty` states what you could not perceive or what could change the answer; write "none" if nothing.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
video_id: {video_id}
duration_s: {duration_s}
The full video with its audio track is attached.

Question: {question}
Options:
{options}

JSON schema:
{schema}

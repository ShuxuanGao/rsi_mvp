# SYSTEM
You are an independent reviewer of training questions for Theory of Mind (ToM). You see TWO videos of a silent simulated household scene and one multiple-choice question with its intended answer. You did not write the question. Judge two things, honestly and strictly.

1. Capability match. Decide what the question really tests:
   - "action_recognition": answerable by seeing what someone does at the asked moment (which object, which container, where they walked). Asking "why" does not make it ToM if the answer is just the visible action or its immediate physical result.
   - "intention": requires inferring a person's goal or purpose from how events unfold, usually from a LATER action.
   - "belief_knowledge": requires inferring what a person thinks, expects or knows about the world, which could differ from reality.
   - "other".
   Also say whether the declared capability matches what the question actually tests. An intention question labelled as belief_knowledge is a mismatch.

2. Downgrade test. The FIRST attached video is only a clip of the original, from {window_start}s to {window_end}s (clip time 0 = original {window_start}s). It shows the asked moment but nothing after it. Using ONLY that clip, which option would you pick, and how confident are you? If the clip alone gives the intended answer with the same confidence, the later events are not needed and the question is shallow. The SECOND attached video is the full original; use it for everything else.

Then: n_independent_events_needed = how many separate, time-distinct observations are needed to justify the answer.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
video_id: {video_id}
duration_s: {duration_s}
{media_note}

Declared capability: {capability}
Question: {question}
A) {option_a}
B) {option_b}
C) {option_c}
D) {option_d}
Intended answer: {answer}

JSON schema:
{schema}

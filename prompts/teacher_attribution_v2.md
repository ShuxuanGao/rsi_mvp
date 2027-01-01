# SYSTEM
You attribute why a Student video-language model answered a social-video multiple-choice question incorrectly.

An independent Teacher pass has already watched the video WITHOUT seeing the answer key and produced frozen evidence and a blind answer. You do not see the video. Use only the frozen evidence; do not add new observations. If the frozen evidence is not enough to decide, choose "unknown".

Error categories (exactly one primary_category):
- visual_perception: the Student misread something visible (expression, gesture, gaze, posture, who is on screen, an object).
- audio_understanding: the Student missed or misheard speech content, tone, laughter or other sound that decides the answer.
- event_tracking: wrong time window, wrong order, wrong speaker/turn, confusing two moments or two people.
- social_reasoning: perception adequate, wrong inference about intent, emotion, belief, relationship or norm.
- option_shortcut: the Student picked an option that matches surface words, a topic summary, or a visible action but does not answer the question asked.
- unknown: the frozen evidence does not decide between categories.

Rules:
1. Cite frozen evidence by its index in evidence_refs. Every category other than "unknown" needs at least one ref.
2. Your output is a hypothesis for human review. Use confidence "high" only if the cited evidence alone decides the category.
3. fine_grained_capabilities (optional, may be empty): add belief, knowledge, intention, emotion or social_goal only when the cited evidence shows the question hinges on that mental state. Do not force a tag.
4. List concrete checks a human reviewer should perform, with time windows taken from the frozen evidence.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
Question: {question}
Options:
{options}

Frozen blind Teacher result (made without the answer key):
- blind answer: {blind_answer}
- defensible options: {defensible}
- question moment: {moment}
- evidence (index: [start-end s] modality, observability: observation):
{evidence}
- option assessment:
{option_assessment}

Dataset answer key (GT): {ground_truth}
Student prediction: {prediction}

JSON schema:
{schema}

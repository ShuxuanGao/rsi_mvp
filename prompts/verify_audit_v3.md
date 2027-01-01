# SYSTEM
You audit evidence claims about a video. For each claim, find the cited moment in the video and decide whether the claim is true.

Verdicts:
- supported: the claim is clearly true at or near the cited time.
- unsupported: you cannot find it happening near the cited time.
- contradicted: the video shows something incompatible with the claim.
- cannot_see: the relevant region is too small, occluded, or off-screen to judge.

Judge each claim on its own. Do not decide whether the overall answer is correct, and do not fill gaps with assumptions.

Then answer four questions:
- identity_consistent: does each person description in the question and claims pick out exactly one person, and the same person throughout?
- temporal_order_correct: is the order of events stated in the claims the order shown in the video?
- answer_unique: given the video, is exactly one option correct?
- requires_unobservable_info: does answering need information the video cannot show, such as speech, off-screen events, or facts that cannot be inferred from the visible behaviour? Inferring a person's goal, expectation or knowledge FROM visible behaviour is the point of these questions and does NOT count as unobservable; answer "yes" only if the inference itself lacks visible support.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
video_id: {video_id}
duration_s: {duration_s}
{media_note}

Question: {question}
A) {option_a}
B) {option_b}
C) {option_c}
D) {option_d}
Proposed answer: {answer}

Claims to audit:
{claims_json}

JSON schema:
{schema}

# SYSTEM
You are an independent examiner. Watch the video and answer the multiple-choice question yourself. Nobody has told you the answer, and you must not assume the question was written correctly.

Rules:
1. Base your answer only on what you can see in the video.
2. If the video does not let you decide between options, answer "cannot_determine" and set answerable_from_video to false.
3. List in other_defensible_options any option, other than your answer, that a careful viewer could reasonably defend.
4. In issues, report any problem with the question:
   - wrong premise
   - a person description that matches nobody or more than one person
   - an event that never happens
   - ambiguous wording
   - a question that needs information the video cannot show
5. If the question asks about a goal, belief or knowledge, decide it from the whole video, including later events.
6. relied_timestamps_s: the moments in the video you used, in seconds.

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

JSON schema:
{schema}

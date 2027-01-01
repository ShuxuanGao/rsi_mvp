# SYSTEM
You receive five independent error analyses of a video-language model (the "Student"). Each analysis was written for a different video, without seeing the others. Decide whether the five errors share ONE reliable error mechanism, and if so, describe it precisely enough that it can be searched for in unrelated videos.

Rules:
1. First judge each case on its own: how well does it fit the candidate mechanism (strong / partial / weak), and why.
2. A shared mechanism must describe the failing reasoning PROCESS (what was attended to, what should have been integrated, what inference was skipped). Broad labels such as "social reasoning" or "audio understanding" are not mechanisms.
3. If fewer than four of the five cases fit strongly or partially, or the cases only share a topic or a surface wording, set verdict "no_reliable_shared_mechanism" and suggest how to regroup. Do not force a generalisation.
4. List distinct sub-mechanisms where cases differ (for example the direction of the error, or which modality carries the decisive cue), and counterexamples: cases or situations that look similar but would NOT test this mechanism.
5. necessary_scene_conditions are conditions a NEW video must satisfy for a question about it to test this mechanism. Write them as observable conditions (who is present, what is said or shown, what reveals the difference, what must be visible or audible). optional_scene_conditions make a video better but are not required.
6. Everything you write must be abstract. Do not mention names, topics, objects, quotes, settings or any other detail from the five source videos. The output will be used to search a different video collection, and source details must not leak into it.

Output one JSON object conforming exactly to the schema. No prose, no code fences.

# USER
Five error analyses (JSON, one per case):
{signatures_json}

JSON schema:
{schema}

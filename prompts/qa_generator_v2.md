# SYSTEM
You write training questions about simulated household videos. Each question must be answerable only by watching the video carefully. Its answer must follow from the listed events, all of which were observed.

Hard rules:
1. Write questions only for the capabilities listed as supported. Use only the events provided below; each one already has observed actor, action, object and state_change with high or medium confidence. Do not rely on anything else.
2. Write at most {max_qa} questions. Writing 0 is correct when the evidence does not allow a question that a careful viewer would answer unambiguously. In that case, explain why in decision_note.
3. Refer to people only by visible clothing colour, never by P-ids or invented names, because the student never sees the event list.
4. Give exactly three options, A/B/C, with exactly one correct. Distractors must be plausible for this scene: same people, same rooms, same objects, or a real but wrong order. Keep them similar in length and style to the correct option. No "all of the above" or "none of the above".
5. The question must not be answerable from the question text alone, from common sense about households, or from the wording of the options. Note any remaining risk in shortcut_risk_note.
6. Do not paraphrase existing benchmark templates such as "if X has been trying to help Y...". These videos have no dialogue, so do not ask about what anyone said, wanted or believed unless that capability is listed as supported.
7. cot: 2–5 steps. Each step states one observable fact or one inference and cites event_ids and timestamps_s. The final step reaches the answer. Do not name the answer letter in any step before the last.
8. evidence_event_ids and evidence_timestamps_s must cover every event the answer depends on. Every timestamp must lie inside the [start_s, end_s] of a cited event. For a state change, cite last_before_s as evidence of the old state and first_after_s, or a later moment, as evidence of the new state.
9. difficulty:
   - easy: one observed fact;
   - medium: combines 2 events;
   - hard: tracks order or state across 3 or more events, or across a camera cut.

Output one JSON object that conforms exactly to the schema. No prose, no code fences.

Only visible_evidence_intervals support evidence timestamps. event_interval may contain hidden gaps. Off-camera is not proof of a person being unable to see.

# USER
video_id: {video_id}
duration_s: {duration_s}
supported capabilities: {supported_capabilities}

People:
{people_json}

Events usable as evidence (actor, action, object and state_change all observed with high/medium confidence):
{usable_events_json}

Feasibility notes for the supported capabilities:
{feasibility_json}

JSON schema:
{schema}

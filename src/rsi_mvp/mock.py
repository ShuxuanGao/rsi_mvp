"""Offline mock responses that satisfy every schema, for tests and `--mock` dry runs.

The mock reads the request it is answering (video id, duration, annotation hints, cited events)
so its replies are consistent with the validators. It does not look at pixels: mock QA is only
a plumbing check, never data.
"""
from __future__ import annotations

import json
import re

from .teacher import Request

CAPS = ["event_sequence", "object_state_tracking", "information_visibility", "belief_tracking", "social_goal"]


def _num(text: str, key: str, default: float = 0.0) -> float:
    m = re.search(rf"{key}:\s*([0-9.]+)", text)
    return float(m.group(1)) if m else default


def _block(text: str, header: str) -> str:
    i = text.find(header)
    return text[i + len(header):] if i >= 0 else ""


def _json_after(text: str, header: str):
    rest = _block(text, header)
    start = rest.find("[") if rest.lstrip().startswith("[") else rest.find("{")
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(rest[start:])
    return obj


def events_reply(req: Request) -> dict:
    dur = _num(req.user, "duration_s")
    hints = re.findall(r"^\[(\d+)\] (.*)$", req.user, re.M)
    real = [(int(i), h) for i, h in hints if h != "null"]
    n = max(1, len(real))
    events, align = [], []
    for k, (i, h) in enumerate(real):
        s = round(dur * k / n, 2)
        e = round(min(dur, dur * (k + 1) / n), 2)
        verb = re.match(r"\[(\w+)\]", h).group(1)
        obj = (re.findall(r"<(\w+)>", h) or ["none"])[0]
        act = {"walk": "walk_to", "grab": "grab", "open": "open", "close": "close",
               "putin": "put", "putback": "put"}.get(verb, "other")
        events.append({"event_id": f"E{k + 1}", "start_s": s, "end_s": e, "key_timestamp_s": round((s + e) / 2, 2),
                       "actor": "P1", "action_type": act, "object": obj, "object_source": "observed",
                       "room": "unknown", "state_change": None, "people_visible": ["P1"],
                       "observation": f"mock: {h}", "confidence": "high", "source": "both",
                       "annotation_index": i, "uncertainty": ""})
    ev_by_idx = {e["annotation_index"]: e["event_id"] for e in events}
    for i, h in hints:
        i = int(i)
        align.append({"annotation_index": i, "status": "null_slot" if h == "null" else "matched",
                      "event_id": ev_by_idx.get(i), "note": "mock"})
    if req.task == "event_parser_v2":
        for e in events:
            e["event_interval"] = {"start_s": e["start_s"], "end_s": e["end_s"]}
            e["visible_evidence_intervals"] = [dict(e["event_interval"])]
            e["actor"] = {"value": e["actor"], "evidence": "observed", "confidence": "high"}
            e["action"] = {"value": e.pop("action_type"), "evidence": "observed", "confidence": "high"}
            e["object"] = {"value": e["object"], "evidence": "observed", "confidence": "high"}
            for key in ("object_source", "source", "confidence", "uncertainty"):
                e.pop(key)
    return {"people": [{"person_id": "P1", "appearance": "mock person", "first_seen_s": 0, "last_seen_s": dur,
                        "confidence": "high"}],
            "camera_segments": [{"start_s": 0, "end_s": dur, "room": "unknown", "confidence": "high"}],
            "events": events, "annotation_alignment": align, "unknowns": ([{"event_id": None, "field": "other", "description": "mock only; no pixels inspected"}] if req.task == "event_parser_v2" else ["mock run: no pixels inspected"])}


def feasibility_reply(req: Request) -> dict:
    ev = _json_after(req.user, "Parsed events, produced by an earlier and separate annotation step:" if "produced by" in req.user else "Parsed events (from an earlier, separate annotation step):")
    ids = [e["event_id"] for e in ev["events"]]
    out = []
    for c in CAPS:
        ok = c == "event_sequence" and len(ids) >= 3
        out.append({"capability": c, "status": "supported" if ok else "unsupported",
                    "required_evidence": ["mock requirement"],
                    "found_evidence": [{"event_id": i, "role": "step"} for i in ids[:3]] if ok else [],
                    "missing_information": [] if ok else ["mock: not assessed"], "rationale": "mock assessment"})
    return {"assessments": out}


def qa_reply(req: Request) -> dict:
    header = "Events usable as evidence (actor, action, object and state_change all observed with high/medium confidence):" if "all observed" in req.user else "Events usable as evidence (confidence high/medium, source observed/both, actor known):"
    usable = _json_after(req.user, header)
    usable = [{**e, "action_type": e["action"]["value"], "object": e["object"]["value"]} if "action" in e else e for e in usable]
    if len(usable) < 3:
        return {"decision_note": "mock: fewer than 3 usable events", "qa": []}
    e1, e2, e3 = usable[:3]
    return {"decision_note": "mock", "qa": [{
        "target_capability": "event_sequence",
        "question": "Which of these did the person do first in the video?",
        "options": {"A": f"The person did: {e2['action_type']} {e2['object']}",
                    "B": f"The person did: {e1['action_type']} {e1['object']}",
                    "C": f"The person did: {e3['action_type']} {e3['object']}"},
        "answer": "B",
        "cot": [{"step": 1, "claim": f"At {e1['key_timestamp_s']}s the person does {e1['action_type']}.",
                 "event_ids": [e1["event_id"]], "timestamps_s": [e1["key_timestamp_s"]]},
                {"step": 2, "claim": f"Later, at {e2['key_timestamp_s']}s, {e2['action_type']} follows.",
                 "event_ids": [e2["event_id"]], "timestamps_s": [e2["key_timestamp_s"]]}],
        "evidence_event_ids": [e1["event_id"], e2["event_id"]],
        "evidence_timestamps_s": [e1["key_timestamp_s"], e2["key_timestamp_s"]],
        "difficulty": "medium", "shortcut_risk_note": "mock"}]}


def default_responder(req: Request):
    if req.task in ("event_parser", "event_parser_v2"):
        return events_reply(req)
    if req.task == "feasibility":
        return feasibility_reply(req)
    if req.task == "qa_generator":
        return qa_reply(req)
    if req.task == "verify_blind":
        return {"answer": "B", "confidence": "high", "relied_timestamps_s": [1.0], "reasoning_brief": "mock",
                "other_defensible_options": [], "answerable_from_video": True, "issues": []}
    if req.task == "verify_text":
        return {"answer": "cannot_determine", "confidence": "low", "reasoning_brief": "mock"}
    if req.task == "verify_audit":
        ids = re.findall(r'"claim_id": "(S\d+)"', req.user)
        return {"claims": [{"claim_id": c, "verdict": "supported", "checked_timestamp_s": 1.0, "note": "mock"} for c in ids],
                "identity_consistent": "yes", "temporal_order_correct": "yes", "answer_unique": "yes",
                "requires_unobservable_info": "no", "issues": []}
    raise ValueError(f"mock has no reply for task {req.task}")

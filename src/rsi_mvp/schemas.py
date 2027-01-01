"""JSON-Schema validation plus cross-field checks the schema language cannot express."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import jsonschema

from .jsonio import read_json

SCHEMA_VERSION = "mvp1"
CAPABILITIES = ["event_sequence", "object_state_tracking", "information_visibility", "belief_tracking", "social_goal"]


@lru_cache(maxsize=None)
def load_schema(schema_dir: str, name: str) -> dict:
    return read_json(Path(schema_dir) / f"{name}.schema.json")


def schema_errors(schema: dict, data) -> list[str]:
    v = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in v.iter_errors(data)]


def events_validator(schema: dict, duration_s: float, n_annotation: int):
    def check(d) -> list[str]:
        errs = schema_errors(schema, d)
        if errs:
            return errs
        pids = {p["person_id"] for p in d["people"]}
        eids = [e["event_id"] for e in d["events"]]
        if len(set(eids)) != len(eids):
            errs.append("duplicate event_id")
        tol = 0.6
        for e in d["events"]:
            if not (0 <= e["start_s"] <= e["key_timestamp_s"] <= e["end_s"] <= duration_s + tol):
                errs.append(f"{e['event_id']}: times not 0<=start<=key<=end<=duration ({duration_s}s)")
            if e["actor"] != "unknown" and e["actor"] not in pids:
                errs.append(f"{e['event_id']}: actor {e['actor']} not in people")
            for p in e["people_visible"]:
                if p != "unknown" and p not in pids:
                    errs.append(f"{e['event_id']}: people_visible {p} not in people")
            if e["source"] == "annotation_only" and e["confidence"] == "high":
                errs.append(f"{e['event_id']}: annotation_only event cannot have high confidence")
            if e["annotation_index"] is not None and not 0 <= e["annotation_index"] < n_annotation:
                errs.append(f"{e['event_id']}: annotation_index out of range")
        for s in d["camera_segments"]:
            if s["start_s"] > s["end_s"]:
                errs.append("camera segment start > end")
        idx = sorted(a["annotation_index"] for a in d["annotation_alignment"])
        if idx != list(range(n_annotation)):
            errs.append(f"annotation_alignment must cover indices 0..{n_annotation - 1} exactly once")
        for a in d["annotation_alignment"]:
            if a["event_id"] is not None and a["event_id"] not in eids:
                errs.append(f"alignment {a['annotation_index']}: unknown event_id {a['event_id']}")
        return errs
    return check


def feasibility_validator(schema: dict, event_ids: set[str]):
    def check(d) -> list[str]:
        errs = schema_errors(schema, d)
        if errs:
            return errs
        caps = [a["capability"] for a in d["assessments"]]
        if sorted(caps) != sorted(CAPABILITIES):
            errs.append("assessments must cover each of the five capabilities exactly once")
        for a in d["assessments"]:
            for f in a["found_evidence"]:
                if f["event_id"] not in event_ids:
                    errs.append(f"{a['capability']}: cites unknown event {f['event_id']}")
            if a["status"] == "supported" and not a["found_evidence"]:
                errs.append(f"{a['capability']}: supported without found_evidence")
        return errs
    return check


def qa_validator(schema: dict, usable_events: dict[str, dict], supported: set[str], max_qa: int, tol: float):
    def check(d) -> list[str]:
        errs = schema_errors(schema, d)
        if errs:
            return errs
        if len(d["qa"]) > max_qa:
            errs.append(f"more than {max_qa} questions")
        for i, q in enumerate(d["qa"]):
            tag = f"qa[{i}]"
            if q["target_capability"] not in supported:
                errs.append(f"{tag}: capability {q['target_capability']} not supported for this video")
            cited = set(q["evidence_event_ids"]) | {e for s in q["cot"] for e in s["event_ids"]}
            for eid in cited:
                if eid not in usable_events:
                    errs.append(f"{tag}: cites {eid}, which is not a usable event")
            for t in q["evidence_timestamps_s"] + [t for s in q["cot"] for t in s["timestamps_s"]]:
                if not any(any(v["start_s"] <= t <= v["end_s"] for v in ev["visible_evidence_intervals"]) if "visible_evidence_intervals" in ev else ev["start_s"] - tol <= t <= ev["end_s"] + tol
                           for eid, ev in usable_events.items() if eid in cited):
                    errs.append(f"{tag}: timestamp {t}s lies outside every cited event span")
            if len(set(q["options"].values())) != 3:
                errs.append(f"{tag}: duplicate option text")
        return errs
    return check


def simple_validator(schema: dict):
    return lambda d: schema_errors(schema, d)

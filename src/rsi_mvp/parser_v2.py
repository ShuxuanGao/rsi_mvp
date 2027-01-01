"""Event Parser v2: per-field evidence, bracketed state changes, mandatory unknowns.

Added after the video-840 review (reports/video_840_parser_review.md):
  * E7 "fridge closed" was placed ~2 s early and marked high confidence;
  * E2/E6 grab/put were copied from the annotation but marked source "both".
v1 (modules.parse_events / schemas.events_validator) is left untouched so old runs stay reproducible.

What v2 enforces in code (not only in the prompt):
  1. state_change carries last_before_s / first_after_s, at most `max_gap_s` apart, with
     key_timestamp_s >= first_after_s; both inside [start_s - tol, end_s + tol].
  2. annotation_only / inferred never count as evidence: usable_events_v2 requires
     observed actor, action, object (or none) and state_change at high/medium confidence.
  3. actor / action / object / state_change each have their own evidence + confidence.
  4. every non-observed or low-confidence field must have a matching unknowns entry.
  5. alignment "matched" requires the linked event's action to be observed.
"""
from __future__ import annotations

import json

from . import schemas as S
from .modules import Ctx, annotation_lines, fill, load_prompt

OK_CONF = {"high", "medium"}
PARSER_VERSION = "v2"


def events_v2_validator(schema: dict, duration_s: float, n_annotation: int, max_gap_s: float = 1.0,
                        tol: float = 0.6):
    def check(d) -> list[str]:
        errs = S.schema_errors(schema, d)
        if errs:
            return errs
        pids = {p["person_id"] for p in d["people"]}
        eids = [e["event_id"] for e in d["events"]]
        if len(set(eids)) != len(eids):
            errs.append("duplicate event_id")
        unk = {(u["event_id"], u["field"]) for u in d["unknowns"]}
        for e in d["events"]:
            i = e["event_id"]
            if not (0 <= e["start_s"] <= e["key_timestamp_s"] <= e["end_s"] <= duration_s + tol):
                errs.append(f"{i}: times not 0<=start<=key<=end<=duration ({duration_s}s)")
            span = e["event_interval"]
            if span != {"start_s": e["start_s"], "end_s": e["end_s"]}:
                errs.append(f"{i}: event_interval must agree with legacy start/end")
            for v in e["visible_evidence_intervals"]:
                if not e["start_s"] <= v["start_s"] <= v["end_s"] <= e["end_s"]:
                    errs.append(f"{i}: visible interval outside event_interval")
            if not any(v["start_s"] <= e["key_timestamp_s"] <= v["end_s"] for v in e["visible_evidence_intervals"]):
                errs.append(f"{i}: key timestamp lacks visible evidence")
            a = e["actor"]
            if a["value"] != "unknown" and a["value"] not in pids:
                errs.append(f"{i}: actor {a['value']} not in people")
            if (a["value"] == "unknown") != (a["evidence"] == "unknown"):
                errs.append(f"{i}: actor value 'unknown' iff evidence 'unknown'")
            for p in e["people_visible"]:
                if p != "unknown" and p not in pids:
                    errs.append(f"{i}: people_visible {p} not in people")
            if a["value"] in pids and a["evidence"] == "observed" and a["value"] not in e["people_visible"]:
                errs.append(f"{i}: observed actor {a['value']} missing from people_visible")
            fields = {"actor": a, "action": e["action"], "object": e["object"]}
            if e["state_change"] is not None:
                fields["state_change"] = e["state_change"]
            for name, f in fields.items():
                ev, conf = f["evidence"], f["confidence"]
                if ev in ("annotation_only", "inferred", "unknown") and conf == "high":
                    errs.append(f"{i}.{name}: evidence '{ev}' cannot have high confidence")
                needs_unknown = (ev not in ("observed", "none")) or conf == "low"
                if needs_unknown and (i, name) not in unk:
                    errs.append(f"{i}.{name}: evidence '{ev}'/confidence '{conf}' needs an unknowns entry")
            sc = e["state_change"]
            if sc is not None:
                lb, fa = sc["last_before_s"], sc["first_after_s"]
                if sc["evidence"] == "observed" and not all(any(v["start_s"] <= ts <= v["end_s"] for v in e["visible_evidence_intervals"]) for ts in (lb, fa)):
                    errs.append(f"{i}: state bracket endpoints lack visible evidence")
                if not lb < fa:
                    errs.append(f"{i}.state_change: last_before_s must be < first_after_s")
                if fa - lb > max_gap_s:
                    errs.append(f"{i}.state_change: bracket {lb}-{fa}s wider than {max_gap_s}s")
                if not (e["start_s"] - tol <= lb and fa <= e["end_s"] + tol):
                    errs.append(f"{i}.state_change: bracket outside event span")
                if e["key_timestamp_s"] + 1e-6 < fa:
                    errs.append(f"{i}.state_change: key_timestamp_s must be >= first_after_s (show the new state)")
        for s in d["camera_segments"]:
            if s["start_s"] > s["end_s"]:
                errs.append("camera segment start > end")
        idx = sorted(x["annotation_index"] for x in d["annotation_alignment"])
        if idx != list(range(n_annotation)):
            errs.append(f"annotation_alignment must cover indices 0..{n_annotation - 1} exactly once")
        by_id = {e["event_id"]: e for e in d["events"]}
        for x in d["annotation_alignment"]:
            ev = by_id.get(x["event_id"]) if x["event_id"] else None
            if x["event_id"] is not None and ev is None:
                errs.append(f"alignment {x['annotation_index']}: unknown event_id {x['event_id']}")
            if x["status"] in ("matched", "partially_visible") and ev is None:
                errs.append(f"alignment {x['annotation_index']}: status {x['status']} needs an event_id")
            if x["status"] == "matched" and ev is not None and ev["action"]["evidence"] != "observed":
                errs.append(f"alignment {x['annotation_index']}: 'matched' but action evidence is "
                            f"{ev['action']['evidence']} (use partially_visible)")
        for u in d["unknowns"]:
            if u["event_id"] is not None and u["event_id"] not in by_id:
                errs.append(f"unknowns: unknown event_id {u['event_id']}")
        return errs
    return check


def field_usable(f: dict, allow_none: bool = False) -> bool:
    if allow_none and f["evidence"] == "none":
        return True
    return f["evidence"] == "observed" and f["confidence"] in OK_CONF


def usable_events_v2(events: dict) -> dict[str, dict]:
    out = {}
    for e in events["events"]:
        if not e.get("visible_evidence_intervals"):
            continue
        if e["actor"]["value"] == "unknown" or not field_usable(e["actor"]):
            continue
        if not field_usable(e["action"]) or not field_usable(e["object"], allow_none=True):
            continue
        if e["state_change"] is not None and not field_usable(e["state_change"]):
            continue
        out[e["event_id"]] = e
    return out


def parse_events_v2(ctx: Ctx) -> dict:
    p = ctx.cfg.get("parser_v2", {})
    gap = float(p.get("max_state_bracket_s", 1.0))
    system_t, user_t = load_prompt(ctx.prompt_dir, "event_parser_v2")
    media, note = ctx.video_media()
    system = fill(system_t, max_gap=gap)
    schema = S.load_schema(ctx.schema_dir, "events_v2")
    user = fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s, media_note=note,
                annotation_lines=annotation_lines(ctx.annotation),
                schema=json.dumps(schema, ensure_ascii=False, indent=1))
    v = events_v2_validator(schema, ctx.duration_s, len(ctx.annotation), max_gap_s=gap)
    r = ctx.caller.call(ctx.request("event_parser_v2", "event_parser", system, user, media), v,
                        S.SCHEMA_VERSION + "-p2")
    return {"video_id": ctx.video_id, "duration_s": ctx.duration_s, "parser_version": PARSER_VERSION,
            "model": r.model, "cached": r.cached, "cache_key": r.cache_key, **r.data}


def check_against_reference(events: dict, reference: dict) -> list[dict]:
    """Compare a parse with human-verified facts (tests/fixtures/*_reference.json).

    Returns one row per reference fact: {fact_id, kind, passed, detail}. Used by the regression
    tests on hand-written parses now, and on real v2 parses of video 840 later (no API in tests).
    """
    rows = []
    usable = usable_events_v2(events)
    evs = events["events"]
    for f in reference["facts"]:
        k = f["kind"]
        if k == "state_change":
            m = [e for e in evs if e["state_change"] and f["object"] in e["state_change"]["object"].lower()
                 and e["state_change"]["from"] == f["from"] and e["state_change"]["to"] == f["to"]]
            if not m:
                rows.append({**f, "passed": f.get("must_exist") is False, "detail": "no matching state_change"})
                continue
            sc = m[0]["state_change"]
            lo, hi = f["true_change_window_s"]
            # the bracket must contain the true change window (with tolerance)
            tol = float(f.get("tolerance_s", 0.5))
            ok = sc["last_before_s"] <= lo + tol and sc["first_after_s"] >= hi - tol and \
                sc["first_after_s"] - sc["last_before_s"] <= float(f.get("max_bracket_s", 1.0)) + 1e-6
            rows.append({**f, "passed": ok, "detail": f"bracket {sc['last_before_s']}-{sc['first_after_s']}s "
                                                         f"vs true {lo}-{hi}s"})
        elif k == "not_usable_action":
            m = [e for e in evs if e["action"]["value"] in f["actions"]
                 and f["window_s"][0] - 1 <= e["key_timestamp_s"] <= f["window_s"][1] + 1]
            bad = [e["event_id"] for e in m if e["event_id"] in usable]
            rows.append({**f, "passed": not bad, "detail": f"usable offending events: {bad}" if bad else "ok"})
        elif k == "people_count":
            rows.append({**f, "passed": len(events["people"]) == f["value"],
                         "detail": f"{len(events['people'])} people"})
        elif k == "observed_event":
            m = [e for e in evs if e["action"]["value"] in f["actions"] and e["event_id"] in usable
                 and f["window_s"][0] - f.get("tolerance_s", 1.0) <= e["key_timestamp_s"] <= f["window_s"][1] + f.get("tolerance_s", 1.0)]
            rows.append({**f, "passed": bool(m), "detail": f"matching usable events {[e['event_id'] for e in m]}"})
        else:
            raise ValueError(f"unknown reference fact kind {k}")
    return rows


def upgrade_v1(events_v1: dict) -> dict:
    """Mechanical, conservative v1 -> v2 conversion (no API). Shows what v2 rules would do to an
    old parse: a v1 `source` covered the whole event, so it is copied to every field, and
    annotation_only objects stay annotation_only. v1 had no state-change bracket, so every v1
    state_change becomes evidence 'inferred' with last_before_s = start_s, first_after_s = key_timestamp_s.
    """
    ev_map = {"observed": "observed", "both": "observed", "annotation_only": "annotation_only"}
    out = {k: events_v1[k] for k in ("people", "camera_segments")}
    out["events"], out["unknowns"] = [], [{"event_id": None, "field": "other",
                                           "description": "converted from a v1 parse; per-field evidence is copied from v1 'source'"}]
    for e in events_v1["events"]:
        src = ev_map[e["source"]]
        obj_ev = {"observed": src, "annotation_only": "annotation_only", "unknown": "unknown", "none": "none"}[e["object_source"]]
        sc = None
        if e["state_change"]:
            sc = {**e["state_change"], "last_before_s": e["start_s"], "first_after_s": e["key_timestamp_s"],
                  "evidence": "inferred", "confidence": "medium"}
            out["unknowns"].append({"event_id": e["event_id"], "field": "state_change",
                                    "description": "v1 parse had no before/after bracket"})
        conf = e["confidence"]
        if obj_ev in ("annotation_only", "unknown"):
            out["unknowns"].append({"event_id": e["event_id"], "field": "object", "description": e["uncertainty"] or "object not observed"})
        out["events"].append({
            "event_id": e["event_id"], "start_s": e["start_s"], "end_s": e["end_s"], "key_timestamp_s": e["key_timestamp_s"],
            "room": e["room"], "people_visible": e["people_visible"],
            "actor": {"value": e["actor"], "evidence": "unknown" if e["actor"] == "unknown" else src, "confidence": conf},
            "action": {"value": e["action_type"], "evidence": src, "confidence": conf},
            "object": {"value": e["object"], "evidence": obj_ev, "confidence": "medium" if obj_ev != "observed" else conf},
            "state_change": sc, "observation": e["observation"], "annotation_index": e["annotation_index"]})
    out["annotation_alignment"] = [{**a} for a in events_v1["annotation_alignment"]]
    return out

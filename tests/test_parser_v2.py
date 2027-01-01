"""Regression tests for Parser v2, built from the human-verified video-840 review. Offline."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp import parser_v2 as P  # noqa: E402
from rsi_mvp import schemas as S  # noqa: E402
from rsi_mvp.modules import load_prompt, usable_events  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
SCHEMA = S.load_schema(str(ROOT / "schemas"), "events_v2")
REF = json.loads((FIX / "video_840_reference.json").read_text(encoding="utf-8"))
V1 = json.loads((FIX / "video_840_events_v1_gemini.json").read_text(encoding="utf-8"))
DUR = 25.85


def F(value, evidence="observed", confidence="high"):
    return {"value": value, "evidence": evidence, "confidence": confidence}


def good_v2():
    """A v2 parse of 840 that matches the human review (hand-written, not model output)."""
    ev = [
        {"event_id": "E1", "start_s": 5.0, "end_s": 9.0, "key_timestamp_s": 6.0, "room": "kitchen", "people_visible": ["P1"],
         "actor": F("P1"), "action": F("walk_to"), "object": F("none", "none"), "state_change": None,
         "observation": "man in light blue walks to the back counter", "annotation_index": None},
        {"event_id": "E2", "start_s": 6.8, "end_s": 7.8, "key_timestamp_s": 7.0, "room": "living room", "people_visible": ["P2"],
         "actor": F("P2"), "action": F("reach", confidence="medium"), "object": F("unknown", "unknown", "low"),
         "state_change": None, "observation": "woman bends toward the coffee table", "annotation_index": 1},
        {"event_id": "E3", "start_s": 9.0, "end_s": 10.5, "key_timestamp_s": 10.0, "room": "kitchen", "people_visible": ["P1", "P2"],
         "actor": F("P2"), "action": F("enter_room"), "object": F("none", "none"), "state_change": None,
         "observation": "woman enters through the left doorway", "annotation_index": 2},
        {"event_id": "E4", "start_s": 17.5, "end_s": 19.0, "key_timestamp_s": 18.6, "room": "kitchen", "people_visible": ["P1", "P2"],
         "actor": F("P2"), "action": F("open"), "object": F("fridge"),
         "state_change": {"object": "fridge", "from": "closed", "to": "open", "last_before_s": 18.0, "first_after_s": 18.5,
                          "evidence": "observed", "confidence": "high"},
         "observation": "fridge door opens, interior lit", "annotation_index": 4},
        {"event_id": "E5", "start_s": 25.0, "end_s": 25.85, "key_timestamp_s": 25.7, "room": "kitchen", "people_visible": ["P1", "P2"],
         "actor": F("P2", confidence="medium"), "action": F("close", confidence="medium"), "object": F("fridge"),
         "state_change": {"object": "fridge", "from": "open", "to": "closed", "last_before_s": 25.5, "first_after_s": 25.6,
                          "evidence": "observed", "confidence": "medium"},
         "observation": "fridge interior goes dark in the last frames", "annotation_index": 6},
    ]
    for e in ev:
        e["event_interval"] = {"start_s": e["start_s"], "end_s": e["end_s"]}
        e["visible_evidence_intervals"] = [dict(e["event_interval"])]
    return {"people": [{"person_id": "P1", "appearance": "man, light blue shirt, hair not clear", "first_seen_s": 5.0,
                        "last_seen_s": 25.85, "confidence": "high"},
                       {"person_id": "P2", "appearance": "woman, green sleeveless top, black skirt", "first_seen_s": 6.8,
                        "last_seen_s": 25.85, "confidence": "high"}],
            "camera_segments": [{"start_s": 0, "end_s": 6.75, "room": "kitchen", "confidence": "high"},
                                {"start_s": 6.75, "end_s": 8.25, "room": "living room", "confidence": "high"},
                                {"start_s": 8.25, "end_s": 25.85, "room": "kitchen", "confidence": "high"}],
            "events": ev,
            "annotation_alignment": [
                {"annotation_index": 0, "status": "not_visible", "event_id": None, "note": ""},
                {"annotation_index": 1, "status": "partially_visible", "event_id": "E2", "note": "bend seen, grab not"},
                {"annotation_index": 2, "status": "matched", "event_id": "E3", "note": ""},
                {"annotation_index": 3, "status": "not_visible", "event_id": None, "note": ""},
                {"annotation_index": 4, "status": "matched", "event_id": "E4", "note": ""},
                {"annotation_index": 5, "status": "not_visible", "event_id": None, "note": "hands hidden"},
                {"annotation_index": 6, "status": "matched", "event_id": "E5", "note": ""}],
            "unknowns": [{"event_id": "E2", "field": "object", "description": "object in hand not visible"},
                         {"event_id": None, "field": "other", "description": "putin beer not visible; hands hidden"}]}


def val(d, n=7):
    return P.events_v2_validator(SCHEMA, DUR, n)(d)


# ---------- the v1 Gemini parse of 840 must be caught by v2 rules ----------

def test_v1_parse_fails_reference_on_known_errors():
    v2 = P.upgrade_v1(V1)
    rows = {r["fact_id"]: r for r in P.check_against_reference(v2, REF)}
    assert rows["F1"]["passed"]                       # 2 people: v1 got this right
    assert not rows["F3"]["passed"]                   # fridge close placed ~2 s early
    assert rows["F4"]["passed"] and rows["F5"]["passed"]  # annotation-copied grab/put no longer usable under v2


def test_v1_known_errors_were_usable_under_v1_rules():
    """Documents the bug: under v1 the three bad events E2/E6/E7 all passed the usable filter."""
    u1 = usable_events(V1)
    assert {"E2", "E6", "E7"} <= set(u1)


def test_upgraded_v1_state_changes_are_not_usable_in_v2():
    u2 = P.usable_events_v2(P.upgrade_v1(V1))
    assert "E7" not in u2 and "E5" not in u2          # no observed bracket -> not evidence
    assert "E2" not in u2 and "E6" not in u2          # annotation_only object


# ---------- a correct v2 parse passes everything ----------

def test_good_v2_parse_is_valid_and_matches_reference():
    d = good_v2()
    assert val(d) == []
    rows = P.check_against_reference(d, REF)
    assert all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]
    assert set(P.usable_events_v2(d)) == {"E1", "E3", "E4", "E5"}


# ---------- rule 1: state change bracket ----------

def test_state_change_bracket_rules():
    d = good_v2()
    d["events"][4]["state_change"]["last_before_s"] = 21.5     # 840's real v1 error: 4.1 s wide
    assert any("wider than" in e for e in val(d))
    d = good_v2()
    d["events"][4]["key_timestamp_s"] = 25.1                    # key frame before the change
    d["events"][4]["start_s"] = 25.0
    assert any("key_timestamp_s must be >= first_after_s" in e for e in val(d))
    d = good_v2()
    d["events"][3]["state_change"]["first_after_s"] = 17.9      # after < before
    assert any("last_before_s must be <" in e for e in val(d))


def test_reference_catches_bracket_that_misses_true_change():
    d = good_v2()
    sc = d["events"][4]["state_change"]
    d["events"][4].update(start_s=23.0, end_s=24.5, key_timestamp_s=24.0)
    d["events"][4]["event_interval"] = {"start_s": 23.0, "end_s": 24.5}
    d["events"][4]["visible_evidence_intervals"] = [{"start_s": 23.0, "end_s": 24.5}]
    sc.update(last_before_s=23.0, first_after_s=23.5)            # tight but wrong (v1-like time)
    assert val(d) == []                                          # schema/format alone cannot catch this
    f3 = next(r for r in P.check_against_reference(d, REF) if r["fact_id"] == "F3")
    assert not f3["passed"]                                      # the 840 regression fixture does


# ---------- rule 2: annotation_only is never evidence ----------

def test_annotation_only_never_usable_and_never_high():
    d = good_v2()
    e = d["events"][1]
    e["action"] = F("grab", "annotation_only", "medium")
    e["object"] = F("beer", "annotation_only", "medium")
    d["unknowns"] += [{"event_id": "E2", "field": "action", "description": "grab only in hint"}]
    assert val(d) == []
    assert "E2" not in P.usable_events_v2(d)
    e["object"]["confidence"] = "high"
    assert any("cannot have high confidence" in x for x in val(d))


def test_matched_alignment_requires_observed_action():
    d = good_v2()
    d["events"][1]["action"] = F("grab", "annotation_only", "medium")
    d["unknowns"].append({"event_id": "E2", "field": "action", "description": "grab only in hint"})
    d["annotation_alignment"][1]["status"] = "matched"
    assert any("'matched' but action evidence" in x for x in val(d))


# ---------- rule 3: per-field evidence ----------

def test_each_field_gates_usability_independently():
    for field, bad in (("actor", F("P2", "inferred", "medium")), ("action", F("open", "inferred", "medium")),
                       ("object", F("fridge", "inferred", "medium"))):
        d = good_v2()
        d["events"][3][field] = bad
        d["unknowns"].append({"event_id": "E4", "field": field, "description": "not seen"})
        if field == "action":   # an unobserved action may not be aligned as "matched"
            d["annotation_alignment"][4]["status"] = "partially_visible"
        assert val(d) == [], field
        assert "E4" not in P.usable_events_v2(d), field
    d = good_v2()
    d["events"][3]["state_change"]["evidence"] = "inferred"
    d["events"][3]["state_change"]["confidence"] = "medium"
    d["unknowns"].append({"event_id": "E4", "field": "state_change", "description": "not seen"})
    assert val(d) == [] and "E4" not in P.usable_events_v2(d)


# ---------- rule 4: unknowns are mandatory ----------

def test_missing_unknowns_entry_is_rejected():
    d = good_v2()
    d["unknowns"] = []                                           # 840 v1 returned unknowns: []
    errs = val(d)
    assert any("E2.object" in e and "needs an unknowns entry" in e for e in errs)
    d = good_v2()
    d["events"][2]["actor"] = {"value": "unknown", "evidence": "unknown", "confidence": "low"}
    d["events"][2]["people_visible"] = ["unknown"]
    assert any("E3.actor" in e for e in val(d))


def test_actor_unknown_consistency():
    d = good_v2()
    d["events"][2]["actor"] = {"value": "unknown", "evidence": "observed", "confidence": "medium"}
    assert any("iff evidence 'unknown'" in e for e in val(d))


# ---------- prompts ----------

def test_v2_prompts_load_and_mention_rules():
    s, u = load_prompt(ROOT / "prompts", "event_parser_v2")
    for needle in ("last_before_s", "first_after_s", "NOT evidence", "unknowns", "partially_visible"):
        assert needle in s + u
    s, u = load_prompt(ROOT / "prompts", "feasibility_v2")
    assert "NOT non-visibility" in s and "different room while" not in s


def test_invisible_intervals_are_not_usable():
    d = good_v2()
    d["events"][0]["visible_evidence_intervals"] = []
    assert val(d)
    assert "E1" not in P.usable_events_v2(d)


def test_qa_rejects_hidden_gap_even_inside_event_span():
    schema = S.load_schema(str(ROOT / "schemas"), "qa_candidates")
    import rsi_mvp.mock as mock
    # Empty schema isolates the semantic timestamp gate from QA formatting.
    ev = good_v2()["events"][0]
    ev["visible_evidence_intervals"] = [{"start_s": 5, "end_s": 6}, {"start_s": 8, "end_s": 9}]
    q = {"target_capability": "event_sequence", "evidence_event_ids": ["E1"],
         "cot": [], "evidence_timestamps_s": [7], "options": {"A": "a", "B": "b", "C": "c"}}
    assert S.qa_validator({}, {"E1": ev}, {"event_sequence"}, 2, 1)({"qa": [q]})
    q["evidence_timestamps_s"] = [6]
    assert not S.qa_validator({}, {"E1": ev}, {"event_sequence"}, 2, 1)({"qa": [q]})

"""Offline tests. No network: every Teacher call goes to MockTeacher or a custom responder."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp import modules as M  # noqa: E402
from rsi_mvp import schemas as S  # noqa: E402
from rsi_mvp.cli import load_cfg  # noqa: E402
from rsi_mvp.mock import default_responder  # noqa: E402
from rsi_mvp.pipeline import run  # noqa: E402
from rsi_mvp.teacher import Caller, CallFailed, MockTeacher, Request  # noqa: E402

SD = str(ROOT / "schemas")
VIDEO = ROOT / "data" / "muma_train" / "videos" / "video_840.mp4"
needs_video = pytest.mark.skipif(not VIDEO.exists(), reason="local MuMA sample videos not present")


def good_events():
    return {"people": [{"person_id": "P1", "appearance": "green top", "first_seen_s": 6, "last_seen_s": 25, "confidence": "high"},
                       {"person_id": "P2", "appearance": "light blue shirt", "first_seen_s": 8, "last_seen_s": 25, "confidence": "medium"}],
            "camera_segments": [{"start_s": 0, "end_s": 7, "room": "kitchen", "confidence": "high"}],
            "events": [{"event_id": "E1", "start_s": 6.5, "end_s": 7.5, "key_timestamp_s": 7.0, "actor": "P1",
                        "action_type": "grab", "object": "unknown", "object_source": "unknown", "room": "livingroom",
                        "state_change": None, "people_visible": ["P1"], "observation": "bends at coffee table",
                        "confidence": "medium", "source": "both", "annotation_index": 1, "uncertainty": "object not legible"},
                       {"event_id": "E2", "start_s": 18, "end_s": 20, "key_timestamp_s": 19, "actor": "P1",
                        "action_type": "open", "object": "fridge", "object_source": "observed", "room": "kitchen",
                        "state_change": {"object": "fridge", "from": "closed", "to": "open"},
                        "people_visible": ["P1", "P2"], "observation": "fridge door swings open", "confidence": "high",
                        "source": "both", "annotation_index": 4, "uncertainty": ""}],
            "annotation_alignment": [{"annotation_index": i, "status": "not_visible", "event_id": None, "note": ""}
                                     for i in range(7)],
            "unknowns": []}


def test_events_validator_accepts_and_rejects():
    v = S.events_validator(S.load_schema(SD, "events"), 25.9, 7)
    assert v(good_events()) == []
    bad = copy.deepcopy(good_events())
    bad["events"][0]["actor"] = "P9"                 # actor not in people
    bad["events"][1]["key_timestamp_s"] = 40         # outside video and outside [start,end]
    bad["annotation_alignment"].pop()                # alignment must cover all 7 hints
    errs = " | ".join(v(bad))
    assert "actor P9" in errs and "times not" in errs and "annotation_alignment" in errs
    bad2 = copy.deepcopy(good_events())
    bad2["events"][0]["actor"] = "Jessica"           # names are not allowed, only P-ids or unknown
    assert S.events_validator(S.load_schema(SD, "events"), 25.9, 7)(bad2)


def test_usable_events_excludes_unknown_actor_low_conf_annotation_only():
    ev = good_events()
    ev["events"].append({**ev["events"][1], "event_id": "E3", "actor": "unknown"})
    ev["events"].append({**ev["events"][1], "event_id": "E4", "confidence": "low"})
    ev["events"].append({**ev["events"][1], "event_id": "E5", "source": "annotation_only", "confidence": "medium"})
    assert set(M.usable_events(ev)) == {"E1", "E2"}


def test_feasibility_gate_downgrades_supported_on_unusable_evidence(tmp_path):
    ev = good_events()
    ev["events"].append({**ev["events"][1], "event_id": "E3", "confidence": "low"})
    reply = {"assessments": [
        {"capability": c, "status": "supported", "required_evidence": ["x"],
         "found_evidence": [{"event_id": "E3" if c == "object_state_tracking" else "E2", "role": "r"}],
         "missing_information": [], "rationale": "model says yes"} for c in S.CAPABILITIES]}
    reply["assessments"][2]["status"] = "uncertain"   # information_visibility uncertain
    caller = Caller(MockTeacher(lambda r: reply), tmp_path / "c", tmp_path / "e.jsonl", tmp_path / "r.jsonl", backoff_s=0)
    cfg = load_cfg(None)
    ctx = M.Ctx(cfg, ROOT, caller, "840", VIDEO, 25.9, [None] * 7, tmp_path, None)
    out = {a["capability"]: a for a in M.assess_feasibility(ctx, ev)["assessments"]}
    assert out["event_sequence"]["status"] == "supported"
    assert out["object_state_tracking"]["status"] == "uncertain"          # cited a low-confidence event
    assert out["belief_tracking"]["status"] == "uncertain"                # needs information_visibility
    assert M.supported_caps({"assessments": list(out.values())}, ["event_sequence", "object_state_tracking"]) == ["event_sequence"]


def test_generator_skips_without_supported_caps(tmp_path):
    called = []
    caller = Caller(MockTeacher(lambda r: called.append(r) or {}), tmp_path / "c", tmp_path / "e", tmp_path / "r", backoff_s=0)
    ctx = M.Ctx(load_cfg(None), ROOT, caller, "840", VIDEO, 25.9, [], tmp_path, None)
    g = M.generate_qa(ctx, good_events(), {"assessments": []}, [])
    assert g["qa"] == [] and g["skipped"] and not called                 # 0 questions, no API call


def test_qa_validator_rejects_uncited_and_out_of_span_timestamps():
    ev = good_events()
    usable = M.usable_events(ev)
    v = S.qa_validator(S.load_schema(SD, "qa_candidates"), usable, {"event_sequence"}, 2, 1.0)
    q = {"target_capability": "event_sequence", "question": "What happened first in the video?",
         "options": {"A": "fridge opened", "B": "bent at table", "C": "left the room"}, "answer": "B",
         "cot": [{"step": 1, "claim": "bends at 7s", "event_ids": ["E1"], "timestamps_s": [7.0]},
                 {"step": 2, "claim": "fridge opens at 19s", "event_ids": ["E2"], "timestamps_s": [19.0]}],
         "evidence_event_ids": ["E1", "E2"], "evidence_timestamps_s": [7.0, 19.0], "difficulty": "medium",
         "shortcut_risk_note": ""}
    assert v({"decision_note": "", "qa": [q]}) == []
    q2 = copy.deepcopy(q)
    q2["evidence_timestamps_s"] = [7.0, 12.0]        # 12 s is inside no cited event
    q2["target_capability"] = "belief_tracking"       # not supported
    errs = " | ".join(v({"decision_note": "", "qa": [q2]}))
    assert "12.0s lies outside" in errs and "not supported" in errs
    q3 = copy.deepcopy(q)
    q3["evidence_event_ids"] = ["E9"]
    assert "not a usable event" in " | ".join(v({"decision_note": "", "qa": [q3]}))


def _ver(blind="B", text=("cannot_determine", "cannot_determine"), claims=("supported",), **audit):
    a = {"identity_consistent": "yes", "temporal_order_correct": "yes", "answer_unique": "yes",
         "requires_unobservable_info": "no", "issues": [],
         "claims": [{"claim_id": f"S{i + 1}", "verdict": c, "checked_timestamp_s": 1, "note": ""} for i, c in enumerate(claims)]}
    a.update(audit)
    return {"blind": {"answer": blind, "confidence": "high", "relied_timestamps_s": [], "reasoning_brief": "",
                      "other_defensible_options": [], "answerable_from_video": blind != "cannot_determine", "issues": []},
            "text_only": [{"trial": i, "mapped_answer": t} for i, t in enumerate(text)], "audit": a}


Q = {"sample_id": "muma840_q1", "video_id": "840", "question": "Which happened first?", "difficulty": "medium",
     "options": {"A": "She opened the fridge", "B": "She bent at the table", "C": "She left the kitchen"}, "answer": "B"}


def test_filter_rules():
    cfg = load_cfg(None)
    assert M.filter_qa(Q, _ver(), cfg, []) == (True, [])
    assert "blind_answer_mismatch" in M.filter_qa(Q, _ver(blind="A"), cfg, [])[1][0]
    assert "not_answerable_from_video" in M.filter_qa(Q, _ver(blind="cannot_determine"), cfg, [])[1]
    assert any(r.startswith("text_only_shortcut") for r in M.filter_qa(Q, _ver(text=("B", "B")), cfg, [])[1])
    assert any(r.startswith("claims_not_supported") for r in M.filter_qa(Q, _ver(claims=("supported", "contradicted")), cfg, [])[1])
    assert "answer_unique:unclear" in M.filter_qa(Q, _ver(answer_unique="unclear"), cfg, [])[1]
    long_q = {**Q, "options": {**Q["options"], "B": "She bent down at the coffee table in the living room and picked something up"}}
    assert "length_bias" in M.filter_qa(long_q, _ver(), cfg, [])[1]
    assert any(r.startswith("duplicate_of") for r in M.filter_qa({**Q, "sample_id": "x"}, _ver(), cfg, [Q])[1])


def test_caller_retries_bad_json_then_caches(tmp_path):
    replies = iter(["not json at all", json.dumps({"answer": "A", "confidence": "low", "reasoning_brief": ""})])
    t = MockTeacher(lambda r: next(replies))
    c = Caller(t, tmp_path / "c", tmp_path / "e.jsonl", tmp_path / "r.jsonl", backoff_s=0)
    req = Request("verify_text", "x", "m", "sys", "user")
    val = S.simple_validator(S.load_schema(SD, "verify_text"))
    r1 = c.call(req, val, "1")
    assert r1.attempts == 2 and not r1.cached
    r2 = c.call(req, val, "1")
    assert r2.cached and len(t.calls) == 2
    assert "invalid_json" in (tmp_path / "e.jsonl").read_text()


def test_caller_budget_is_hard(tmp_path):
    c = Caller(MockTeacher(lambda r: "{}"), tmp_path / "c", tmp_path / "e", tmp_path / "r",
               backoff_s=0, max_api_calls=1, max_attempts=3)
    with pytest.raises(CallFailed) as ei:
        c.call(Request("verify_text", "x", "m", "s", "u"), S.simple_validator(S.load_schema(SD, "verify_text")), "1")
    assert c.stats["api_calls"] == 1 and ei.value.kind == "budget"


def test_prompts_fill_without_leftover_placeholders():
    for name in ("event_parser", "feasibility", "qa_generator", "verify_blind", "verify_text", "verify_audit"):
        sys_t, usr_t = M.load_prompt(ROOT / "prompts", name)
        assert sys_t and usr_t
    with pytest.raises(ValueError):
        M.fill("{a} {b}", a=1)


def test_blind_verifier_prompt_never_contains_answer_or_events(tmp_path):
    seen = []
    t = MockTeacher(lambda r: seen.append(r) or default_responder(r))
    caller = Caller(t, tmp_path / "c", tmp_path / "e", tmp_path / "r", backoff_s=0)
    cfg = load_cfg(None)
    ctx = M.Ctx(cfg, ROOT, caller, "840", VIDEO, 25.9, [], tmp_path, frames=None)
    q = {**Q, "cot": [{"step": 1, "claim": "SECRET-COT-CLAIM", "event_ids": ["E1"], "timestamps_s": [7.0]}],
         "evidence_event_ids": ["E1"], "evidence_timestamps_s": [7.0]}
    M.verify_qa(ctx, q)
    blind = [r for r in seen if r.task == "verify_blind"][0]
    text = [r for r in seen if r.task == "verify_text"]
    assert "Proposed answer" not in blind.user and "SECRET-COT-CLAIM" not in blind.user
    assert all(not r.media for r in text) and all("SECRET-COT-CLAIM" not in r.user for r in text)
    assert blind.media and blind.media[0].kind == "video"


@needs_video
def test_end_to_end_mock_run(tmp_path):
    cfg = load_cfg(None)
    s = run(cfg, ROOT, ["840", "187"], tmp_path / "run", mock=True)
    rows = {r["video_id"]: r for r in s["videos"]}
    assert rows["187"]["status"] == "skipped" and "no API call" in rows["187"]["reason"]
    assert rows["840"]["status"] == "ok" and rows["840"]["video"]["hf_sha256_match"]
    acc = [json.loads(l) for l in (tmp_path / "run" / "verified_qa.jsonl").read_text().splitlines()]
    assert acc, "mock QA should pass the mock verifier"
    q = acc[0]
    assert q["video_id"] == "840" and q["provenance"]["video_sha256"] == rows["840"]["video"]["sha256"]
    assert q["evidence_frames"]
    for f in q["evidence_frames"]:
        assert (tmp_path / "run" / f["path"]).exists()
        assert abs(f["frame_time_s"] - f["requested_s"]) <= 0.05   # nearest frame at 20 fps


@needs_video
def test_cli_defaults_to_v2_and_rejects_existing_output(tmp_path):
    from rsi_mvp.cli import main
    out = tmp_path / "cli_v2"
    assert main(["run", "--mock", "--videos", "840", "--out", str(out)]) == 0
    events = json.loads((out / "videos/840/events.json").read_text())
    summary = json.loads((out / "run_summary.json").read_text())
    assert events["parser_version"] == "v2"
    assert summary["videos"][0]["status"] == "ok"
    assert summary["totals"]["qa_generated"] > 0
    assert all("visible_evidence_intervals" in e and isinstance(e["action"], dict) for e in events["events"])
    assert (out / "cache/event_parser_v2").is_dir()
    assert not (out / "cache/event_parser").exists()
    for key in ("parser_version", "schema_version", "prompt_version", "config_fingerprint"):
        assert summary[key] == events[key]
    with pytest.raises(ValueError, match="nonempty"):
        main(["run", "--mock", "--videos", "840", "--out", str(out)])


@needs_video
def test_v1_configuration_remains_supported(tmp_path):
    cfg = load_cfg(None)
    cfg["parser_version"] = "v1"
    out = tmp_path / "v1"
    summary = run(cfg, ROOT, ["840"], out, mock=True)
    assert summary["parser_version"] == "v1"
    assert summary["videos"][0]["status"] == "ok"
    assert (out / "cache/event_parser").is_dir()

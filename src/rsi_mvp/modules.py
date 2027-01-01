"""The four Teacher-backed modules plus the rule-based Data Filter.

A  parse_events        video + annotation hints   -> observable events (people, times, actors, states)
B0 assess_feasibility  events only                -> supported / uncertain / unsupported per capability
B  generate_qa         supported caps + usable events -> 0..2 MCQs with cited evidence
C  verify_qa           fresh-context checks: blind answer from video, text-only probes, claim audit
D  filter_qa           deterministic rules over everything above

Independence of C: the blind verifier never sees the answer key, the CoT, or the parsed events;
the text-only probe never sees the video; the claim audit sees the claims but is asked to judge
each against the video rather than to grade the answer.
"""
from __future__ import annotations

import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

from . import schemas as S
from .media import frame_at
from .teacher import Caller, CallFailed, Media, Request

USABLE_CONF = {"high", "medium"}
USABLE_SOURCE = {"observed", "both"}


def load_prompt(prompt_dir: Path, name: str) -> tuple[str, str]:
    text = (prompt_dir / f"{name}.md").read_text(encoding="utf-8")
    m = re.match(r"\s*# SYSTEM\s*\n(.*?)\n# USER\s*\n(.*)\Z", text, re.S)
    if not m:
        raise ValueError(f"prompt {name}.md must have '# SYSTEM' then '# USER' sections")
    return m.group(1).strip(), m.group(2).strip()


def fill(template: str, **kw) -> str:
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    left = re.findall(r"\{[a-z_]+\}", out)
    if left:
        raise ValueError(f"unfilled placeholders: {sorted(set(left))}")
    return out


class Ctx:
    """Everything a module needs for one video."""

    def __init__(self, cfg: dict, root: Path, caller: Caller, video_id: str, video_path: Path,
                 duration_s: float, annotation: list, out_dir: Path, frames: list[dict] | None):
        self.cfg, self.root, self.caller = cfg, root, caller
        self.video_id, self.video_path, self.duration_s = video_id, video_path, duration_s
        self.annotation, self.out_dir, self.frames = annotation, out_dir, frames
        self.prompt_dir = root / cfg["paths"]["prompts"]
        self.schema_dir = str(root / cfg["paths"]["schemas"])
        self.t = cfg["teacher"]

    def schema(self, name: str) -> dict:
        return S.load_schema(self.schema_dir, name)

    def schema_text(self, name: str) -> str:
        return json.dumps(self.schema(name), ensure_ascii=False, indent=1)

    def video_media(self) -> tuple[list[Media], str]:
        if self.t.get("input_mode", "video") == "video":
            return [Media("video", str(self.video_path), "video/mp4")], "The full video is attached."
        imgs = [Media("image", f["path"], "image/jpeg", label=f"Frame {f['index'] + 1} | t={f['t_s']:.1f}s")
                for f in self.frames]
        return imgs, (f"{len(imgs)} frames sampled at {self.t['frames_fps']} fps are attached, each preceded by its "
                      "timestamp label. Motion between frames is not visible; treat brief actions as uncertain.")

    def request(self, task: str, model_key: str, system: str, user: str, media: list[Media]) -> Request:
        return Request(task=task, item_id=self.video_id, model=self.t["models"][model_key], system=system,
                       user=user, media=media, temperature=float(self.t.get("temperature", 0.2)),
                       max_output_tokens=int(self.t.get("max_output_tokens", 16384)))


# ---------------------------------------------------------------- A: event parser
def annotation_lines(annotation: list) -> str:
    return "\n".join(f"[{i}] {a if a is not None else 'null'}" for i, a in enumerate(annotation)) or "(empty)"


def parse_events(ctx: Ctx) -> dict:
    system, user_t = load_prompt(ctx.prompt_dir, "event_parser")
    media, note = ctx.video_media()
    user = fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s, media_note=note,
                annotation_lines=annotation_lines(ctx.annotation), schema=ctx.schema_text("events"))
    v = S.events_validator(ctx.schema("events"), ctx.duration_s, len(ctx.annotation))
    r = ctx.caller.call(ctx.request("event_parser", "event_parser", system, user, media), v, S.SCHEMA_VERSION)
    return {"video_id": ctx.video_id, "duration_s": ctx.duration_s, "model": r.model, "cached": r.cached,
            "cache_key": r.cache_key, **r.data}


def usable_events(events: dict) -> dict[str, dict]:
    if events.get("parser_version") == "v2" or (events.get("events") and isinstance(events["events"][0].get("action"), dict)):
        from .parser_v2 import usable_events_v2
        return usable_events_v2(events)
    return {e["event_id"]: e for e in events["events"]
            if e["confidence"] in USABLE_CONF and e["source"] in USABLE_SOURCE and e["actor"] != "unknown"}


# ---------------------------------------------------------------- B0: feasibility
def assess_feasibility(ctx: Ctx, events: dict) -> dict:
    system, user_t = load_prompt(ctx.prompt_dir, "feasibility_v2" if events.get("parser_version") == "v2" else "feasibility")
    ev_view = {k: events[k] for k in ("people", "camera_segments", "events", "unknowns")}
    user = fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s,
                events_json=json.dumps(ev_view, ensure_ascii=False, indent=1), schema=ctx.schema_text("feasibility"))
    eids = {e["event_id"] for e in events["events"]}
    v = S.feasibility_validator(ctx.schema("feasibility"), eids)
    r = ctx.caller.call(ctx.request("feasibility", "feasibility", system, user, []), v, S.SCHEMA_VERSION)
    data = r.data
    # Rule gate on top of the model's judgement: "supported" must rest on usable events.
    usable = usable_events(events)
    for a in data["assessments"]:
        a["model_status"] = a["status"]
        cited = [f["event_id"] for f in a["found_evidence"]]
        bad = [e for e in cited if e not in usable]
        if a["status"] == "supported" and bad:
            a["status"] = "uncertain"
            a["gate_note"] = f"downgraded: cites non-usable events {bad} (low confidence, annotation_only or unknown actor)"
        if a["status"] == "supported" and a["capability"] == "belief_tracking":
            iv = next(x for x in data["assessments"] if x["capability"] == "information_visibility")
            if iv["status"] != "supported":
                a["status"] = "uncertain"
                a["gate_note"] = "downgraded: belief_tracking requires information_visibility supported"
    return {"video_id": ctx.video_id, "model": r.model, "cached": r.cached, "cache_key": r.cache_key, **data}


def supported_caps(feas: dict, targets: list[str]) -> list[str]:
    return [a["capability"] for a in feas["assessments"] if a["status"] == "supported" and a["capability"] in targets]


# ---------------------------------------------------------------- B: QA generator
def generate_qa(ctx: Ctx, events: dict, feas: dict, caps: list[str]) -> dict:
    if not caps:
        return {"video_id": ctx.video_id, "skipped": True, "decision_note": "no supported target capability", "qa": []}
    usable = usable_events(events)
    if not usable:
        return {"video_id": ctx.video_id, "skipped": True, "decision_note": "no usable events", "qa": []}
    system_t, user_t = load_prompt(ctx.prompt_dir, "qa_generator_v2" if events.get("parser_version") == "v2" else "qa_generator")
    max_qa = int(ctx.cfg["pipeline"]["max_qa_per_video"])
    system = fill(system_t, max_qa=max_qa)
    feas_view = [a for a in feas["assessments"] if a["capability"] in caps]
    user = fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s, supported_capabilities=", ".join(caps),
                people_json=json.dumps(events["people"], ensure_ascii=False, indent=1),
                usable_events_json=json.dumps(list(usable.values()), ensure_ascii=False, indent=1),
                feasibility_json=json.dumps(feas_view, ensure_ascii=False, indent=1),
                schema=ctx.schema_text("qa_candidates"))
    v = S.qa_validator(ctx.schema("qa_candidates"), usable, set(caps), max_qa,
                       float(ctx.cfg["pipeline"]["timestamp_tolerance_s"]))
    r = ctx.caller.call(ctx.request("qa_generator", "qa_generator", system, user, []), v, S.SCHEMA_VERSION)
    qa = []
    for i, q in enumerate(r.data["qa"]):
        q = dict(q)
        q["sample_id"] = f"muma{ctx.video_id}_q{i + 1}"
        q["video_id"] = ctx.video_id
        q["generation_model"] = r.model
        qa.append(q)
    return {"video_id": ctx.video_id, "skipped": False, "model": r.model, "cached": r.cached,
            "cache_key": r.cache_key, "decision_note": r.data["decision_note"], "qa": qa}


def export_evidence_frames(ctx: Ctx, q: dict, events: dict) -> list[dict]:
    """Save one labelled JPEG per evidence timestamp so every QA is traceable to pixels."""
    ev = {e["event_id"]: e for e in events["events"]}
    ts = sorted(set(q["evidence_timestamps_s"]))[: int(ctx.cfg["pipeline"]["max_evidence_frames_per_qa"])]
    out = []
    for t in ts:
        owner = next((eid for eid in q["evidence_event_ids"] if any(v["start_s"] <= t <= v["end_s"] for v in ev[eid].get("visible_evidence_intervals", [{"start_s": ev[eid]["start_s"] - 1, "end_s": ev[eid]["end_s"] + 1}]))), None)
        p = ctx.out_dir / "evidence_frames" / q["sample_id"] / f"t{t:06.2f}s.jpg"
        info = frame_at(ctx.video_path, t, p, int(ctx.cfg["pipeline"]["evidence_frame_max_side"]),
                        label=f"{ctx.video_id} t={t:.1f}s")
        info["event_id"] = owner
        # stored relative to the run directory (out_dir = <run>/videos/<id>), so runs can be moved
        info["path"] = Path(info["path"]).relative_to(ctx.out_dir.parent.parent).as_posix()
        out.append(info)
    return out


# ---------------------------------------------------------------- C: independent verifier
def _shuffle_options(q: dict, seed: int) -> tuple[dict, dict]:
    """Return (shown_options, shown_letter->original_letter). Tests position bias in the text probe."""
    letters = ["A", "B", "C"]
    perm = letters[:]
    random.Random(seed).shuffle(perm)
    shown = {new: q["options"][orig] for new, orig in zip(letters, perm)}
    return shown, dict(zip(letters, perm))


def verify_qa(ctx: Ctx, q: dict) -> dict:
    res: dict = {"sample_id": q["sample_id"], "video_id": ctx.video_id}
    media, note = ctx.video_media()
    o = q["options"]

    # C1 blind answer from the video (no key, no events, no CoT)
    sys1, usr1 = load_prompt(ctx.prompt_dir, "verify_blind")
    u1 = fill(usr1, video_id=ctx.video_id, duration_s=ctx.duration_s, media_note=note, question=q["question"],
              option_a=o["A"], option_b=o["B"], option_c=o["C"], schema=ctx.schema_text("verify_blind"))
    req1 = ctx.request("verify_blind", "verifier", sys1, u1, media)
    req1.item_id = q["sample_id"]
    try:
        r1 = ctx.caller.call(req1, S.simple_validator(ctx.schema("verify_blind")), S.SCHEMA_VERSION)
        res["blind"] = {**r1.data, "model": r1.model, "cached": r1.cached}
    except CallFailed as e:
        res["blind"] = {"error": str(e), "kind": e.kind}

    # C2 text-only probes, options shuffled per trial (no video)
    sys2, usr2 = load_prompt(ctx.prompt_dir, "verify_text")
    trials = []
    for k in range(int(ctx.cfg["pipeline"]["n_text_only_trials"])):
        shown, back = _shuffle_options(q, seed=hash((q["sample_id"], k)) & 0xFFFF)
        u2 = fill(usr2, question=q["question"], option_a=shown["A"], option_b=shown["B"], option_c=shown["C"],
                  schema=ctx.schema_text("verify_text"))
        req2 = ctx.request("verify_text", "verifier", sys2, u2, [])
        req2.item_id = f"{q['sample_id']}_t{k}"
        try:
            r2 = ctx.caller.call(req2, S.simple_validator(ctx.schema("verify_text")), S.SCHEMA_VERSION)
            a = r2.data["answer"]
            trials.append({"trial": k, "shown_answer": a, "mapped_answer": back.get(a, a),
                           "confidence": r2.data["confidence"], "cached": r2.cached})
        except CallFailed as e:
            trials.append({"trial": k, "error": str(e), "kind": e.kind})
    res["text_only"] = trials

    # C3 claim-by-claim audit against the video
    claims = [{"claim_id": f"S{s['step']}", "claim": s["claim"], "timestamps_s": s["timestamps_s"]} for s in q["cot"]]
    sys3, usr3 = load_prompt(ctx.prompt_dir, "verify_audit")
    u3 = fill(usr3, video_id=ctx.video_id, duration_s=ctx.duration_s, media_note=note, question=q["question"],
              option_a=o["A"], option_b=o["B"], option_c=o["C"], answer=q["answer"],
              claims_json=json.dumps(claims, ensure_ascii=False, indent=1), schema=ctx.schema_text("verify_audit"))
    req3 = ctx.request("verify_audit", "verifier", sys3, u3, media)
    req3.item_id = q["sample_id"]
    try:
        r3 = ctx.caller.call(req3, S.simple_validator(ctx.schema("verify_audit")), S.SCHEMA_VERSION)
        res["audit"] = {**r3.data, "model": r3.model, "cached": r3.cached}
    except CallFailed as e:
        res["audit"] = {"error": str(e), "kind": e.kind}
    return res


# ---------------------------------------------------------------- D: data filter (rules only)
def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def filter_qa(q: dict, ver: dict, cfg: dict, accepted_so_far: list[dict]) -> tuple[bool, list[str]]:
    f = cfg["filters"]
    reasons: list[str] = []
    b = ver.get("blind", {})
    if "error" in b:
        reasons.append(f"verifier_error:blind:{b.get('kind')}")
    else:
        if not b["answerable_from_video"] or b["answer"] == "cannot_determine":
            reasons.append("not_answerable_from_video")
        elif b["answer"] != q["answer"]:
            reasons.append(f"blind_answer_mismatch:{b['answer']}!={q['answer']}")
        if b["other_defensible_options"]:
            reasons.append(f"multiple_defensible:{','.join(b['other_defensible_options'])}")
    tt = [t for t in ver.get("text_only", []) if "error" not in t]
    if any("error" in t for t in ver.get("text_only", [])):
        reasons.append("verifier_error:text_only")
    if tt and all(t["mapped_answer"] == q["answer"] for t in tt):
        reasons.append(f"text_only_shortcut:{len(tt)}/{len(tt)}")
    a = ver.get("audit", {})
    if "error" in a:
        reasons.append(f"verifier_error:audit:{a.get('kind')}")
    else:
        bad = [c["claim_id"] for c in a["claims"] if c["verdict"] in ("unsupported", "contradicted")]
        if bad:
            reasons.append(f"claims_not_supported:{','.join(bad)}")
        unseen = [c["claim_id"] for c in a["claims"] if c["verdict"] == "cannot_see"]
        if unseen:
            reasons.append(f"claims_cannot_see:{','.join(unseen)}")
        for k in ("identity_consistent", "temporal_order_correct", "answer_unique"):
            if a[k] != "yes":
                reasons.append(f"{k}:{a[k]}")
        if a["requires_unobservable_info"] != "no":
            reasons.append(f"requires_unobservable_info:{a['requires_unobservable_info']}")
    opts = q["options"]
    lens = {k: len(v) for k, v in opts.items()}
    ans_len, others = lens[q["answer"]], [v for k, v in lens.items() if k != q["answer"]]
    if ans_len > f["length_bias_ratio"] * max(others) or ans_len * f["length_bias_ratio"] < min(others):
        reasons.append("length_bias")
    keys = list(opts)
    for i in range(3):
        for j in range(i + 1, 3):
            if _sim(opts[keys[i]], opts[keys[j]]) > f["option_similarity_max"]:
                reasons.append(f"near_duplicate_options:{keys[i]}{keys[j]}")
    for prev in accepted_so_far:
        if prev["video_id"] == q["video_id"] and _sim(prev["question"], q["question"]) > f["question_dup_similarity"]:
            reasons.append(f"duplicate_of:{prev['sample_id']}")
    if q["difficulty"] == "easy" and tt and any(t["mapped_answer"] == q["answer"] for t in tt):
        reasons.append("too_easy")
    return (not reasons), reasons

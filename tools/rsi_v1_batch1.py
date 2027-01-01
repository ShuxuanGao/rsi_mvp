"""RSI V1 Batch 1: defect-driven Intention / Belief-Knowledge QA synthesis on MuMA-ToM training videos.

Stages per video (all Gemini calls go through Caller -> cache + raw log + cost ledger):
  1 parse      event_parser_v2 (video)                      -> videos/<id>/events.json
  2 evidence   evidence_extract_v3 (video + usable events)  -> videos/<id>/evidence.json
               + code gate: >=2 time-distinct facts, cited events usable, timestamps inside visible
                 intervals, revealing fact after target moment (I1-I3, B1), observer present for B2
  3 generate   qa_generate_v3 (text only, one call per supported episode) -> videos/<id>/qa_generated.json
               + code gate: option length ratio, distractor roles, capability wording
  4 verify     independent calls per QA: blind (video), text-only x2 (no video, shuffled),
               claim audit (video + CoT), ToM downgrade (clip up to target moment + full video)
  5 filter     deterministic rules over 4 -> auto_accepted / auto_rejected / needs_review

  python tools/rsi_v1_batch1.py select            # offline, needs leak check results
  python tools/rsi_v1_batch1.py run --videos 1234 # smoke on one video
  python tools/rsi_v1_batch1.py run               # all selected videos; resumable
  python tools/rsi_v1_batch1.py report
Every QA row: human_review_status=pending, training_eligible=false, training_compat=pending_config.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from rsi_mvp import modules as M  # noqa: E402
from rsi_mvp import schemas as S  # noqa: E402
from rsi_mvp.cost import CostLedger, GatewayMeter, Pricing, build_report, write_markdown  # noqa: E402
from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, sha256_file, write_json  # noqa: E402
from rsi_mvp.media import frame_at, probe  # noqa: E402
from rsi_mvp.parser_v2 import parse_events_v2, usable_events_v2  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, GeminiTeacher, Media, Request, now  # noqa: E402

CFG_PATH = ROOT / "configs" / "rsi_v1_batch1.yaml"
FFMPEG = r"D:/ProgramData/ffmpeg-2024-11-03-git-df00705e00-essentials_build/bin/ffmpeg.exe"
CAP_OF = {"I1_distal_goal": "intention", "I2_search_target": "intention", "I3_instrumental_step": "intention",
          "B1_actor_false_location": "belief_knowledge", "B2_observer_information_access": "belief_knowledge",
          "B3_knowledge_update": "belief_knowledge"}
REVEAL_AFTER = {"I1_distal_goal", "I2_search_target", "I3_instrumental_step", "B1_actor_false_location"}
BELIEF_WORDS = re.compile(r"\b(think|thinks|thought|believe|believes|believed|expect|expects|expected|know|knows|knew|"
                          r"aware|assume|assumes|assumed|realize|realizes|remember|remembers)\b", re.I)
INTENT_WORDS = re.compile(r"\b(why|purpose|goal|trying to|intend|intends|in order to|looking for|plan|plans|planning|"
                          r"want|wants|aim|aims|so that|reason)\b", re.I)


def load_cfg():
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    return cfg, ROOT / cfg["output_dir"]


# ================================================================== select (offline)
PAT = re.compile(r"\[(\w+)\]\s*<(\w+)>\s*\((\d+)\)(?:\s*<(\w+)>\s*\((\d+)\))?")
ROOMS = {"kitchen", "bedroom", "livingroom", "bathroom"}


def strata_tags(seq) -> set[str]:
    acts = [m for m in (PAT.match(s) for s in seq or [] if s) if m]
    tags = set()
    for i, m in enumerate(acts):
        if m.group(1) == "open":
            for n in acts[i + 1:]:
                if n.group(1) == "grab":
                    break
                if n.group(1) == "close" and n.group(3) == m.group(3):
                    tags.add("S1_search")
                    break
        if m.group(1) == "grab":
            rest = acts[i + 1:]
            if any(n.group(1) == "walk" and n.group(2) in ROOMS for n in rest) and \
                    any(n.group(1) in ("putin", "putback") and n.group(3) == m.group(3) for n in rest):
                tags.add("S2_carry")
    if len({m.group(3) for m in acts if m.group(1) == "open"}) >= 2:
        tags.add("S3_multi_container")
    return tags


def cmd_select(cfg, out, _a):
    sel_path = out / "selection.json"
    if sel_path.exists():
        print("selection.json exists (frozen); delete it to reselect")
        print(json.dumps(read_json(sel_path)["summary"], indent=1))
        return
    ann = read_json(cfg["paths"]["annotation"])
    leak = read_json(ROOT / cfg["leak_check"]["summary"])
    flagged = set(leak["frame_hit_train_videos_strict"]) | set(leak["script_hit_train_videos_list"]) | \
        set(leak["id_overlap_bench"]) | set(leak["sha_overlap"]["bench"]) | set(leak["sha_overlap"]["intentbench"])
    flagged = {re.sub(r"\D", "", x) for x in flagged}
    prev = set(map(str, cfg["exclude"]["previously_used"]))
    prev |= {os.path.basename(p) for p in glob.glob(str(ROOT / "outputs/synth_targeted_v1/videos/*"))}
    dur = {r.split(",")[0][6:-4]: float(r.split(",")[1]) for r in
           (ROOT / "outputs/rsi_v1_design/muma_durations.csv").read_text().splitlines() if r.strip()}
    excl, pool = Counter(), defaultdict(list)
    for p in sorted(glob.glob(os.path.join(cfg["paths"]["videos"], "video_*.mp4"))):
        vid = re.sub(r"\D", "", Path(p).stem)
        seq = ann.get(vid)
        n_valid = sum(1 for s in seq or [] if s)
        if vid in flagged:
            excl["leak_check_flagged"] += 1; continue
        if vid in prev:
            excl["previously_used"] += 1; continue
        if not seq or n_valid == 0:
            excl["all_null_or_missing_annotation"] += 1; continue
        if dur[vid] > cfg["select"]["max_duration_s"]:
            excl["too_long"] += 1; continue
        if n_valid < cfg["select"]["min_valid_actions"]:
            excl["too_few_actions"] += 1; continue
        tags = strata_tags(seq)
        # assign one primary stratum (priority S1 > S3 > S2), S4 = none
        st = next((s for s in ("S1_search", "S3_multi_container", "S2_carry") if s in tags), "S4_control")
        pool[st].append({"video_id": vid, "path": p, "duration_s": dur[vid], "tags": sorted(tags)})
    rng = random.Random(cfg["select"]["seed"])
    chosen, reserve, leftovers = [], {}, {}
    for st, n in cfg["select"]["strata"].items():
        items = pool[st]
        bins = defaultdict(list)
        for it in items:
            bins[0 if it["duration_s"] <= 25 else 1 if it["duration_s"] <= 40 else 2].append(it)
        for b in bins.values():
            rng.shuffle(b)
        picked = []
        while len(picked) < n and any(bins.values()):
            for k in sorted(bins):
                if bins[k] and len(picked) < n:
                    picked.append(bins[k].pop())
        for it in picked:
            it["stratum"] = st
            it["sha256"] = sha256_file(it["path"])
        chosen += picked
        reserve[st] = [it["video_id"] for b in bins.values() for it in b][:10]
        leftovers[st] = [it for k in sorted(bins) for it in bins[k]]
    # strata that came up short (e.g. S3 empty after leak exclusion) are refilled from fallback strata
    target = sum(cfg["select"]["strata"].values())
    reallocated = []
    for st in cfg["select"].get("fallback_strata", []):
        while len(chosen) < target and leftovers.get(st):
            it = leftovers[st].pop(0)
            it.update(stratum=st, sha256=sha256_file(it["path"]), fill="shortfall_reallocation")
            chosen.append(it); reallocated.append(it["video_id"])
            reserve[st] = [x for x in reserve[st] if x != it["video_id"]]
    for it in chosen:
        it["leak_check"] = {"v1_fingerprint_script_id_sha": "passed", "fg_foreground": "pending"}
    summary = {"pool_sizes": {k: len(v) for k, v in pool.items()}, "excluded": dict(excl),
               "chosen_by_stratum": dict(Counter(c["stratum"] for c in chosen)), "n_chosen": len(chosen),
               "target": target, "reallocated_for_shortfall": reallocated}
    write_json(sel_path, {"created_at": now(), "seed": cfg["select"]["seed"], "leak_summary": cfg["leak_check"]["summary"],
                          "summary": summary, "videos": chosen, "reserve_by_stratum": reserve,
                          "rule": "annotation used only for stratification, never as evidence"})
    print(json.dumps(summary, indent=1))


# ================================================================== helpers
class B1Ctx(M.Ctx):
    def request(self, task, model_key, system, user, media, **kw):
        r = super().request(task, model_key, system, user, media)
        r.video_id = self.video_id
        t = self.cfg["teacher"]
        r.video_fps = t.get("video_fps")
        r.media_resolution = t.get("media_resolution")
        mo = (t.get("max_output_tokens_by_task") or {}).get(task)
        if mo:
            r.max_output_tokens = int(mo)
        for k, v in kw.items():
            setattr(r, k, v)
        return r


def clip_video(src: str, t_end: float, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-t", f"{t_end:.2f}", "-an", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "23", str(dst)], check=True)
    return dst


def in_visible(t: float, ev: dict, tol: float) -> bool:
    return any(v["start_s"] - tol <= t <= v["end_s"] + tol for v in ev["visible_evidence_intervals"])


# ================================================================== stage 2: evidence
def evidence_validator(schema, usable, people, duration, tol):
    pids = {p["person_id"] for p in people}

    def check(d):
        errs = S.schema_errors(schema, d)
        if errs:
            return errs
        for ep in d["episodes"]:
            i = ep["episode_id"]
            if CAP_OF[ep["subtype"]] != ep["capability"]:
                errs.append(f"{i}: subtype {ep['subtype']} belongs to {CAP_OF[ep['subtype']]}, not {ep['capability']}")
            if ep["actor"] not in pids:
                errs.append(f"{i}: actor {ep['actor']} not in people")
            if ep.get("observer") and ep["observer"] not in pids:
                errs.append(f"{i}: observer {ep['observer']} not in people")
            if not ep["revealing_fact_index"] < len(ep["observed_facts"]):
                errs.append(f"{i}: revealing_fact_index out of range")
            for f in ep["observed_facts"]:
                if f["event_id"] not in usable:
                    errs.append(f"{i}: fact cites {f['event_id']} which is not an observed (usable) event")
                if not 0 <= f["t_start"] <= f["t_end"] <= duration + tol:
                    errs.append(f"{i}: fact times out of range")
        return errs
    return check


def gate_episode(ep, usable, tol) -> list[str]:
    """Code gate on top of the model's 'supported' (status rules the model cannot argue around)."""
    r = []
    facts = ep["observed_facts"]
    if ep["status"] != "supported":
        r.append("model_status_uncertain")
    starts = sorted(f["t_start"] for f in facts)
    if len({f["event_id"] for f in facts}) < 2 or starts[-1] - starts[0] < 1.0:
        r.append("fewer_than_two_time_distinct_facts")
    for f in facts:
        ev = usable.get(f["event_id"])
        if ev and not (in_visible(f["t_start"], ev, tol) or in_visible(f["t_end"], ev, tol)):
            r.append(f"fact_time_outside_visible_interval:{f['event_id']}")
    rev = facts[ep["revealing_fact_index"]]
    if ep["subtype"] in REVEAL_AFTER and rev["t_start"] < ep["target_moment_s"] + 0.5:
        r.append("revealing_fact_not_after_target_moment")
    if ep["subtype"] == "B2_observer_information_access":
        if not ep.get("observer") or ep["observer"] == ep["actor"]:
            r.append("B2_needs_distinct_observer")
    if not ep["competing_explanations"]:
        r.append("no_competing_explanations_considered")
    return r


def extract_evidence(ctx, events, defect_note):
    usable = usable_events_v2(events)
    system, user_t = M.load_prompt(ctx.prompt_dir, "evidence_extract_v3")
    schema = S.load_schema(ctx.schema_dir, "evidence_v3")
    media, note = ctx.video_media()
    user = M.fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s, media_note=note,
                  people_json=json.dumps(events["people"], ensure_ascii=False, indent=1),
                  usable_events_json=json.dumps(list(usable.values()), ensure_ascii=False, indent=1),
                  camera_json=json.dumps(events["camera_segments"], ensure_ascii=False, indent=1),
                  defect_note=defect_note, schema=json.dumps(schema, ensure_ascii=False, indent=1))
    tol = float(ctx.cfg["pipeline"]["timestamp_tolerance_s"])
    v = evidence_validator(schema, usable, events["people"], ctx.duration_s, tol)
    r = ctx.caller.call(ctx.request("evidence_extract", "evidence", system, user, media), v, "ev3")
    eps = []
    for ep in r.data["episodes"]:
        g = gate_episode(ep, usable, tol)
        eps.append({**ep, "gate_reasons": g, "gate_pass": not g})
    return {"video_id": ctx.video_id, "model": r.model, "cache_key": r.cache_key, "cached": r.cached,
            "episodes": eps, "rejected_subtypes": r.data["rejected_subtypes"], "notes": r.data["notes"]}


# ================================================================== stage 3: generate
def qa_validator(schema, ep, duration, max_qa):
    def check(d):
        errs = S.schema_errors(schema, d)
        if errs:
            return errs
        if len(d["qa"]) > max_qa:
            errs.append(f"at most {max_qa} questions")
        for i, q in enumerate(d["qa"]):
            roles = q["distractor_roles"]
            wrong = {k for k in "ABCD" if k != q["answer"]}
            if set(roles) != wrong:
                errs.append(f"qa[{i}]: distractor_roles must cover exactly the wrong options {sorted(wrong)}")
            vals = set(roles.values())
            for need in ("true_but_irrelevant", "text_prior_lure"):
                if need not in vals:
                    errs.append(f"qa[{i}]: needs a {need} distractor")
            for t in q["evidence_timestamps_s"] + [x for s in q["cot"] for x in s["timestamps_s"]]:
                if t > duration + 1:
                    errs.append(f"qa[{i}]: timestamp {t} beyond video end")
            if q["cot"][-1]["kind"] != "answer":
                errs.append(f"qa[{i}]: last CoT step must be kind 'answer'")
        return errs
    return check


def code_checks_qa(q, ep, cfg) -> list[str]:
    r = []
    lens = [len(v) for v in q["options"].values()]
    if max(lens) > cfg["filters"]["length_ratio_max"] * min(lens):
        r.append("option_length_imbalance")
    al = len(q["options"][q["answer"]])
    others = [len(v) for k, v in q["options"].items() if k != q["answer"]]
    if al > max(others) * 1.15 and al == max(lens):
        r.append("answer_is_longest_by_margin")
    opts = [o.lower().strip(" .") for o in q["options"].values()]
    pre = os.path.commonprefix(opts)
    suf = os.path.commonprefix([o[::-1] for o in opts])[::-1]
    cores = [o[len(pre):len(o) - len(suf)] if len(o) > len(pre) + len(suf) else o for o in opts]
    for i in range(4):
        for j in range(i + 1, 4):
            # parallel grammar is required; only the differing cores must be distinct
            if cores[i] == cores[j] or SequenceMatcher(None, cores[i], cores[j]).ratio() > cfg["filters"]["option_similarity_max"]:
                r.append("near_duplicate_options")
    text = q["question"]
    if ep["capability"] == "belief_knowledge" and not BELIEF_WORDS.search(text):
        r.append("belief_label_but_question_not_about_belief")
    if ep["capability"] == "intention" and BELIEF_WORDS.search(text) and not INTENT_WORDS.search(text):
        r.append("intention_label_but_question_phrased_as_belief")
    ev_ts = {round(f["t_start"]) for f in ep["observed_facts"]} | {round(f["t_end"]) for f in ep["observed_facts"]}
    cot_ts = {round(t) for s in q["cot"] for t in s["timestamps_s"]}
    if len({t for t in cot_ts}) < 2:
        r.append("cot_cites_fewer_than_two_timestamps")
    if cot_ts and not any(abs(t - e) <= 2 for t in cot_ts for e in ev_ts):
        r.append("cot_timestamps_not_in_episode")
    return r


def generate(ctx, events, ep, defect_basis):
    system_t, user_t = M.load_prompt(ctx.prompt_dir, "qa_generate_v3")
    schema = S.load_schema(ctx.schema_dir, "qa_v3")
    max_qa = int(ctx.cfg["pipeline"]["max_qa_per_episode"])
    ep_view = {k: ep[k] for k in ("episode_id", "capability", "subtype", "actor", "observer", "target_moment_s",
                                  "mental_state_target", "observed_facts", "revealing_fact_index",
                                  "why_requires_inference", "competing_explanations", "why_competitors_ruled_out")
               if k in ep}
    user = M.fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s,
                  people_json=json.dumps(events["people"], ensure_ascii=False, indent=1),
                  episode_json=json.dumps(ep_view, ensure_ascii=False, indent=1), defect_basis=defect_basis,
                  schema=json.dumps(schema, ensure_ascii=False, indent=1))
    req = ctx.request("qa_generate_v3", "qa_generator", M.fill(system_t, max_qa=max_qa), user, [],
                      capability=ep["capability"])
    req.item_id = f"{ctx.video_id}_{ep['episode_id']}"
    r = ctx.caller.call(req, qa_validator(schema, ep, ctx.duration_s, max_qa), "qa3")
    return r


# ================================================================== stage 4: verify
def _opts(q, order):
    return {f"option_{k.lower()}": q["options"][o] for k, o in zip("ABCD", order)}


def verify(ctx, q, ep):
    media, note = ctx.video_media()
    res = {}
    sch = lambda n: S.load_schema(ctx.schema_dir, n)
    sj = lambda n: json.dumps(sch(n), ensure_ascii=False, indent=1)
    qid, cap = q["qa_id"], ep["capability"]

    def call(task, prompt, fill_kw, media_, schema_name, item_suffix=""):
        s, u = M.load_prompt(ctx.prompt_dir, prompt)
        req = ctx.request(task, "verifier", s, M.fill(u, **fill_kw, schema=sj(schema_name)), media_,
                          qa_id=qid, capability=cap)
        req.item_id = qid + item_suffix
        try:
            r = ctx.caller.call(req, S.simple_validator(sch(schema_name)), "v3")
            return {**r.data, "model": r.model, "cached": r.cached}
        except CallFailed as e:
            return {"error": str(e)[:500], "kind": e.kind}

    base = dict(video_id=ctx.video_id, duration_s=ctx.duration_s, media_note=note, question=q["question"])
    # C1 blind: no answer key, no events, no CoT
    res["blind"] = call("verify_blind", "verify_blind_v3", {**base, **_opts(q, "ABCD")}, media, "verify_blind_v3")
    # C4 text-only x2 with shuffled options, no video
    res["text_only"] = []
    for k in range(int(ctx.cfg["pipeline"]["n_text_only_trials"])):
        order = list("ABCD")
        random.Random(f"{qid}-{k}").shuffle(order)
        r = call("verify_text", "verify_text_v3", {"question": q["question"], **_opts(q, order)}, [], "verify_text_v3", f"_t{k}")
        if "error" not in r:
            r["mapped_answer"] = dict(zip("ABCD", order)).get(r["answer"], r["answer"])
        res["text_only"].append(r)
    # C2/C5 claim audit: sees answer + CoT claims, judges each against the video
    claims = [{"claim_id": f"S{s['step']}", "claim": s["claim"], "timestamps_s": s["timestamps_s"]} for s in q["cot"]]
    res["audit"] = call("verify_audit", "verify_audit_v3",
                        {**base, **_opts(q, "ABCD"), "answer": q["answer"],
                         "claims_json": json.dumps(claims, ensure_ascii=False, indent=1)}, media, "verify_audit_v3")
    # C6 ToM downgrade: clip ending just after the target moment + full video
    t0 = max(0.0, ep["target_moment_s"] - ctx.cfg["pipeline"]["downgrade_pre_s"])
    t1 = min(ctx.duration_s, ep["target_moment_s"] + ctx.cfg["pipeline"]["downgrade_post_s"])
    clip = clip_video(str(ctx.video_path), t1, ctx.out_dir / "clips" / f"{qid}_0-{t1:.1f}s.mp4")
    media2 = [Media("video", str(clip), "video/mp4")] + media
    res["tom"] = call("verify_tom_downgrade", "verify_tom_v3",
                      {**base, **_opts(q, "ABCD"), "answer": q["answer"], "capability": cap,
                       "window_start": f"{0.0:.1f}", "window_end": f"{t1:.1f}",
                       "media_note": "Two videos are attached: first the clip, then the full video."},
                      media2, "verify_tom_v3")
    res["downgrade_window_s"] = [round(t0, 2), round(t1, 2)]
    return res


# ================================================================== stage 5: filter
def classify(q, ep, ver, code_reasons, cfg):
    """Return (verdict, reasons_by_dimension). Dimensions are reported separately as the user asked."""
    dim = {"evidence": [], "uniqueness": [], "shortcut": [], "tom_match": [], "format": list(code_reasons), "verifier_error": []}
    b, a, t = ver["blind"], ver["audit"], ver["tom"]
    for name, x in (("blind", b), ("audit", a), ("tom", t)):
        if "error" in x:
            dim["verifier_error"].append(f"{name}:{x['kind']}")
    if "error" not in b:
        if not b["answerable_from_video"] or b["answer"] == "cannot_determine":
            dim["evidence"].append("blind_not_answerable")
        elif b["answer"] != q["answer"]:
            role = q["distractor_roles"].get(b["answer"])
            dim["uniqueness"].append(f"blind_chose_other:{role}")
        if b["other_defensible_options"]:
            dim["uniqueness"].append("blind_other_defensible")
    if "error" not in a:
        bad = [c["claim_id"] for c in a["claims"] if c["verdict"] in ("unsupported", "contradicted")]
        if bad:
            dim["evidence"].append("cot_claims_not_supported")
        if any(c["verdict"] == "cannot_see" for c in a["claims"]):
            dim["evidence"].append("cot_claims_cannot_see")
        if a["temporal_order_correct"] != "yes":
            dim["evidence"].append(f"temporal_order:{a['temporal_order_correct']}")
        if a["identity_consistent"] != "yes":
            dim["evidence"].append(f"identity:{a['identity_consistent']}")
        if a["answer_unique"] != "yes":
            dim["uniqueness"].append(f"audit_answer_unique:{a['answer_unique']}")
        if a["requires_unobservable_info"] == "yes":
            dim["evidence"].append("requires_unobservable_info")
        # timestamp check vs checked timestamps
        tol = cfg["pipeline"]["timestamp_tolerance_s"]
        for c, s in zip(a["claims"], q["cot"]):
            if c["verdict"] == "supported" and c["checked_timestamp_s"] is not None and s["timestamps_s"] and \
                    min(abs(c["checked_timestamp_s"] - x) for x in s["timestamps_s"]) > tol + 1.0:
                dim["evidence"].append("timestamp_mismatch")
                break
    tt = [x for x in ver["text_only"] if "error" not in x]
    if any("error" in x for x in ver["text_only"]):
        dim["verifier_error"].append("text_only")
    hits = sum(x["mapped_answer"] == q["answer"] for x in tt)
    if hits >= 1:
        dim["shortcut"].append(f"text_only_correct:{hits}/{len(tt)}")
    if "error" not in t:
        if t["tests"] == "action_recognition":
            dim["tom_match"].append("judged_action_recognition")
        elif t["tests"] != ep["capability"]:
            dim["tom_match"].append(f"tests_{t['tests']}_not_{ep['capability']}")
        if not t["declared_capability_matches"]:
            dim["tom_match"].append("declared_capability_mismatch")
        if t["window_only_answer"] == q["answer"] and t["window_only_confidence"] in ("high", "medium"):
            dim["tom_match"].append("downgrade_window_suffices")
        if t["n_independent_events_needed"] < 2:
            dim["tom_match"].append("fewer_than_two_events_needed")
    dim = {k: sorted(set(v)) for k, v in dim.items()}
    hard = [k for k in ("evidence", "uniqueness", "shortcut", "tom_match", "format") if dim[k]]
    if dim["verifier_error"] and not hard:
        verdict = "needs_review"
    elif hard:
        verdict = "auto_rejected"
    else:
        verdict = "auto_accepted"
    return verdict, dim


# ================================================================== run
def make_caller(cfg, out):
    t = cfg["teacher"]
    key = os.environ.get(t["api_key_env"]) or os.environ.get(t.get("api_key_env_fallback", ""), "")
    base = os.environ[t["base_url_env"]]
    teacher = RawLogTeacher(GeminiTeacher(base_url=base, api_key=key, api_root=t["api_root"],
                                          proxy=cfg["network"]["proxy"], timeout_s=float(t["timeout_s"])),
                            out / "raw_responses.jsonl", key)
    ledger = CostLedger(out, cfg["run_name"], Pricing(ROOT / cfg["pricing"]))
    caller = Caller(teacher, out / "cache", out / "errors.jsonl", out / "requests.jsonl",
                    max_attempts=int(t["max_attempts"]), backoff_s=float(t["backoff_s"]), ledger=ledger)
    meter = GatewayMeter(out, base, key, cfg["network"]["proxy"])
    return caller, meter


class RawLogTeacher:
    """Saves every raw API response text (success or not) before parsing. Never logs the key."""
    name = "gemini"

    def __init__(self, inner, path, secret):
        self.inner, self.path, self._s = inner, path, secret

    def complete(self, req):
        from rsi_mvp.teacher import TeacherError
        try:
            r = self.inner.complete(req)
        except TeacherError as e:
            append_jsonl(self.path, {"time": now(), "task": req.task, "item_id": req.item_id, "ok": False,
                                     "kind": e.kind, "message": str(e).replace(self._s, "***")[:1000],
                                     "usage_raw": getattr(e, "raw_usage", None)})
            raise
        append_jsonl(self.path, {"time": now(), "task": req.task, "item_id": req.item_id, "ok": True,
                                 "model": r.model, "response_id": r.response_id, "finish_reason": r.finish_reason,
                                 "usage_raw": r.raw_usage, "raw_text": r.text})
        return r


def defect_texts(cfg):
    d = cfg["defect_basis"]
    note = "\n".join(f"- {k}: {v['hypothesis']} (cluster counts {v['counts']})" for k, v in d.items())
    sc = d["option_shortcut_all"]["hypothesis"]
    return note, {k: f"{k}: {v['hypothesis']} Also: {sc}" for k, v in d.items()}


def process_video(cfg, out, caller, v, ann, defect_note, defect_by_cap, pool_lock):
    vid = v["video_id"]
    vdir = out / "videos" / vid
    done_path = vdir / "DONE.json"
    if done_path.exists():
        return read_json(done_path)
    row = {"video_id": vid, "stratum": v["stratum"], "duration_s": v["duration_s"], "started": now()}
    ctx = B1Ctx(cfg, ROOT, caller, vid, Path(v["path"]), v["duration_s"], ann.get(vid) or [], vdir, None)
    qa_rows = []
    try:
        events = parse_events_v2(ctx)
        write_json(vdir / "events.json", events)
        usable = usable_events_v2(events)
        row.update(n_events=len(events["events"]), n_usable=len(usable), n_people=len(events["people"]))
        if len(usable) < 2:
            row["stop"] = "fewer_than_2_usable_events"
            raise StopIteration
        ev = extract_evidence(ctx, events, defect_note)
        write_json(vdir / "evidence.json", ev)
        row["episodes"] = [{"id": e["episode_id"], "subtype": e["subtype"], "status": e["status"],
                            "gate": e["gate_reasons"]} for e in ev["episodes"]]
        passing = [e for e in ev["episodes"] if e["gate_pass"]]
        if not passing:
            row["stop"] = "no_episode_passed_evidence_gate"
            raise StopIteration
        gens = []
        for ep in passing:
            try:
                r = generate(ctx, events, ep, defect_by_cap[ep["capability"]])
            except CallFailed as e:
                gens.append({"episode_id": ep["episode_id"], "error": str(e)[:300], "kind": e.kind})
                continue
            gens.append({"episode_id": ep["episode_id"], "cache_key": r.cache_key, "skip_reason": r.data["skip_reason"],
                         "n": len(r.data["qa"])})
            for j, q in enumerate(r.data["qa"]):
                q = dict(q)
                q["qa_id"] = f"rsiv1_muma{vid}_{ep['episode_id']}_{ep['subtype'][:2]}_{j + 1}"
                qa_rows.append((q, ep, r))
        write_json(vdir / "qa_generated.json", {"gens": gens, "qa": [q for q, _, _ in qa_rows]})
        row["n_qa"] = len(qa_rows)
        for q, ep, r in qa_rows:
            code = code_checks_qa(q, ep, cfg)
            ver = verify(ctx, q, ep)
            verdict, dims = classify(q, ep, ver, code, cfg)
            frames = []
            for t in sorted(set(q["evidence_timestamps_s"]))[:6]:
                fp = vdir / "evidence_frames" / q["qa_id"] / f"t{t:06.2f}s.jpg"
                info = frame_at(v["path"], t, fp, 640, label=f"{vid} t={t:.1f}s")
                info["path"] = fp.relative_to(out).as_posix()
                frames.append(info)
            rec = build_record(cfg, v, events, ep, q, r, ver, verdict, dims, frames)
            with pool_lock:
                append_jsonl(out / "qa_all.jsonl", rec)
            print(f"  {q['qa_id']} {ep['subtype']} -> {verdict} "
                  f"{ {k: x for k, x in dims.items() if x} }", flush=True)
        row["stop"] = "verified"
    except StopIteration:
        pass
    except CallFailed as e:
        row.update(stop="failed", failure_kind=e.kind, error=str(e)[:400])
    row["finished"] = now()
    if row["stop"] != "failed":
        write_json(done_path, row)      # failed videos are retried on resume (cache avoids repeat calls)
    append_jsonl(out / "videos.jsonl", row)
    print(f"video {vid} [{v['stratum']}] {row['stop']} usable={row.get('n_usable')} "
          f"episodes={len(row.get('episodes', []))} qa={row.get('n_qa', 0)}", flush=True)
    return row


def build_record(cfg, v, events, ep, q, r, ver, verdict, dims, frames):
    people = {p["person_id"]: p["appearance"] for p in events["people"]}
    return {
        "qa_id": q["qa_id"], "dataset_version": cfg["run_name"],
        "video": {"source": "MuMA-ToM/training_set", "video_id": v["video_id"], "path": v["path"], "sha256": v["sha256"],
                  "duration_s": v["duration_s"], "has_audio": False, "clip": None, "stratum": v["stratum"]},
        "target_capability": ep["capability"], "subtype": ep["subtype"],
        "defect_basis": {"hypothesis_cluster": cfg["defect_basis"][ep["capability"]]["cluster"],
                         "text": cfg["defect_basis"][ep["capability"]]["hypothesis"],
                         "status": "teacher_hypothesis", "confirmed": False},
        "question": q["question"], "options": q["options"], "answer": q["answer"],
        "distractor_roles": q["distractor_roles"], "cot": q["cot"],
        "evidence": [{"t_start": f["t_start"], "t_end": f["t_end"], "event_id": f["event_id"], "modality": "visual",
                      "description": f["fact"]} for f in ep["observed_facts"]],
        "evidence_timestamps_s": q["evidence_timestamps_s"], "evidence_frames": frames,
        "episode": {k: ep[k] for k in ("episode_id", "actor", "observer", "target_moment_s", "mental_state_target",
                                       "revealing_fact_index", "action_only_paraphrase", "why_paraphrase_differs",
                                       "competing_explanations", "why_competitors_ruled_out") if k in ep},
        "actor_description": people.get(ep["actor"]),
        "generator": {"model": r.model, "cache_key": r.cache_key,
                      "prompt_version": {n: _phash(n) for n in ("event_parser_v2", "evidence_extract_v3", "qa_generate_v3")}},
        "quality_checks": ver, "check_dimensions": dims, "auto_verdict": verdict,
        "reject_reasons": [f"{k}:{x}" for k, xs in dims.items() for x in xs],
        "token_budget": {"target_model": "Qwen3-Omni-30B-A3B-Instruct", "status": "pending_config",
                         "video_tokens": None, "total": None},
        "training_compat": "pending_config",
        "leak_check": {"status": "v1_passed_fg_pending", "v1_fingerprint_script_id_sha": "passed",
                       "fg_foreground": "pending", "summary": cfg["leak_check"]["summary"]},
        "human_review_status": "pending", "training_eligible": False, "created_at": now()}


def _phash(name):
    import hashlib
    return hashlib.sha256((ROOT / "prompts" / f"{name}.md").read_bytes()).hexdigest()[:12]


def cmd_run(cfg, out, a):
    sel = read_json(out / "selection.json")
    vids = sel["videos"]
    if a.videos:
        want = set(a.videos.split(","))
        vids = [v for v in vids if v["video_id"] in want]
    lock = out / "RUN.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another run is active (delete it if the previous run crashed)")
    try:
        caller, meter = make_caller(cfg, out)
        meter.snapshot(f"run_start:{a.videos or 'all'}")
        write_json(out / "run_manifest.json", {"updated": now(), "config": cfg, "argv": sys.argv,
                                               "prompts": {p.stem: _phash(p.stem) for p in (ROOT / "prompts").glob("*_v3.md")} |
                                               {"event_parser_v2": _phash("event_parser_v2")}})
        ann = read_json(cfg["paths"]["annotation"])
        note, by_cap = defect_texts(cfg)
        pl = threading.Lock()
        with ThreadPoolExecutor(max_workers=int(cfg["pipeline"]["video_workers"])) as ex:
            list(ex.map(lambda v: process_video(cfg, out, caller, v, ann, note, by_cap, pl), vids))
        meter.snapshot(f"run_end:{a.videos or 'all'}")
        print("caller stats", caller.stats)
    finally:
        lock.unlink(missing_ok=True)


def cmd_report(cfg, out, _a):
    rows = {}
    for r in read_jsonl(out / "qa_all.jsonl"):
        rows[r["qa_id"]] = r                          # last write wins (resume)
    rows = list(rows.values())
    for name, verdict in (("qa_accepted.jsonl", "auto_accepted"), ("qa_rejected.jsonl", "auto_rejected"),
                          ("qa_needs_review.jsonl", "needs_review")):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                if r["auto_verdict"] == verdict:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    human = {}
    hp = out / "human_review.jsonl"
    for h in read_jsonl(hp):
        human[h["qa_id"]] = h["verdict"]
    qa_rows = [{"qa_id": r["qa_id"], "video_id": r["video"]["video_id"], "target_capability": r["target_capability"],
                "auto_verdict": r["auto_verdict"], "human_verdict": human.get(r["qa_id"])} for r in rows]
    dur = [float(x.split(",")[1]) for x in (ROOT / "outputs/rsi_v1_design/muma_durations.csv").read_text().splitlines() if x.strip()]
    cost = build_report(out, qa_rows, pool_durations=dur, pricing=Pricing(ROOT / cfg["pricing"]))
    write_markdown(cost, out / "cost" / "cost_report.md")
    vids = {}
    for v in read_jsonl(out / "videos.jsonl"):
        vids[v["video_id"]] = v
    rep = {"generated_at": now(), "videos": len(vids), "video_stop": dict(Counter(v["stop"] for v in vids.values())),
           "episodes": dict(Counter(e["subtype"] for v in vids.values() for e in v.get("episodes", []))),
           "episodes_gate_pass": dict(Counter(e["subtype"] for v in vids.values() for e in v.get("episodes", []) if not e["gate"])),
           "episode_gate_reasons": dict(Counter(g.split(":")[0] for v in vids.values() for e in v.get("episodes", []) for g in e["gate"])),
           "qa_total": len(rows), "verdicts": dict(Counter(r["auto_verdict"] for r in rows)),
           "by_capability": {c: dict(Counter(r["auto_verdict"] for r in rows if r["target_capability"] == c))
                             for c in ("intention", "belief_knowledge")},
           "by_subtype": {s: dict(Counter(r["auto_verdict"] for r in rows if r["subtype"] == s))
                          for s in sorted({r["subtype"] for r in rows})},
           "by_stratum": {s: dict(Counter(r["auto_verdict"] for r in rows if r["video"]["stratum"] == s))
                          for s in sorted({r["video"]["stratum"] for r in rows})},
           "dimension_fail_counts": {d: sum(bool(r["check_dimensions"][d]) for r in rows)
                                     for d in ("evidence", "uniqueness", "shortcut", "tom_match", "format", "verifier_error")},
           "reason_counts": dict(Counter(x for r in rows for x in r["reject_reasons"]).most_common()),
           "text_only_accuracy_accepted": _tacc([r for r in rows if r["auto_verdict"] == "auto_accepted"]),
           "text_only_accuracy_all": _tacc(rows),
           "answer_position": dict(Counter(r["answer"] for r in rows)),
           "cost_summary": {"list_estimate_usd": cost["total"]["list_estimate_usd"], "gateway_billed": cost["gateway_billed"],
                            "unit_costs_list_estimate": cost["unit_costs_list_estimate"],
                            "unit_costs_gateway_scaled": cost.get("unit_costs_gateway_scaled")}}
    write_json(out / "batch_report.json", rep)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


def _tacc(rows):
    n = c = 0
    for r in rows:
        for t in r["quality_checks"]["text_only"]:
            if "error" not in t:
                n += 1
                c += t["mapped_answer"] == r["answer"]
    return {"trials": n, "correct": c, "acc": round(c / n, 3) if n else None, "chance": 0.25}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "run", "report"])
    ap.add_argument("--videos", default=None, help="comma-separated video ids (subset of selection)")
    a = ap.parse_args()
    cfg, out = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    {"select": cmd_select, "run": cmd_run, "report": cmd_report}[a.cmd](cfg, out, a)


if __name__ == "__main__":
    main()

"""Defect-targeted QA synthesis MVP on MuMA-ToM *training* videos (no API key handling beyond env).

Pipeline per video (reuses rsi_mvp.parser_v2 / modules):
  screen   offline: exclusion lists + annotation structure hints (hints only pick candidates; never evidence)
  parse    Gemini video -> events_v2 (observed events with timestamps)
  feas     Gemini text -> feasibility per capability (strict, rule-gated)
  gen      Gemini text -> 0..2 targeted MCQs from usable events only (targets: action_purpose, knowledge_access)
  verify   independent fresh-context calls: blind answer from video, 2 shuffled text-only probes, claim audit
  filter   rules (existing filter_qa) + targeted checks + eval-set near-duplicate check

  python tools/synth_targeted.py screen
  python tools/synth_targeted.py run            # resumable; hard $ cap from config
  python tools/synth_targeted.py report

All candidates -> outputs/synth_targeted_v1/candidate_pool.jsonl with human_review_status=pending,
training_eligible=false. Nothing is written into any training pool.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import yaml  # noqa: E402

import teacher_diagnosis_v2 as TD  # noqa: E402  (Budget, GuardedTeacher, locked logging)
from rsi_mvp import modules as M  # noqa: E402
from rsi_mvp import schemas as S  # noqa: E402
from rsi_mvp.jsonio import read_json, read_jsonl, sha256_file, write_json  # noqa: E402
from rsi_mvp.media import probe  # noqa: E402
from rsi_mvp.parser_v2 import parse_events_v2  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, GeminiTeacher, now  # noqa: E402

append_jsonl = TD.append_jsonl
CFG_PATH = ROOT / "configs" / "synth_targeted_v1.yaml"
TARGETS = ["action_purpose", "knowledge_access"]


def load_cfg():
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    return cfg, ROOT / cfg["output_dir"]


# ------------------------------------------------------------------ screening (offline)
PURPOSE_PAT = re.compile(r"\[open\] <(\w+)> \((\d+)\)")


def structure_hints(seq: list) -> dict:
    """Annotation is only a hint to rank candidates. Counts open->put/grab chains on the same container."""
    s = [x for x in seq if x]
    chains = 0
    for i, a in enumerate(s):
        m = PURPOSE_PAT.match(a)
        if m and any(f"<{m.group(1)}> ({m.group(2)})" in b and b.startswith(("[putin]", "[grab]", "[putback]"))
                     or (b.startswith("[grab]") and j == i + 1) for j, b in enumerate(s[i + 1:i + 4], i + 1)):
            chains += 1
    return {"valid_actions": len(s), "nulls": len(seq) - len(s), "open_then_use_chains": chains,
            "rooms": len({re.findall(r"\[walk\] <(\w+)>", x)[0] for x in s if x.startswith("[walk]")})}


def cmd_screen(cfg, out):
    path = out / "candidates.json"
    if path.exists():
        print("candidates.json exists; reusing frozen candidate list")
        return read_json(path)
    ann = read_json(ROOT / cfg["paths"]["annotation"])
    vdir = Path(cfg["paths"]["videos"])
    bench = {os.path.basename(p) for p in glob.glob(cfg["exclude"]["muma_benchmark_videos_glob"])}
    ib = {os.path.basename(p).replace("_trimmed-out.mp4", "") for p in glob.glob(cfg["exclude"]["intentbench_videos_glob"])}
    prev = set(map(str, cfg["exclude"]["previously_used_or_unsuitable"]))
    rows, excluded = [], Counter()
    for vid, seq in ann.items():
        name = f"video_{vid}.mp4"
        p = vdir / name
        if not p.exists():
            excluded["missing_file"] += 1; continue
        if name in bench:
            excluded["name_collides_with_muma_benchmark"] += 1; continue
        if vid in ib:
            excluded["intentbench_id"] += 1; continue
        if vid in prev:
            excluded["previously_used_or_unsuitable"] += 1; continue
        h = structure_hints(seq)
        if h["valid_actions"] < cfg["screen"]["min_valid_actions"] or h["open_then_use_chains"] < 1:
            excluded["weak_structure_hint"] += 1; continue
        rows.append({"video_id": vid, "path": str(p), **h})
    # rank: more open->use chains and rooms, fewer nulls; tie-break by id for determinism
    rows.sort(key=lambda r: (-r["open_then_use_chains"], -r["rooms"], r["nulls"], int(r["video_id"])))
    keep = rows[: cfg["screen"]["queue_size"]]
    for r in keep:
        m = probe(r["path"])
        r.update(duration_s=m.duration_s, sha256=sha256_file(r["path"]))
    res = {"created_at": now(), "rule": "exclusions, then rank by annotation hints (open->use chains, rooms, "
           "nulls); hints never used as evidence", "excluded_counts": dict(excluded),
           "eligible": len(rows), "queue": keep, "training_eligible": False}
    out.mkdir(parents=True, exist_ok=True)
    write_json(path, res)
    print(json.dumps({k: res[k] for k in ("excluded_counts", "eligible")}, indent=1),
          [r["video_id"] for r in keep])
    return res


# ------------------------------------------------------------------ eval-set dedup
def eval_questions(cfg) -> list[str]:
    qs = [x["problem"] for x in read_json(cfg["exclude"]["intentbench_qa"])]
    mb = read_json(cfg["exclude"]["muma_benchmark_questions"])
    for v in (mb.values() if isinstance(mb, dict) else mb):
        for item in (v if isinstance(v, list) else [v]):
            if isinstance(item, dict):
                qs += [str(item.get(k)) for k in ("question", "q", "problem") if item.get(k)]
            elif isinstance(item, str):
                qs.append(item)
    return qs


def nearest_eval(q: str, pool: list[str]) -> tuple[float, str]:
    best = (0.0, "")
    ql = q.lower()
    for e in pool:
        if abs(len(e) - len(q)) > 0.6 * max(len(e), len(q)):
            continue
        r = SequenceMatcher(None, ql, e.lower()).ratio()
        if r > best[0]:
            best = (r, e)
    return round(best[0], 3), best[1][:200]


# ------------------------------------------------------------------ run
class SCtx(M.Ctx):
    def request(self, *a, **k):
        r = super().request(*a, **k)
        r._duration_s = self.duration_s if r.media else 0
        return r


def targeted_validator(schema, usable, allowed, max_qa, tol):
    base = S.qa_validator(schema, usable, allowed, max_qa, tol)

    def check(d):
        errs = base(d)
        if errs:
            return errs
        for i, q in enumerate(d["qa"]):
            dn = q["distractor_notes"]
            t, w = dn["true_but_non_answer"]["option"], dn["plausible_wrong"]["option"]
            if len({t, w, q["answer"]}) != 3:
                errs.append(f"qa[{i}]: answer, true_but_non_answer and plausible_wrong must be three different options")
            bad = [e for e in dn["true_but_non_answer"]["event_ids"] if e not in usable]
            if bad:
                errs.append(f"qa[{i}]: true_but_non_answer cites non-usable events {bad}")
            if q["target_capability"] == "action_purpose" and len(set(q["evidence_event_ids"])) < 2:
                errs.append(f"qa[{i}]: action_purpose needs the action and the later revealing action (>=2 events)")
        return errs
    return check


def allowed_targets(feas) -> list[str]:
    st = {a["capability"]: a["status"] for a in feas["assessments"]}
    allowed = []
    if st.get("event_sequence") == "supported" or st.get("object_state_tracking") == "supported":
        allowed.append("action_purpose")
    if st.get("information_visibility") == "supported":
        allowed.append("knowledge_access")
    return allowed


def generate(ctx, events, feas, allowed, cfg):
    usable = M.usable_events(events)
    system_t, user_t = M.load_prompt(ctx.prompt_dir, "qa_generator_targeted")
    max_qa = int(cfg["pipeline"]["max_qa_per_video"])
    schema = read_json(ROOT / "schemas" / "qa_targeted.schema.json")
    user = M.fill(user_t, video_id=ctx.video_id, duration_s=ctx.duration_s, allowed=", ".join(allowed),
                  people_json=json.dumps(events["people"], ensure_ascii=False, indent=1),
                  usable_events_json=json.dumps(list(usable.values()), ensure_ascii=False, indent=1),
                  feasibility_json=json.dumps(feas["assessments"], ensure_ascii=False, indent=1),
                  schema=json.dumps(schema, ensure_ascii=False, indent=1))
    v = targeted_validator(schema, usable, set(allowed), max_qa, float(cfg["pipeline"]["timestamp_tolerance_s"]))
    r = ctx.caller.call(ctx.request("qa_generator_targeted", "qa_generator", M.fill(system_t, max_qa=max_qa), user, []),
                        v, "targeted-v1")
    qa = []
    for i, q in enumerate(r.data["qa"]):
        q = dict(q, sample_id=f"synth_muma{ctx.video_id}_q{i + 1}", video_id=ctx.video_id, generation_model=r.model)
        qa.append(q)
    return {"cache_key": r.cache_key, "decision_note": r.data["decision_note"], "qa": qa, "raw_text": r.raw_text}


def extra_checks(q, ver, eval_pool, cfg):
    """Targeted checks on top of M.filter_qa. Return (reasons, info)."""
    reasons, info = [], {}
    tbn = q["distractor_notes"]["true_but_non_answer"]["option"]
    b = ver.get("blind", {})
    if "error" not in b and b.get("answer") == tbn:
        reasons.append("blind_chose_true_but_non_answer")
    tt = [t for t in ver.get("text_only", []) if "error" not in t]
    info["text_only_hits"] = f"{sum(t['mapped_answer'] == q['answer'] for t in tt)}/{len(tt)}"
    if tt and sum(t["mapped_answer"] == q["answer"] for t in tt) >= 1 and q["difficulty"] != "easy":
        info["text_only_partial_shortcut"] = True
    sim, near = nearest_eval(q["question"], eval_pool)
    info["eval_nearest_similarity"], info["eval_nearest_question"] = sim, near
    if sim >= cfg["filters"]["eval_dup_similarity"]:
        reasons.append(f"near_duplicate_of_eval_question:{sim}")
    if re.search(r"\b(think|thinks|believe|believes|feel|feels|wants|wanted|hopes|happy|angry|sad)\b",
                 q["question"] + " " + q["options"][q["answer"]], re.I):
        reasons.append("mentions_unobservable_mental_state")
    return reasons, info


def cmd_run(cfg, out):
    cands = read_json(out / "candidates.json")["queue"]
    lock = out / "RUN.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError:
        raise SystemExit("RUN.lock exists: another run is active")
    try:
        _run(cfg, out, cands)
    finally:
        lock.unlink(missing_ok=True)


def _run(cfg, out, cands):
    t = cfg["teacher"]
    env_name, key = TD.resolve_key(t)
    budget = TD.Budget(cfg, {"budget": cfg["budget"]}, out)
    inner = GeminiTeacher(base_url=os.environ[t["base_url_env"]], api_key=key, api_root=t["api_root"],
                          proxy=cfg["network"]["proxy"], timeout_s=float(t["timeout_s"]))
    teacher = TD.GuardedTeacher(inner, key, out / "raw_responses.jsonl", budget, cfg)
    caller = Caller(teacher, out / "cache", out / "errors.jsonl", out / "requests.jsonl",
                    max_attempts=int(t["max_attempts"]), backoff_s=float(t["backoff_s"]))
    ann = read_json(ROOT / cfg["paths"]["annotation"])
    eval_pool = eval_questions(cfg)
    progress = {r["video_id"]: r for r in read_jsonl(out / "videos.jsonl")}
    done_ids = {r["sample_id"] for r in read_jsonl(out / "candidate_pool.jsonl")}
    n_generated_videos = sum(1 for r in progress.values() if r.get("stage_reached") == "verified")
    print(f"resume: {len(progress)} videos processed, {n_generated_videos} reached generation")
    for c in cands:
        vid = c["video_id"]
        if vid in progress:
            continue
        if n_generated_videos >= cfg["pipeline"]["max_generation_videos"]:
            break
        row = {"video_id": vid, "time": now(), "sha256": c["sha256"], "duration_s": c["duration_s"]}
        vdir = out / "videos" / vid
        ctx = SCtx(cfg, ROOT, caller, vid, Path(c["path"]), c["duration_s"], ann[vid], vdir, None)
        try:
            events = parse_events_v2(ctx)
            write_json(vdir / "events.json", events)
            usable = M.usable_events(events)
            row.update(events=len(events["events"]), usable_events=len(usable), people=len(events["people"]))
            if len(usable) < 2:
                row.update(stage_reached="parsed", skip_reason="fewer than 2 usable observed events")
                raise StopIteration
            feas = M.assess_feasibility(ctx, events)
            write_json(vdir / "feasibility.json", feas)
            row["feasibility"] = {a["capability"]: a["status"] for a in feas["assessments"]}
            allowed = allowed_targets(feas)
            row["allowed_targets"] = allowed
            if not allowed:
                row.update(stage_reached="feasibility", skip_reason="no target capability supported by evidence")
                raise StopIteration
            gen = generate(ctx, events, feas, allowed, cfg)
            write_json(vdir / "qa_generated.json", gen)
            row.update(qa_generated=len(gen["qa"]), generator_note=gen["decision_note"])
            n_generated_videos += 1
            for q in gen["qa"]:
                if q["sample_id"] in done_ids:
                    continue
                q["evidence_frames"] = M.export_evidence_frames(ctx, q, events)
                ver = M.verify_qa(ctx, q)
                ok, reasons = M.filter_qa(q, ver, cfg, [r for r in read_jsonl(out / "candidate_pool.jsonl")
                                                         if r["qa_status"] == "auto_pass"])
                extra, info = extra_checks(q, ver, eval_pool, cfg)
                reasons += extra
                status = "auto_pass" if not reasons else "auto_reject"
                append_jsonl(out / "candidate_pool.jsonl", {
                    **q, "verification": ver, "filter_reasons": reasons, "checks": info, "qa_status": status,
                    "human_review_status": "pending", "training_eligible": False, "final_training_ready": False,
                    "derived_from": {"diagnosis": "teacher_hypothesis (unreviewed)",
                                     "target_rationale": cfg["targets"][q["target_capability"]]["rationale"],
                                     "linked_bad_cases_file": "outputs/synth_targeted_v1/targets.json"},
                    "provenance": {"video_file": f"video_{vid}.mp4", "video_sha256": c["sha256"],
                                   "source": "MuMA-ToM training_set (D:/dataset/MuMA-ToM/training_set)",
                                   "events_cache_key": events["cache_key"], "feasibility_cache_key": feas["cache_key"],
                                   "generator_cache_key": gen["cache_key"], "time": now()}})
                print(f"  {q['sample_id']} [{q['target_capability']}] -> {status} {reasons}", flush=True)
            row["stage_reached"] = "verified"
        except StopIteration:
            pass
        except CallFailed as e:
            row.update(stage_reached="failed", failure_kind=e.kind, error=str(e)[:500])
            if e.kind == "budget":
                append_jsonl(out / "videos.jsonl", row)
                print("BUDGET STOP", budget.snapshot())
                return
        append_jsonl(out / "videos.jsonl", row)
        print(f"video {vid}: {row.get('stage_reached')} {row.get('skip_reason', '')} "
              f"allowed={row.get('allowed_targets')} qa={row.get('qa_generated', 0)} "
              f"spent=${budget.snapshot()['est_cost_usd_unverified']}", flush=True)
    print("budget:", budget.snapshot())


def cmd_report(cfg, out):
    vids = read_jsonl(out / "videos.jsonl")
    pool = read_jsonl(out / "candidate_pool.jsonl")
    p = cfg["pricing_unverified"]
    u = Counter()
    for r in read_jsonl(out / "requests.jsonl"):
        for k in ("input_tokens", "output_tokens", "thinking_tokens"):
            u[k] += (r.get("usage") or {}).get(k) or 0
        u["calls"] += 1
        u[f"calls.{r['task']}"] += 1
    dropped = sum(1 for r in read_jsonl(out / "errors.jsonl") if r.get("kind") in ("connection", "timeout"))
    cost = u["input_tokens"] / 1e6 * p["price_in_per_m"] + (u["output_tokens"] + u["thinking_tokens"]) / 1e6 * p["price_out_per_m"]
    rc = Counter(re.sub(r":.*", "", x) for q in pool for x in q["filter_reasons"])
    rep = {"time": now(), "videos_processed": len(vids),
           "videos_by_stage": dict(Counter(v.get("stage_reached") for v in vids)),
           "skip_reasons": dict(Counter(v.get("skip_reason") for v in vids if v.get("skip_reason"))),
           "qa_generated": len(pool), "auto_pass": sum(q["qa_status"] == "auto_pass" for q in pool),
           "auto_reject": sum(q["qa_status"] == "auto_reject" for q in pool),
           "by_target": {t: dict(Counter(q["qa_status"] for q in pool if q["target_capability"] == t)) for t in TARGETS},
           "reject_reasons": dict(rc), "usage": dict(u), "dropped_attempts": dropped,
           "est_cost_usd_unverified": round(cost, 4), "budget_cap_usd": cfg["budget"]["max_cost_usd"],
           "pool_flags": {"human_review_status": dict(Counter(q["human_review_status"] for q in pool)),
                          "training_eligible": dict(Counter(str(q["training_eligible"]) for q in pool))}}
    write_json(out / "report.json", rep)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "run", "report"])
    a = ap.parse_args()
    cfg, out = load_cfg()
    {"screen": cmd_screen, "run": cmd_run, "report": cmd_report}[a.cmd](cfg, out)


if __name__ == "__main__":
    main()

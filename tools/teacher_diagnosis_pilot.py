"""IntentBench bad-case Teacher Diagnosis Pilot.

Subcommands (all outputs under the configured output_dir; history is never overwritten):
  sample        stratified, seeded sample of N cases -> sample_manifest.json (refuses to overwrite)
  connectivity  1 text-only call, then 1 full-MP4 call; results -> connectivity/
  run           diagnose sampled cases (--limit / --case-ids), resumable, cached, budget-capped
  stats         recompute usage/cost from requests.jsonl

Safety: the API key is read from an env var and never printed or written; input records are read-only;
Teacher output is stored as a hypothesis (teacher_status=teacher_hypothesis, human_review=pending) and is
never written back as 'confirmed'. All cases keep evaluation_only=true / training_eligible=false.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, sha256_file, write_json  # noqa: E402
from rsi_mvp.media import probe  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.schemas import schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, GeminiTeacher, Media, Request, TeacherError, now  # noqa: E402

BANDS = {"low": (0, 0.5), "medium": (0.4, 0.8), "high": (0.7, 1.0)}
PROMPT_NAME, SCHEMA_NAME, SCHEMA_VERSION = "teacher_diagnosis", "teacher_diagnosis", "teacher-diagnosis-v1"


# ---------------------------------------------------------------- config / key
def load_cfg(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def resolve_key(t: dict) -> tuple[str, str]:
    for name in (t["api_key_env"], t.get("api_key_env_fallback")):
        if name and os.environ.get(name):
            return name, os.environ[name]
    raise SystemExit(f"no API key: set env var {t['api_key_env']} (fallback {t.get('api_key_env_fallback')})")


class RedactingTeacher:
    """Wraps GeminiTeacher so no error text that reaches logs can contain the key."""
    name = "gemini"

    def __init__(self, inner: GeminiTeacher, secret: str, raw_log: Path | None = None):
        self.inner, self._secret, self.raw_log = inner, secret, raw_log

    def complete(self, req):
        try:
            resp = self.inner.complete(req)
            if self.raw_log:  # every raw response, including ones later rejected by validation
                append_jsonl(self.raw_log, {"time": now(), "task": req.task, "item_id": req.item_id,
                                            "model": resp.model, "finish_reason": resp.finish_reason,
                                            "usage": resp.usage, "raw_text": resp.text})
            return resp
        except TeacherError as e:
            msg = str(e).replace(self._secret, "***") if self._secret else str(e)
            raise TeacherError(msg, e.retryable, e.kind, e.status) from None


def make_teacher(cfg: dict, raw_log: Path | None = None) -> tuple[RedactingTeacher, str]:
    t = cfg["teacher"]
    env_name, key = resolve_key(t)
    base = os.environ.get(t["base_url_env"], "")
    if not base:
        raise SystemExit(f"env var {t['base_url_env']} is empty")
    inner = GeminiTeacher(base_url=base, api_key=key, api_root=t.get("api_root", "/v1beta"),
                          proxy=(cfg.get("network") or {}).get("proxy"), timeout_s=float(t.get("timeout_s", 300)))
    return RedactingTeacher(inner, key, raw_log), env_name


# ---------------------------------------------------------------- usage / budget
def usage_totals(request_log: Path, cfg: dict) -> dict:
    rows = read_jsonl(request_log) if request_log.exists() else []
    tot = {"api_calls_logged": len(rows), "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}
    for r in rows:
        u = r.get("usage") or {}
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
            tot[k] += u.get(k) or 0
    p = cfg["pricing_unverified"]
    tot["est_cost_usd_unverified"] = round(tot["input_tokens"] / 1e6 * p["price_in_per_m"]
                                           + (tot["output_tokens"] + tot["thinking_tokens"]) / 1e6 * p["price_out_per_m"], 4)
    return tot


class Budget:
    """Caps per invocation (api calls) and cumulative across invocations (tokens, cost)."""

    def __init__(self, cfg: dict, logs: list[Path]):
        self.cfg, self.logs, self.b = cfg, logs, cfg["budget"]

    def spent(self) -> dict:
        agg = Counter()
        for lp in self.logs:
            for k, v in usage_totals(lp, self.cfg).items():
                agg[k] += v
        return dict(agg)

    def check(self, est_tokens: int) -> str | None:
        s = self.spent()
        if s.get("total_tokens", 0) + est_tokens > self.b["max_total_tokens"]:
            return f"token budget: spent {s.get('total_tokens', 0)} + est {est_tokens} > {self.b['max_total_tokens']}"
        p = self.cfg["pricing_unverified"]
        est_cost = est_tokens / 1e6 * max(p["price_in_per_m"], p["price_out_per_m"] / 4)
        if s.get("est_cost_usd_unverified", 0) + est_cost > self.b["max_cost_usd"]:
            return f"cost budget: spent ${s.get('est_cost_usd_unverified', 0)} + est ${est_cost:.3f} > ${self.b['max_cost_usd']}"
        return None


# ---------------------------------------------------------------- media
def prepare_video(src: str, out_dir: Path, limit_mb: float) -> dict:
    """Return the media file to send. Oversized files get a 480p copy that keeps the audio track."""
    size = os.path.getsize(src)
    info = {"original_path": src, "original_sha256": sha256_file(src), "original_bytes": size,
            "sent_path": src, "derived": False}
    if size <= limit_mb * 1e6:
        return info
    dst = out_dir / "media_cache" / (Path(src).stem + "_480p.mp4")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", "scale=-2:480", "-c:v", "libx264",
                        "-crf", "28", "-preset", "veryfast", "-c:a", "aac", "-b:a", "96k", str(tmp)], check=True)
        os.replace(tmp, dst)
    info.update(sent_path=str(dst), derived=True, sent_sha256=sha256_file(dst), sent_bytes=os.path.getsize(dst),
                transform="ffmpeg scale=-2:480 libx264 crf28, aac 96k")
    return info


# ---------------------------------------------------------------- sampling
def allocate(counts: dict[str, int], n: int, min_each: int) -> dict[str, int]:
    alloc = {k: min(min_each, v) for k, v in counts.items()}
    rest = n - sum(alloc.values())
    pool = {k: v - alloc[k] for k, v in counts.items()}
    tot = sum(pool.values())
    quotas = {k: rest * v / tot for k, v in pool.items()}
    for k in quotas:
        alloc[k] += math.floor(quotas[k])
    left = n - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - math.floor(quotas[k])), k))[:left]:
        alloc[k] += 1
    return alloc


def cmd_sample(cfg: dict, out: Path) -> None:
    man_path = out / "sample_manifest.json"
    if man_path.exists():
        raise SystemExit(f"{man_path} exists; refusing to overwrite (use a new output_dir)")
    s = cfg["sampling"]
    in_path = ROOT / cfg["input_records"]
    recs = read_jsonl(in_path)
    valid = [r for r in recs if r["source_record"]["status"] == "wrong" and r["video"]["exists"]
             and r["video"]["manifest_hash_match"] and r["evaluation_only"] and not r["training_eligible"]]
    by = defaultdict(list)
    for r in valid:
        by[r["source_record"][s["strata_field"]]].append(r)
    alloc = allocate({k: len(v) for k, v in by.items()}, s["n"], s["min_per_stratum"])
    rng = random.Random(s["seed"])
    picked, used_videos = [], set()
    # small strata first so their few cases are not blocked by the one-case-per-video rule
    for k in sorted(by, key=lambda k: (len(by[k]), k)):
        cands = sorted(by[k], key=lambda r: r["case_id"])
        rng.shuffle(cands)
        got = 0
        for r in cands:
            if got == alloc[k]:
                break
            v = r["source_record"]["video_id"]
            if s["one_case_per_video"] and v in used_videos:
                continue
            used_videos.add(v)
            got += 1
            picked.append((k, r))
        if got < alloc[k]:
            raise SystemExit(f"stratum {k}: only {got}/{alloc[k]} cases with unused videos")
    order = list(range(len(picked)))
    rng.shuffle(order)  # run order; smoke = first case of each of the 3 largest strata in this order
    big3 = sorted(by, key=lambda k: -len(by[k]))[:s["smoke_n"]]
    smoke = []
    for i in order:
        k, r = picked[i]
        if k in big3 and k not in [x[0] for x in smoke]:
            smoke.append((k, r["case_id"]))
    cases = []
    for rank, i in enumerate(order):
        k, r = picked[i]
        sr = r["source_record"]
        cases.append({"run_order": rank, "case_id": r["case_id"], "question_id": sr["question_id"],
                      "video_id": sr["video_id"], "stratum": k, "source": sr["source"],
                      "video_path": r["video"]["path"], "video_sha256": r["video"]["sha256"],
                      "video_bytes": os.path.getsize(r["video"]["path"]),
                      "source_line": r["provenance"]["line"], "smoke": r["case_id"] in [x[1] for x in smoke]})
    man = {"schema_version": "pilot-sample-v1", "created_at": now(), "seed": s["seed"], "n": s["n"],
           "method": ("proportional allocation by source_record.%s with min %d per stratum (largest remainder); "
                      "within stratum: sort by case_id, random.Random(seed).shuffle, take in order skipping videos "
                      "already used (one case per video); strata processed smallest first" %
                      (s["strata_field"], s["min_per_stratum"])),
           "population": {"file": str(in_path), "sha256": sha256_file(in_path), "records": len(recs),
                          "valid": len(valid), "validity_rule": "status=wrong, video exists, manifest hash match, "
                                                                "evaluation_only, not training_eligible",
                          "upstream_source": recs[0]["provenance"]["source_file"],
                          "upstream_sha256": recs[0]["provenance"]["source_sha256"]},
           "strata_population": {k: len(v) for k, v in sorted(by.items())},
           "allocation": dict(sorted(alloc.items())),
           "smoke_case_ids": [c for _, c in smoke],
           "evaluation_only": True, "training_eligible": False, "cases": cases}
    out.mkdir(parents=True, exist_ok=True)
    write_json(man_path, man)
    print(json.dumps({k: man[k] for k in ("seed", "allocation", "smoke_case_ids")}, indent=1))


# ---------------------------------------------------------------- connectivity
def cmd_connectivity(cfg: dict, out: Path, video_case: str | None) -> None:
    man = read_json(out / "sample_manifest.json")
    cdir = out / "connectivity"
    teacher, env_name = make_teacher(cfg)
    caller = Caller(teacher, cdir / "cache", cdir / "errors.jsonl", cdir / "requests.jsonl",
                    max_attempts=1, backoff_s=0, use_cache=False, max_api_calls=2)
    model = cfg["teacher"]["model"]
    ok_schema = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
    res = {"time": now(), "key_env_var": env_name, "model": model}
    try:
        r = caller.call(Request("connectivity_text", "ping", model, "Reply with JSON only.",
                                'Return exactly {"ok": true}', temperature=0.0, max_output_tokens=256),
                        lambda d: schema_errors(ok_schema, d), "conn-v1")
        res["text"] = {"ok": True, "model_version": r.model, "usage": r.usage, "raw_text": r.raw_text}
    except CallFailed as e:
        res["text"] = {"ok": False, "kind": e.kind, "error": str(e)}
        write_json(cdir / f"connectivity_{now().replace(':', '')}.json", res)
        raise SystemExit(json.dumps(res, indent=1))
    case = next(c for c in man["cases"] if c["case_id"] == (video_case or man["smoke_case_ids"][0]))
    vinfo = prepare_video(case["video_path"], out, cfg["media"]["inline_limit_mb"])
    dur = probe(case["video_path"]).duration_s
    vschema = {"type": "object", "required": ["duration_estimate_s", "audio_heard", "first_speech_s", "summary"],
               "properties": {"duration_estimate_s": {"type": "number"}, "audio_heard": {"type": "boolean"},
                              "first_speech_s": {"type": ["number", "null"]}, "summary": {"type": "string"}}}
    try:
        r = caller.call(Request("connectivity_video", case["case_id"], model, "Reply with JSON only.",
                                "Watch and listen to the attached video. Return JSON with keys: duration_estimate_s "
                                "(number), audio_heard (bool: did you receive an audio track with speech or sound), "
                                "first_speech_s (number or null), summary (one sentence).",
                                media=[Media("video", vinfo["sent_path"], "video/mp4")], temperature=0.0,
                                max_output_tokens=2048),
                        lambda d: schema_errors(vschema, d), "conn-v1")
        res["video"] = {"ok": True, "case_id": case["case_id"], "media": vinfo, "true_duration_s": dur,
                        "model_version": r.model, "usage": r.usage, "response": r.data}
    except CallFailed as e:
        res["video"] = {"ok": False, "case_id": case["case_id"], "kind": e.kind, "error": str(e)}
    write_json(cdir / f"connectivity_{now().replace(':', '')}.json", res)
    print(json.dumps(res, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- diagnosis
def make_validator(schema: dict, duration: float, n_opts: int):
    tol = 1.0
    letters = "ABCDEFGHIJ"[:n_opts]

    def check(d) -> list[str]:
        errs = schema_errors(schema, d)
        if errs:
            return errs
        spans = [("question_moment", d["question_moment"]["start_s"], d["question_moment"]["end_s"])]
        spans += [(f"evidence[{i}]", e["start_s"], e["end_s"]) for i, e in enumerate(d["evidence"])]
        spans += [(f"human_verification_items[{i}]", h["start_s"], h["end_s"])
                  for i, h in enumerate(d["human_verification_items"]) if h["start_s"] is not None]
        for name, a, b in spans:
            if b is None:
                continue
            if not (0 <= a <= b <= duration + tol):
                errs.append(f"{name}: need 0<=start<=end<=duration ({duration}s), got {a}-{b}")
        ta = d["teacher_answer"].strip().rstrip(".").upper()
        if ta not in set(letters) | {"UNCERTAIN"}:
            errs.append(f"teacher_answer must be one of {letters} or 'uncertain'")
        if d["primary_category"] in d["secondary_categories"]:
            errs.append("primary_category repeated in secondary_categories")
        return errs
    return check


def cmd_run(cfg: dict, out: Path, limit: int | None, case_ids: list[str] | None, smoke: bool) -> None:
    man = read_json(out / "sample_manifest.json")
    recs = {r["case_id"]: r for r in read_jsonl(ROOT / cfg["input_records"])}
    results_path = out / "diagnoses.jsonl"
    done = {r["case_id"] for r in read_jsonl(results_path)} if results_path.exists() else set()
    if smoke:
        todo = [c for c in man["cases"] if c["case_id"] in man["smoke_case_ids"]]
    elif case_ids:
        todo = [c for c in man["cases"] if c["case_id"] in set(case_ids)]
    else:
        todo = list(man["cases"])
    todo = [c for c in todo if c["case_id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"already done: {len(done)}; to run now: {len(todo)}")
    if not todo:
        return
    teacher, env_name = make_teacher(cfg, out / "raw_responses.jsonl")
    t = cfg["teacher"]
    caller = Caller(teacher, out / "cache", out / "errors.jsonl", out / "requests.jsonl",
                    max_attempts=int(t["max_attempts"]), backoff_s=float(t["backoff_s"]),
                    max_api_calls=int(cfg["budget"]["max_api_calls"]))
    budget = Budget(cfg, [out / "requests.jsonl", out / "connectivity" / "requests.jsonl"])
    system, user_t = load_prompt(ROOT / "prompts", PROMPT_NAME)
    schema = json.loads((ROOT / "schemas" / f"{SCHEMA_NAME}.schema.json").read_text(encoding="utf-8"))
    schema_text = json.dumps(schema, ensure_ascii=False, indent=1)
    run_id = now().replace(":", "")
    for c in todo:
        rec = recs[c["case_id"]]
        sr = rec["source_record"]
        assert rec["video"]["sha256"] == c["video_sha256"], "video hash drift vs sample manifest"
        dur = probe(c["video_path"]).duration_s
        est = int(dur * cfg["budget"]["est_tokens_per_video_s"]) + 3000 + 12000
        stop = budget.check(est)
        if stop:
            print(f"BUDGET STOP before {c['case_id']}: {stop}")
            append_jsonl(out / "progress.jsonl", {"time": now(), "run_id": run_id, "case_id": c["case_id"],
                                                  "event": "budget_stop", "reason": stop})
            break
        vinfo = prepare_video(c["video_path"], out, cfg["media"]["inline_limit_mb"])
        user = fill(user_t, case_id=c["case_id"], video_id=sr["video_id"], duration_s=dur,
                    question_type=sr["question_type"], question=sr["question"],
                    options="\n".join(sr["options"]), ground_truth=sr["ground_truth"], prediction=sr["prediction"],
                    raw_output=json.dumps(sr["raw_output"], ensure_ascii=False), schema=schema_text)
        req = Request("teacher_diagnosis", c["case_id"], t["model"], system, user,
                      media=[Media("video", vinfo["sent_path"], "video/mp4")],
                      temperature=float(t["temperature"]), max_output_tokens=int(t["max_output_tokens"]))
        base = {"schema_version": "pilot-diagnosis-v1", "run_id": run_id, "time": now(), "case_id": c["case_id"],
                "question_id": sr["question_id"], "video_id": sr["video_id"], "stratum": c["stratum"],
                "evaluation_only": True, "training_eligible": False,
                "student": {"prediction": sr["prediction"], "raw_output": sr["raw_output"]},
                "ground_truth": sr["ground_truth"], "question": sr["question"], "options": sr["options"],
                "media": vinfo, "duration_s": dur, "key_env_var": env_name}
        try:
            r = caller.call(req, make_validator(schema, dur, len(sr["options"])), SCHEMA_VERSION)
        except CallFailed as e:
            append_jsonl(out / "progress.jsonl", {"time": now(), "run_id": run_id, "case_id": c["case_id"],
                                                  "event": "failed", "kind": e.kind, "attempts": e.attempts,
                                                  "error": str(e)[:1000]})
            print(f"FAILED {c['case_id']}: {e.kind}: {str(e)[:300]}")
            if e.kind == "budget":
                break
            continue
        d = r.data
        row = {**base, "teacher_status": "teacher_hypothesis", "human_review_status": "pending",
               "confirmed": False, "model_version": r.model, "cache_key": r.cache_key, "cached": r.cached,
               "attempts": r.attempts, "usage": r.usage,
               "diagnosis": d, "teacher_raw_output": r.raw_text,
               "flags": {"teacher_agrees_with_gt": d["teacher_answer"].strip().rstrip(".").upper() == sr["ground_truth"],
                         "teacher_agrees_with_student": d["teacher_answer"].strip().rstrip(".").upper() == sr["prediction"],
                         "gt_questioned": d["gt_assessment"] != "supported",
                         # bands were never stated in the prompt, so a mismatch is flagged, not rejected
                         "confidence_score_band_mismatch": not (BANDS[d["confidence"]][0] <= d["confidence_score"]
                                                                <= BANDS[d["confidence"]][1])}}
        append_jsonl(results_path, row)
        append_jsonl(out / "progress.jsonl", {"time": now(), "run_id": run_id, "case_id": c["case_id"],
                                              "event": "done", "cached": r.cached, "usage": r.usage})
        print(f"OK {c['case_id']}: {d['primary_category']} ({d['confidence']}) teacher={d['teacher_answer']} "
              f"gt={sr['ground_truth']} student={sr['prediction']} cached={r.cached}")
    write_stats(cfg, out, caller.stats)


def write_stats(cfg: dict, out: Path, session: dict | None = None) -> None:
    diag = read_jsonl(out / "diagnoses.jsonl") if (out / "diagnoses.jsonl").exists() else []
    st = {"time": now(), "diagnosed_cases": len(diag),
          "diagnosis_calls": usage_totals(out / "requests.jsonl", cfg),
          "connectivity_calls": usage_totals(out / "connectivity" / "requests.jsonl", cfg),
          "per_case": [{"case_id": d["case_id"], "usage": d["usage"], "cached": d["cached"]} for d in diag],
          "errors_logged": len(read_jsonl(out / "errors.jsonl")) if (out / "errors.jsonl").exists() else 0,
          "last_session": session, "pricing_note": "cost uses unverified list prices from config; "
                                                   "thinking tokens counted as output"}
    write_json(out / "usage_stats.json", st)
    print(json.dumps({k: st[k] for k in ("diagnosed_cases", "diagnosis_calls", "connectivity_calls", "errors_logged")},
                     indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "connectivity", "run", "stats"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "teacher_diagnosis_pilot.yaml"))
    ap.add_argument("--smoke", action="store_true", help="run only the smoke cases from the manifest")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--case-ids", nargs="*")
    ap.add_argument("--video-case")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    out = ROOT / cfg["output_dir"]
    if a.cmd == "sample":
        cmd_sample(cfg, out)
    elif a.cmd == "connectivity":
        cmd_connectivity(cfg, out, a.video_case)
    elif a.cmd == "run":
        cmd_run(cfg, out, a.limit, a.case_ids, a.smoke)
    else:
        write_stats(cfg, out)


if __name__ == "__main__":
    main()

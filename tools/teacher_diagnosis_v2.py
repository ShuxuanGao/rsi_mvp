"""Two-stage Teacher Diagnosis protocol (v2): blind answer first, attribution second.

Stages per case (each is resumable; finished case_ids are skipped):
  blind      video + question + options only (no GT, no Student answer) -> blind_answers.jsonl (frozen)
  textonly   question + options only, no video                          -> text_only.jsonl   (format-leak probe)
  attribute  frozen blind evidence + GT + Student, no video             -> attributions.jsonl (hypothesis)
Offline:
  compare    blind / text-only vs GT and Student (and V1 for the pilot) -> comparison.json
  report     final statistics                                          -> report.json / report.md

Usage:
  python tools/teacher_diagnosis_v2.py --run pilot_v2 prepare|blind|textonly|attribute|compare|report|estimate
  python tools/teacher_diagnosis_v2.py --run full all        # prepare -> blind -> textonly -> attribute -> compare -> report

Safety: API key from env only (never logged; errors redacted). Input records are read-only. Every output row keeps
evaluation_only=true / training_eligible=false. Attribution rows are teacher_hypothesis / human_review pending /
confirmed=false. A hard cost/token/call cap is enforced before every API attempt (including retries).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

import rsi_mvp.teacher as T  # noqa: E402
from rsi_mvp import jsonio  # noqa: E402
from rsi_mvp.jsonio import read_json, read_jsonl, sha256_file, write_json  # noqa: E402
from rsi_mvp.media import probe  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.schemas import schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, GeminiTeacher, Media, Request, TeacherError, now  # noqa: E402

PROTOCOL = "teacher-diagnosis-v2"
LETTERS = "ABCDEFGHIJ"

# ------------------------------------------------------------ thread-safe logging
_LOG_LOCK = threading.Lock()
_orig_append = jsonio.append_jsonl


def _locked_append(path, row):
    with _LOG_LOCK:
        _orig_append(path, row)


T.append_jsonl = _locked_append       # Caller logs through this name
append_jsonl = _locked_append


# ------------------------------------------------------------ config
def load_cfg(path: str, run: str) -> tuple[dict, dict, Path]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rc = cfg["runs"][run]
    return cfg, rc, ROOT / rc["output_dir"]


def resolve_key(t: dict) -> tuple[str, str]:
    for name in (t["api_key_env"], t.get("api_key_env_fallback")):
        if name and os.environ.get(name):
            return name, os.environ[name]
    raise SystemExit(f"no API key in env {t['api_key_env']} / {t.get('api_key_env_fallback')}")


# ------------------------------------------------------------ budget (hard cap, across resumes)
class BudgetExceeded(TeacherError):
    def __init__(self, msg):
        super().__init__(msg, retryable=False, kind="budget")


class Budget:
    def __init__(self, cfg: dict, rc: dict, out: Path):
        self.p, self.e, self.cap = cfg["pricing_unverified"], cfg["estimate"], rc["budget"]
        self.lock = threading.Lock()
        self.calls = self.tokens = 0
        self.cost = 0.0
        self.reserved_cost = self.reserved_tokens = 0.0
        for r in read_jsonl(out / "requests.jsonl"):           # actual usage of previous invocations
            self._add_usage(r.get("usage") or {})
        for r in read_jsonl(out / "errors.jsonl"):             # dropped attempts: may be billed, count conservatively
            if r.get("kind") in ("connection", "timeout"):
                self.calls += 1
                self.cost += self.e["failed_attempt_charge"] * self._cost(7000, self.e["out_tokens_video_call"])

    def _cost(self, tin, tout):
        return tin / 1e6 * self.p["price_in_per_m"] + tout / 1e6 * self.p["price_out_per_m"]

    def _add_usage(self, u: dict):
        self.calls += 1
        tin, tout = u.get("input_tokens") or 0, (u.get("output_tokens") or 0) + (u.get("thinking_tokens") or 0)
        self.tokens += tin + tout
        self.cost += self._cost(tin, tout)

    def reserve(self, est_in: int, est_out: int) -> tuple[float, int]:
        c, t = self._cost(est_in, est_out), est_in + est_out
        with self.lock:
            if self.calls + 1 > self.cap["max_api_calls"]:
                raise BudgetExceeded(f"api call cap {self.cap['max_api_calls']} reached")
            if self.tokens + self.reserved_tokens + t > self.cap["max_total_tokens"]:
                raise BudgetExceeded(f"token cap {self.cap['max_total_tokens']} reached (spent {self.tokens})")
            if self.cost + self.reserved_cost + c > self.cap["max_cost_usd"]:
                raise BudgetExceeded(f"cost cap ${self.cap['max_cost_usd']} reached (spent ${self.cost:.3f})")
            self.calls += 1
            self.reserved_cost += c
            self.reserved_tokens += t
        return c, t

    def settle(self, reserved: tuple[float, int], usage: dict | None, dropped: bool = False):
        with self.lock:
            self.reserved_cost -= reserved[0]
            self.reserved_tokens -= reserved[1]
            self.calls -= 1   # _add_usage / dropped path re-adds it
            if usage is not None:
                self._add_usage(usage)
            else:
                self.calls += 1
                if dropped:
                    self.cost += self.e["failed_attempt_charge"] * reserved[0]

    def snapshot(self) -> dict:
        with self.lock:
            return {"api_calls": self.calls, "tokens": self.tokens, "est_cost_usd_unverified": round(self.cost, 4),
                    "caps": self.cap}


class GuardedTeacher:
    """Redacts the key from errors, logs every raw response, and enforces the budget per attempt."""
    name = "gemini"

    def __init__(self, inner: GeminiTeacher, secret: str, raw_log: Path, budget: Budget, cfg: dict):
        self.inner, self._secret, self.raw_log, self.budget, self.e = inner, secret, raw_log, budget, cfg["estimate"]

    def complete(self, req: Request):
        dur = getattr(req, "_duration_s", 0) or 0
        est_in = int(dur * self.e["video_tokens_per_s"]) + len(req.system + req.user) // 3
        est_out = self.e["out_tokens_video_call"] if req.media else self.e["out_tokens_text_call"]
        res = self.budget.reserve(est_in, est_out)
        try:
            resp = self.inner.complete(req)
        except TeacherError as e:
            self.budget.settle(res, None, dropped=e.kind in ("connection", "timeout"))
            msg = str(e).replace(self._secret, "***")
            raise TeacherError(msg, e.retryable, e.kind, e.status) from None
        except Exception:
            self.budget.settle(res, None, dropped=True)
            raise
        self.budget.settle(res, resp.usage)
        append_jsonl(self.raw_log, {"time": now(), "task": req.task, "item_id": req.item_id, "model": resp.model,
                                    "finish_reason": resp.finish_reason, "usage": resp.usage, "raw_text": resp.text})
        return resp


# ------------------------------------------------------------ media
_MEDIA_LOCKS: dict[str, threading.Lock] = {}
_MEDIA_LOCKS_GUARD = threading.Lock()


def prepare_video(src: str, media_dir: Path, limit_mb: float) -> dict:
    size = os.path.getsize(src)
    info = {"original_path": src, "original_bytes": size, "sent_path": src, "derived": False}
    if size <= limit_mb * 1e6:
        return info
    dst = media_dir / (Path(src).stem + "_480p.mp4")
    with _MEDIA_LOCKS_GUARD:
        lock = _MEDIA_LOCKS.setdefault(str(dst), threading.Lock())
    with lock:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + f".tmp{threading.get_ident()}.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", "scale=-2:480", "-c:v", "libx264",
                            "-crf", "28", "-preset", "veryfast", "-c:a", "aac", "-b:a", "96k", str(tmp)], check=True)
            os.replace(tmp, dst)
    info.update(sent_path=str(dst), derived=True, sent_bytes=os.path.getsize(dst),
                transform="ffmpeg scale=-2:480 libx264 crf28, aac 96k")
    return info


# ------------------------------------------------------------ manifest
def cmd_prepare(cfg, rc, out):
    path = out / "manifest.json"
    if path.exists():
        print(f"manifest exists ({len(read_json(path)['cases'])} cases); reusing, not rebuilding")
        return
    in_path = ROOT / cfg["input_records"]
    recs = read_jsonl(in_path)
    valid = {r["case_id"]: r for r in recs if r["source_record"]["status"] == "wrong" and r["video"]["exists"]
             and r["video"]["manifest_hash_match"] and r["evaluation_only"] and not r["training_eligible"]}
    if rc["manifest_from"] == "all_valid":
        ids, src = sorted(valid), "all valid records"
    else:
        m = read_json(ROOT / rc["manifest_from"])
        ids, src = [c["case_id"] for c in m["cases"]], f"{rc['manifest_from']} (seed {m['seed']})"
    seen, cases, dups = set(), [], []
    for cid in ids:
        r = valid[cid]
        sr = r["source_record"]
        key = jsonio.stable_hash(r["video"]["sha256"], sr["question"], sr["options"])
        if key in seen:
            dups.append(cid)
            continue
        seen.add(key)
        cases.append({"case_id": cid, "question_id": sr["question_id"], "video_id": sr["video_id"],
                      "question_type": sr["question_type"], "video_path": r["video"]["path"],
                      "video_sha256": r["video"]["sha256"], "content_key": key, "source_line": r["provenance"]["line"]})
    out.mkdir(parents=True, exist_ok=True)
    write_json(path, {"protocol": PROTOCOL, "created_at": now(), "case_source": src,
                      "input_file": str(in_path), "input_sha256": sha256_file(in_path),
                      "n_input": len(recs), "n_valid": len(valid), "n_cases": len(cases), "duplicates_dropped": dups,
                      "evaluation_only": True, "training_eligible": False, "cases": cases})
    print(f"manifest: {len(cases)} cases ({len(dups)} duplicates dropped) from {src}")


# ------------------------------------------------------------ validators
def _span_errs(spans, dur, tol=1.0):
    return [f"{n}: need 0<=start<=end<=duration ({dur}s), got {a}-{b}" for n, a, b in spans
            if b is not None and not (0 <= a <= b <= dur + tol)]


def blind_validator(schema, dur, n_opts):
    letters = set(LETTERS[:n_opts])

    def check(d):
        errs = schema_errors(schema, d)
        if errs:
            return errs
        spans = [("question_moment", d["question_moment"]["start_s"], d["question_moment"]["end_s"])]
        spans += [(f"evidence[{i}]", e["start_s"], e["end_s"]) for i, e in enumerate(d["evidence"])]
        errs += _span_errs(spans, dur)
        if norm(d["answer"]) not in letters | {"NONE", "MULTIPLE"}:
            errs.append(f"answer must be one of {sorted(letters)}, 'none' or 'multiple'")
        if any(norm(x) not in letters for x in d["defensible_options"]):
            errs.append("defensible_options must be option letters")
        if norm(d["answer"]) in letters and norm(d["answer"]) not in {norm(x) for x in d["defensible_options"]}:
            errs.append("answer must be in defensible_options")
        if {norm(a["option"]) for a in d["option_assessment"]} != letters:
            errs.append("option_assessment must cover every option exactly once")
        return errs
    return check


def text_validator(schema, n_opts):
    letters = set(LETTERS[:n_opts])
    return lambda d: schema_errors(schema, d) or (
        [] if norm(d["answer"]) in letters else [f"answer must be one of {sorted(letters)}"])


def attr_validator(schema, n_evidence, dur):
    def check(d):
        errs = schema_errors(schema, d)
        if errs:
            return errs
        if any(i >= n_evidence for i in d["evidence_refs"]):
            errs.append(f"evidence_refs must be < {n_evidence}")
        if d["primary_category"] != "unknown" and not d["evidence_refs"]:
            errs.append("non-unknown category needs evidence_refs")
        if d["primary_category"] in d["secondary_categories"]:
            errs.append("primary repeated in secondary")
        errs += _span_errs([(f"hv[{i}]", h["start_s"], h["end_s"]) for i, h in
                            enumerate(d["human_verification_items"]) if h["start_s"] is not None], dur)
        return errs
    return check


def norm(x: str) -> str:
    return str(x).strip().rstrip(".)").lstrip("(").upper()


# ------------------------------------------------------------ stage runner
STAGES = {"blind": "blind_answers.jsonl", "textonly": "text_only.jsonl", "attribute": "attributions.jsonl"}


class Ctx:
    def __init__(self, cfg, rc, out):
        self.cfg, self.rc, self.out = cfg, rc, out
        env_name, key = resolve_key(cfg["teacher"])
        base = os.environ.get(cfg["teacher"]["base_url_env"], "")
        if not base:
            raise SystemExit(f"env var {cfg['teacher']['base_url_env']} is empty")
        t = cfg["teacher"]
        self.key_env = env_name
        self.budget = Budget(cfg, rc, out)
        inner = GeminiTeacher(base_url=base, api_key=key, api_root=t["api_root"],
                              proxy=(cfg.get("network") or {}).get("proxy"), timeout_s=float(t["timeout_s"]))
        self.teacher = GuardedTeacher(inner, key, out / "raw_responses.jsonl", self.budget, cfg)
        self.local = threading.local()
        self.recs = {r["case_id"]: r for r in read_jsonl(ROOT / cfg["input_records"])}

    def caller(self) -> Caller:
        if not hasattr(self.local, "c"):
            t = self.cfg["teacher"]
            self.local.c = Caller(self.teacher, ROOT / self.cfg["shared_cache_dir"], self.out / "errors.jsonl",
                                  self.out / "requests.jsonl", max_attempts=int(t["max_attempts"]),
                                  backoff_s=float(t["backoff_s"]))
        return self.local.c


def _req(ctx, task, case_id, system, user, media=None, dur=0.0):
    t = ctx.cfg["teacher"]
    r = Request(task, case_id, t["model"], system, user, media=media or [], temperature=float(t["temperature"]),
                max_output_tokens=int(t["max_output_tokens"]))
    r._duration_s = dur
    return r


def base_row(case, sr, stage):
    return {"protocol": PROTOCOL, "stage": stage, "time": now(), "case_id": case["case_id"],
            "question_id": sr["question_id"], "video_id": sr["video_id"], "question_type": sr["question_type"],
            "evaluation_only": True, "training_eligible": False}


def do_blind(ctx, case, sch):
    sr = ctx.recs[case["case_id"]]["source_record"]
    assert ctx.recs[case["case_id"]]["video"]["sha256"] == case["video_sha256"], "video hash drift"
    dur = probe(case["video_path"]).duration_s
    vinfo = prepare_video(case["video_path"], ROOT / ctx.cfg["shared_media_dir"], ctx.cfg["media"]["inline_limit_mb"])
    system, user_t = load_prompt(ROOT / "prompts", "teacher_blind_answer")
    # Only video_id, duration, question and options reach the model: no GT, no Student output.
    user = fill(user_t, video_id=sr["video_id"], duration_s=dur, question=sr["question"],
                options="\n".join(sr["options"]), schema=json.dumps(sch, ensure_ascii=False, indent=1))
    req = _req(ctx, "blind_answer", case["case_id"], system, user,
               [Media("video", vinfo["sent_path"], "video/mp4")], dur)
    r = ctx.caller().call(req, blind_validator(sch, dur, len(sr["options"])), "blind-v1")
    return {**base_row(case, sr, "blind"), "duration_s": dur, "media": vinfo, "model_version": r.model,
            "cache_key": r.cache_key, "cached": r.cached, "attempts": r.attempts, "usage": r.usage,
            "blind": r.data, "raw_output": r.raw_text}


def do_textonly(ctx, case, sch):
    sr = ctx.recs[case["case_id"]]["source_record"]
    system, user_t = load_prompt(ROOT / "prompts", "teacher_text_only")
    user = fill(user_t, question=sr["question"], options="\n".join(sr["options"]),
                schema=json.dumps(sch, ensure_ascii=False, indent=1))
    r = ctx.caller().call(_req(ctx, "text_only", case["case_id"], system, user),
                          text_validator(sch, len(sr["options"])), "textonly-v1")
    return {**base_row(case, sr, "textonly"), "model_version": r.model, "cache_key": r.cache_key,
            "cached": r.cached, "attempts": r.attempts, "usage": r.usage, "text_only": r.data, "raw_output": r.raw_text}


def do_attribute(ctx, case, sch, blind_row):
    sr = ctx.recs[case["case_id"]]["source_record"]
    b = blind_row["blind"]
    system, user_t = load_prompt(ROOT / "prompts", "teacher_attribution")
    ev = "\n".join(f"{i}: [{e['start_s']}-{e['end_s']} s] {e['modality']}, {e['observability']}: {e['observation']}"
                   for i, e in enumerate(b["evidence"]))
    oa = "\n".join(f"{a['option']}: {a['verdict']}: {a['reason']}" for a in b["option_assessment"])
    m = b["question_moment"]
    user = fill(user_t, question=sr["question"], options="\n".join(sr["options"]), blind_answer=b["answer"],
                defensible=", ".join(b["defensible_options"]) or "none",
                moment=f"{m['start_s']}-{m['end_s']} s: {m['description']}", evidence=ev, option_assessment=oa,
                ground_truth=sr["ground_truth"], prediction=sr["prediction"],
                schema=json.dumps(sch, ensure_ascii=False, indent=1))
    r = ctx.caller().call(_req(ctx, "attribution", case["case_id"], system, user),
                          attr_validator(sch, len(b["evidence"]), blind_row["duration_s"]), "attr-v1")
    return {**base_row(case, sr, "attribute"), "teacher_status": "teacher_hypothesis",
            "human_review_status": "pending", "confirmed": False, "blind_cache_key": blind_row["cache_key"],
            "model_version": r.model, "cache_key": r.cache_key, "cached": r.cached, "attempts": r.attempts,
            "usage": r.usage, "attribution": r.data, "raw_output": r.raw_text,
            "triage": triage(sr, b)}


def triage(sr, b):
    """Deterministic, offline: decides whether a case is a Student-error candidate or a benchmark issue."""
    gt, pred = sr["ground_truth"], sr["prediction"]
    defens = {norm(x) for x in b["defensible_options"]}
    ans = norm(b["answer"])
    if b["option_defects"] and any(d["type"] in ("duplicate_options", "non_answer_option", "wrong_entity")
                                   and gt in {norm(o) for o in d["options"]} for d in b["option_defects"]):
        return "benchmark_defect_suspected"
    if gt not in defens:
        return "gt_not_supported_by_blind"
    if pred in defens or ans in ("MULTIPLE", "NONE") or len(defens) > 1:
        return "gt_ambiguous"
    return "student_error_candidate"


def run_stage(ctx, stage):
    out = ctx.out
    cases = read_json(out / "manifest.json")["cases"]
    res_path = out / STAGES[stage]
    done = {r["case_id"] for r in read_jsonl(res_path)}
    sch = read_json(ROOT / "schemas" / {"blind": "teacher_blind_answer", "textonly": "teacher_text_only",
                                         "attribute": "teacher_attribution"}[stage] .__add__(".schema.json"))
    blind = {r["case_id"]: r for r in read_jsonl(out / STAGES["blind"])} if stage == "attribute" else {}
    todo = [c for c in cases if c["case_id"] not in done and (stage != "attribute" or c["case_id"] in blind)]
    if stage == "attribute" and ctx.rc.get("attribute_only_candidates"):
        # cases the blind pass marks as GT/benchmark problems are not attributed to the Student
        todo = [c for c in todo if triage(ctx.recs[c["case_id"]]["source_record"], blind[c["case_id"]]["blind"])
                == "student_error_candidate"]
    print(f"[{stage}] done {len(done)}, to run {len(todo)}, workers {ctx.rc['workers']}", flush=True)
    stop = threading.Event()
    counts = Counter()

    def work(c):
        if stop.is_set():
            return
        try:
            row = (do_blind(ctx, c, sch) if stage == "blind" else do_textonly(ctx, c, sch) if stage == "textonly"
                   else do_attribute(ctx, c, sch, blind[c["case_id"]]))
            row["key_env_var"] = ctx.key_env
            append_jsonl(res_path, row)
            counts["ok"] += 1
        except CallFailed as e:
            counts[f"failed_{e.kind}"] += 1
            append_jsonl(out / "progress.jsonl", {"time": now(), "stage": stage, "case_id": c["case_id"],
                                                  "event": "failed", "kind": e.kind, "error": str(e)[:800]})
            if e.kind == "budget":
                stop.set()
        n = sum(counts.values())
        if n % 10 == 0 or n == len(todo):
            print(f"[{stage}] {n}/{len(todo)} {dict(counts)} budget={ctx.budget.snapshot()['est_cost_usd_unverified']}",
                  flush=True)

    with ThreadPoolExecutor(max_workers=int(ctx.rc["workers"])) as ex:
        for f in as_completed([ex.submit(work, c) for c in todo]):
            f.result()
    if stop.is_set():
        print(f"[{stage}] BUDGET STOP: {ctx.budget.snapshot()}")
    print(f"[{stage}] finished {dict(counts)}")
    return not stop.is_set()


# ------------------------------------------------------------ offline compare / report
def cmd_compare(cfg, rc, out):
    recs = {r["case_id"]: r["source_record"] for r in read_jsonl(ROOT / cfg["input_records"])}
    blind = {r["case_id"]: r for r in read_jsonl(out / STAGES["blind"])}
    text = {r["case_id"]: r for r in read_jsonl(out / STAGES["textonly"])}
    v1 = {r["case_id"]: r for r in read_jsonl(ROOT / "outputs/teacher_diagnosis_pilot_v1/diagnoses.jsonl")}
    rows = []
    for cid, b in blind.items():
        sr, d = recs[cid], b["blind"]
        defens = sorted({norm(x) for x in d["defensible_options"]})
        row = {"case_id": cid, "question_type": sr["question_type"], "gt": sr["ground_truth"],
               "student": sr["prediction"], "blind_answer": norm(d["answer"]), "blind_conf": d["answer_confidence"],
               "defensible": defens, "option_defects": [x["type"] for x in d["option_defects"]],
               "blind_eq_gt": norm(d["answer"]) == sr["ground_truth"],
               "blind_eq_student": norm(d["answer"]) == sr["prediction"],
               "gt_defensible": sr["ground_truth"] in defens, "student_defensible": sr["prediction"] in defens,
               "triage": triage(sr, d),
               "observability": Counter(e["observability"] for e in d["evidence"])}
        if cid in text:
            row["text_only_answer"] = norm(text[cid]["text_only"]["answer"])
            row["text_eq_gt"] = row["text_only_answer"] == sr["ground_truth"]
        if cid in v1:
            vd = v1[cid]["diagnosis"]
            row["v1_teacher_answer"] = norm(vd["teacher_answer"])
            row["v1_gt_assessment"] = vd["gt_assessment"]
            row["v1_primary"] = vd["primary_category"]
        rows.append(row)
    n = len(rows)
    rate = lambda k: round(sum(bool(r.get(k)) for r in rows) / n, 3) if n else None  # noqa: E731
    # longest-option heuristic: does option length alone predict GT?
    longest = sum(1 for r in rows if (lambda o: max(range(len(o)), key=lambda i: len(o[i])))(recs[r["case_id"]]["options"])
                  == LETTERS.index(r["gt"])) if n else 0
    s = {"n": n, "blind_eq_gt": rate("blind_eq_gt"), "blind_eq_student": rate("blind_eq_student"),
         "gt_defensible": rate("gt_defensible"), "student_defensible": rate("student_defensible"),
         "text_only_n": sum("text_eq_gt" in r for r in rows), "text_eq_gt": rate("text_eq_gt"),
         "longest_option_is_gt": round(longest / n, 3) if n else None,
         "chance": round(sum(1 / len(recs[r["case_id"]]["options"]) for r in rows) / n, 3) if n else None,
         "blind_answer_kind": dict(Counter("letter" if r["blind_answer"] in LETTERS else r["blind_answer"] for r in rows)),
         "triage": dict(Counter(r["triage"] for r in rows)),
         "observability": dict(sum((r["observability"] for r in rows), Counter())),
         "blind_confidence": dict(Counter(r["blind_conf"] for r in rows))}
    v = [r for r in rows if "v1_teacher_answer" in r]
    if v:
        v1_sup = [r for r in v if r["v1_gt_assessment"] == "supported"]
        s["v1_vs_v2"] = {
            "n": len(v), "v1_teacher_eq_gt": sum(r["v1_teacher_answer"] == r["gt"] for r in v),
            "v2_blind_eq_gt": sum(r["blind_eq_gt"] for r in v),
            "v1_said_gt_supported": len(v1_sup),
            "of_those_v2_blind_eq_gt": sum(r["blind_eq_gt"] for r in v1_sup),
            "of_those_v2_gt_defensible": sum(r["gt_defensible"] for r in v1_sup),
            "of_those_v2_student_defensible": sum(r["student_defensible"] for r in v1_sup),
            "v1_unknown_cases_v2_triage": dict(Counter(r["triage"] for r in v if r["v1_primary"] == "unknown"))}
    for r in rows:
        r["observability"] = dict(r["observability"])
    write_json(out / "comparison.json", {"summary": s, "cases": sorted(rows, key=lambda r: r["case_id"])})
    print(json.dumps(s, indent=1))
    return s


def usage_of(path: Path) -> dict:
    agg = Counter()
    for r in read_jsonl(path):
        u = r.get("usage") or {}
        agg[r["task"]] += 0
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
            agg[f"{r['task']}.{k}"] += u.get(k) or 0
        agg[f"{r['task']}.calls"] += 1
    return dict(agg)


def cmd_report(cfg, rc, out):
    man = read_json(out / "manifest.json")
    comp = cmd_compare(cfg, rc, out)
    attrs = read_jsonl(out / STAGES["attribute"])
    assert all(a["confirmed"] is False and a["teacher_status"] == "teacher_hypothesis" for a in attrs)
    p = cfg["pricing_unverified"]
    u = usage_of(out / "requests.jsonl")
    tin = sum(v for k, v in u.items() if k.endswith(".input_tokens"))
    tout = sum(v for k, v in u.items() if k.endswith((".output_tokens", ".thinking_tokens")))
    fails = Counter((r["stage"], r["kind"]) for r in read_jsonl(out / "progress.jsonl") if r["event"] == "failed")
    done = {s: len({r["case_id"] for r in read_jsonl(out / f)}) for s, f in STAGES.items()}
    n_cand = comp["triage"].get("student_error_candidate", 0)
    sc = [a for a in attrs if a["triage"] == "student_error_candidate"]
    rep = {"protocol": PROTOCOL, "time": now(), "n_cases": man["n_cases"], "completed": done,
           "missing": {s: (n_cand if s == "attribute" and rc.get("attribute_only_candidates") else man["n_cases"]) - n
                       for s, n in done.items()},
           "failures_logged": {f"{k[0]}/{k[1]}": v for k, v in fails.items()},
           "usage": u, "input_tokens": tin, "output_plus_thinking_tokens": tout,
           "est_cost_usd_unverified": round(tin / 1e6 * p["price_in_per_m"] + tout / 1e6 * p["price_out_per_m"], 3),
           "comparison": comp,
           "attribution_primary_all": dict(Counter(a["attribution"]["primary_category"] for a in attrs)),
           "attribution_primary_student_error_candidates": dict(Counter(a["attribution"]["primary_category"] for a in sc)),
           "attribution_confidence": dict(Counter(a["attribution"]["confidence"] for a in attrs)),
           "by_question_type": {qt: dict(Counter(a["attribution"]["primary_category"] for a in sc if a["question_type"] == qt))
                                for qt in sorted({a["question_type"] for a in sc})},
           "status_note": "All attribution labels are teacher_hypothesis, human_review pending, confirmed=false. "
                          "Counts are over bad cases only, not capability failure rates."}
    write_json(out / "report.json", rep)
    lines = [f"# Teacher Diagnosis v2 report ({rep['time']})", "",
             f"- cases: {man['n_cases']}; completed: {done}; missing: {rep['missing']}",
             f"- failures: {rep['failures_logged'] or 'none'}",
             f"- tokens: input {tin:,}, output+thinking {tout:,}; est. cost ${rep['est_cost_usd_unverified']} (unverified prices)",
             f"- blind vs GT: {comp['blind_eq_gt']}; GT defensible: {comp['gt_defensible']}; "
             f"text-only vs GT: {comp['text_eq_gt']} (chance {comp['chance']})",
             f"- triage: {comp['triage']}",
             f"- attribution (student-error candidates): {rep['attribution_primary_student_error_candidates']}",
             f"- attribution (all): {rep['attribution_primary_all']}", "", rep["status_note"]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_estimate(cfg, rc, out, ref_dir: str | None):
    """Projected cost for this run's manifest from measured per-call usage in a reference run."""
    man = read_json(out / "manifest.json")
    ref = ROOT / (ref_dir or cfg["runs"]["pilot_v2"]["output_dir"])
    u = usage_of(ref / "requests.jsonl")
    p = cfg["pricing_unverified"]
    per = {}
    for task in ("blind_answer", "text_only", "attribution"):
        n = u.get(f"{task}.calls", 0)
        if n:
            per[task] = {"in": u[f"{task}.input_tokens"] / n,
                         "out": (u[f"{task}.output_tokens"] + u[f"{task}.thinking_tokens"]) / n}
    cached = {s: len({r["case_id"] for r in read_jsonl(ref / f)} & {c["case_id"] for c in man["cases"]})
              for s, f in STAGES.items()}
    n = man["n_cases"]
    est = {}
    for task, stage in (("blind_answer", "blind"), ("text_only", "textonly"), ("attribution", "attribute")):
        k = n - cached[stage]
        c = per[task]
        est[task] = {"calls": k, "input_tokens": int(k * c["in"]), "output_tokens": int(k * c["out"]),
                     "cost_usd": round(k * (c["in"] * p["price_in_per_m"] + c["out"] * p["price_out_per_m"]) / 1e6, 3)}
    tot = {k: sum(v[k] for v in est.values()) for k in ("calls", "input_tokens", "output_tokens", "cost_usd")}
    retry_factor = 1.1
    r = {"n_cases": n, "cache_hits_expected": cached, "per_call_measured": per, "by_task": est, "total": tot,
         "with_10pct_retries_cost_usd": round(tot["cost_usd"] * retry_factor, 2), "caps": rc["budget"],
         "pricing_note": "unverified list prices from config"}
    print(json.dumps(r, indent=1))
    write_json(out / "estimate.json", r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "blind", "textonly", "attribute", "compare", "report", "estimate", "all"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "teacher_diagnosis_v2.yaml"))
    ap.add_argument("--ref")
    a = ap.parse_args()
    cfg, rc, out = load_cfg(a.config, a.run)
    if a.cmd == "prepare":
        return cmd_prepare(cfg, rc, out)
    if a.cmd == "compare":
        return cmd_compare(cfg, rc, out)
    if a.cmd == "report":
        return cmd_report(cfg, rc, out)
    if a.cmd == "estimate":
        return cmd_estimate(cfg, rc, out, a.ref)
    if a.cmd == "all":
        cmd_prepare(cfg, rc, out)
    if not (out / "manifest.json").exists():
        raise SystemExit("run 'prepare' first")
    lock = out / "RUN.lock"   # one API-calling process per output dir, so the budget cap is global
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another run is active (delete it only if no run is active)")
    os.write(fd, f"pid={os.getpid()} started={now()} cmd={a.cmd}\n".encode())
    os.close(fd)
    try:
        ctx = Ctx(cfg, rc, out)
        stages = ["blind", "textonly", "attribute"] if a.cmd == "all" else [a.cmd]
        for s in stages:
            if not run_stage(ctx, s):
                break
        print("budget:", json.dumps(ctx.budget.snapshot()))
    finally:
        lock.unlink(missing_ok=True)
    if a.cmd == "all":
        cmd_report(cfg, rc, out)


if __name__ == "__main__":
    main()

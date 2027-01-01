"""Teacher diagnosis with gemini-4-neon over all bad cases. Reuses tools/teacher_diagnosis_v2.py
(Budget, GuardedTeacher, validators, media, Caller cache/retry) and adds:
  - blind prompt v3 (letter-only option labels, reasoning vs observation, uncertainty)
  - option-label normalisation (full option text -> letter) before validation; logged per case
  - triage v3 with explicit failure / invalid-prediction / evidence-insufficient routes; legacy v2 verdict kept
  - attribution v2 (optional fine-grained ToM tags)
  - old-vs-new teacher comparison, failed_samples.jsonl, run_config.json, gateway usage snapshots

Usage:
  python tools/teacher_diagnosis_neon.py --run smoke --ids ID1,ID2,... all
  python tools/teacher_diagnosis_neon.py --run full all          # re-run to resume
  python tools/teacher_diagnosis_neon.py --run full report       # offline only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import psutil  # noqa: E402
import yaml  # noqa: E402

import teacher_diagnosis_v2 as V2  # noqa: E402  (also installs the thread-safe append for Caller)
from rsi_mvp.cost import GatewayMeter, gateway_delta  # noqa: E402
from rsi_mvp.jsonio import read_json, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402
from rsi_mvp.media import probe  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, GeminiTeacher, Media, now  # noqa: E402

PROTOCOL = "teacher-diagnosis-neon-v1"
LETTERS = V2.LETTERS
norm = V2.norm
append_jsonl = V2.append_jsonl
FILES = {"blind": "blind_answers.jsonl", "textonly": "text_only_answers.jsonl", "attribute": "attribution_results.jsonl"}
TASK = {"blind": "blind_answer", "textonly": "text_only", "attribute": "attribution"}


# ------------------------------------------------------------ helpers
def letter_of(x, options: list[str]) -> str | None:
    """Map a model's option label (letter, 'A.', or option text) to a letter; None if not mappable."""
    n = len(options)
    s = str(x).strip()
    if norm(s) in LETTERS[:n]:
        return norm(s)
    m = re.match(r"^\(?([A-J])[.):]\s*", s)
    if m and m.group(1) in LETTERS[:n]:
        return m.group(1)
    body = lambda o: re.sub(r"^\(?[A-J][.):]\s*", "", o).strip().lower()  # noqa: E731
    hits = [LETTERS[i] for i, o in enumerate(options) if body(o) == body(s) or o.strip().lower() == s.lower()]
    return hits[0] if len(hits) == 1 else None


def normalise_options(d: dict, options: list[str]) -> list[str]:
    """In-place: option labels -> letters. Returns the list of fields that needed mapping."""
    changed = []
    for a in d.get("option_assessment") or []:
        if isinstance(a, dict) and "option" in a:
            L = letter_of(a["option"], options)
            if L and L != a["option"]:
                a["option"], _ = L, changed.append("option_assessment")
    for key in ("defensible_options",):
        if isinstance(d.get(key), list):
            new = [letter_of(x, options) or x for x in d[key]]
            if new != d[key]:
                d[key] = list(dict.fromkeys(new))
                changed.append(key)
    if isinstance(d.get("answer"), str) and norm(d["answer"]) not in ("NONE", "MULTIPLE"):
        L = letter_of(d["answer"], options)
        if L and L != d["answer"]:
            d["answer"] = L
            changed.append("answer")
    for e in d.get("evidence") or []:
        if isinstance(e, dict) and isinstance(e.get("relevant_options"), list):
            e["relevant_options"] = [letter_of(x, options) or x for x in e["relevant_options"]]
    for od in d.get("option_defects") or []:
        if isinstance(od, dict) and isinstance(od.get("options"), list):
            od["options"] = [letter_of(x, options) or x for x in od["options"]]
    return sorted(set(changed))


def pred_letters(pred: str) -> list[str]:
    return [p.strip() for p in str(pred).split(",") if p.strip()]


def prompt_hash(name: str) -> str:
    return hashlib.sha256((ROOT / "prompts" / f"{name}.md").read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------ triage v3 (offline, deterministic)
def triage_v3(sr: dict, b: dict | None, blind_failure: str | None) -> tuple[str, str]:
    gt = sr["ground_truth"]
    if b is None:
        return "api_or_parse_failure", f"blind stage failed: {blind_failure or 'no result'}"
    preds = pred_letters(sr["prediction"])
    defens = {norm(x) for x in b["defensible_options"]}
    ans = norm(b["answer"])
    if len(preds) != 1:
        return "needs_human_review", f"student prediction is not a single letter ({sr['prediction']!r})"
    pred = preds[0]
    bad = [d for d in b["option_defects"] if d["type"] in ("duplicate_options", "non_answer_option", "wrong_entity")
           and gt in {norm(o) for o in d["options"]}]
    if bad:
        return "benchmark_defect_suspected", f"blind flagged GT option {gt} as {bad[0]['type']}: {bad[0]['detail'][:200]}"
    if ans == "NONE" or b["answer_confidence"] == "low":
        return "evidence_insufficient", f"blind answer={ans}, confidence={b['answer_confidence']}"
    if gt not in defens:
        return "teacher_gt_disagree", f"GT {gt} not in blind defensible options {sorted(defens)} (blind answer {ans})"
    if pred in defens:
        return "gt_ambiguous", f"both GT {gt} and Student {pred} are defensible per blind"
    if ans == "MULTIPLE" or len(defens) > 1:
        return "gt_ambiguous", f"blind found several defensible options {sorted(defens)}"
    return "student_error_candidate", f"blind supports only GT {gt}; Student chose {pred}"


# ------------------------------------------------------------ budget that also charges truncated attempts
class NeonBudget(V2.Budget):
    """V2.Budget missed MAX_TOKENS attempts: the API bills them, but no usage reached requests.jsonl.
    Found 2026-11-23 (gateway list / local estimate = 1.055 over the run; 1.002 once 26 truncated attempts are added).
    Reload: charge each logged max_tokens attempt at prompt + max_output_tokens. Live: TruncationMeter charges the
    usage the API returned on the truncated response."""

    def __init__(self, cfg, rc, out):
        super().__init__(cfg, rc, out)
        fail_in = {"text_only": 650, "attribution": 1700, "blind_answer": 8000}
        mo = int(cfg["teacher"]["max_output_tokens"])
        n_err = Counter(r["task"] for r in read_jsonl(out / "errors.jsonl") if r.get("kind") == "max_tokens")
        raw = [r for r in read_jsonl(out / "raw_responses.jsonl") if r.get("finish_reason") == "MAX_TOKENS" and r.get("usage")]
        for r in raw:                                       # truncated attempts logged with real usage (after the fix)
            self.charge(r["usage"])
            n_err[r["task"]] -= 1
        for task, n in n_err.items():                       # older truncated attempts: no usage logged, estimate
            for _ in range(max(n, 0)):
                self.charge({"input_tokens": fail_in.get(task, 2000), "output_tokens": mo})

    def charge(self, u: dict):
        """Add billed tokens/cost of an attempt already counted as a call (no extra call)."""
        with self.lock:
            tin = u.get("input_tokens") or 0
            tout = (u.get("output_tokens") or 0) + (u.get("thinking_tokens") or 0)
            self.tokens += tin + tout
            self.cost += self._cost(tin, tout)


class TruncationMeter:
    """Wraps GeminiTeacher (inside V2.GuardedTeacher, which drops raw_usage when it re-raises). On MAX_TOKENS it charges
    the billed usage to the budget and logs it to raw_responses.jsonl, then re-raises unchanged."""
    name = "gemini"

    def __init__(self, inner, budget, raw_log):
        self.inner, self.budget, self.raw_log = inner, budget, raw_log

    def complete(self, req):
        try:
            return self.inner.complete(req)
        except V2.TeacherError as e:
            if e.kind == "max_tokens" and e.raw_usage:
                um = e.raw_usage
                u = {"input_tokens": um.get("promptTokenCount"), "output_tokens": um.get("candidatesTokenCount"),
                     "thinking_tokens": um.get("thoughtsTokenCount"), "total_tokens": um.get("totalTokenCount")}
                self.budget.charge(u)
                append_jsonl(self.raw_log, {"time": now(), "task": req.task, "item_id": req.item_id, "model": e.model,
                                            "finish_reason": "MAX_TOKENS", "usage": u, "raw_text": None,
                                            "max_output_tokens": req.max_output_tokens})
            raise


# ------------------------------------------------------------ context
class Ctx:
    def __init__(self, cfg, rc, out):
        self.cfg, self.rc, self.out = cfg, rc, out
        t = cfg["teacher"]
        self.key_env, key = V2.resolve_key(t)
        base = os.environ.get(t["base_url_env"], "")
        if not base:
            raise SystemExit(f"env var {t['base_url_env']} is empty")
        self.budget = NeonBudget(cfg, rc, out)
        proxy = (cfg.get("network") or {}).get("proxy")
        inner = GeminiTeacher(base_url=base, api_key=key, api_root=t["api_root"], proxy=proxy,
                              timeout_s=float(t["timeout_s"]))
        inner = TruncationMeter(inner, self.budget, out / "raw_responses.jsonl")
        self.teacher = V2.GuardedTeacher(inner, key, out / "raw_responses.jsonl", self.budget, cfg)
        self.meter = GatewayMeter(out, base, key, proxy)
        self.local = threading.local()
        self.recs = {r["case_id"]: r for r in read_jsonl(ROOT / cfg["input_records"])}

    def caller(self) -> Caller:
        if not hasattr(self.local, "c"):
            t = self.cfg["teacher"]
            self.local.c = Caller(self.teacher, ROOT / self.cfg["shared_cache_dir"], self.out / "errors.jsonl",
                                  self.out / "requests.jsonl", max_attempts=int(t["max_attempts"]),
                                  backoff_s=float(t["backoff_s"]))
        return self.local.c


def _req(ctx, task, cid, system, user, media=None, dur=0.0):
    return V2._req(ctx, task, cid, system, user, media, dur)


def base_row(case, sr, stage, ctx):
    return {**V2.base_row(case, sr, stage), "protocol": PROTOCOL, "teacher_model": ctx.cfg["teacher"]["model"],
            "prompt_version": ctx.cfg["prompts"][stage]["version"]}


def do_blind(ctx, case, sch):
    rec = ctx.recs[case["case_id"]]
    sr = rec["source_record"]
    assert rec["video"]["sha256"] == case["video_sha256"], "video hash drift"
    dur = probe(case["video_path"]).duration_s
    vinfo = V2.prepare_video(case["video_path"], ROOT / ctx.cfg["shared_media_dir"], ctx.cfg["media"]["inline_limit_mb"])
    p = ctx.cfg["prompts"]["blind"]
    system, user_t = load_prompt(ROOT / "prompts", p["name"])
    # only video_id, duration, question, options reach the model: no GT, no Student, no old Teacher output
    user = fill(user_t, video_id=sr["video_id"], duration_s=dur, question=sr["question"],
                options="\n".join(sr["options"]), schema=json.dumps(sch, ensure_ascii=False, indent=1))
    inner = V2.blind_validator(sch, dur, len(sr["options"]))
    mapped = {}

    def check(d):
        if isinstance(d, dict):
            mapped["fields"] = normalise_options(d, sr["options"])
        return inner(d)
    r = ctx.caller().call(_req(ctx, "blind_answer", case["case_id"], system, user,
                               [Media("video", vinfo["sent_path"], "video/mp4")], dur), check, p["version"])
    b = r.data
    return {**base_row(case, sr, "blind", ctx), "duration_s": dur, "media": vinfo, "model_version": r.model,
            "cache_key": r.cache_key, "cached": r.cached, "attempts": r.attempts, "usage": r.usage,
            "option_labels_normalised": mapped.get("fields", []),
            "teacher_answer": norm(b["answer"]), "evidence": b["evidence"],
            "timestamps": [{"start_s": e["start_s"], "end_s": e["end_s"]} for e in b["evidence"]],
            "reasoning": b["reasoning"], "confidence": b["answer_confidence"], "uncertainty": b["uncertainty"],
            "blind": b, "raw_output": r.raw_text}


def do_textonly(ctx, case, sch):
    sr = ctx.recs[case["case_id"]]["source_record"]
    p = ctx.cfg["prompts"]["textonly"]
    system, user_t = load_prompt(ROOT / "prompts", p["name"])
    user = fill(user_t, question=sr["question"], options="\n".join(sr["options"]),
                schema=json.dumps(sch, ensure_ascii=False, indent=1))
    inner = V2.text_validator(sch, len(sr["options"]))

    def check(d):
        if isinstance(d, dict) and "answer" in d:
            d["answer"] = letter_of(d["answer"], sr["options"]) or d["answer"]
        return inner(d)
    req = _req(ctx, "text_only", case["case_id"], system, user)
    ov = (ctx.rc.get("textonly_retry_override") or {})
    if case["case_id"] in set(ov.get("case_ids", [])):
        req.max_output_tokens = int(ov["max_output_tokens"])   # only cases that truncated 3x at the default limit
    r = ctx.caller().call(req, check, p["version"])
    return {**base_row(case, sr, "textonly", ctx), "model_version": r.model, "cache_key": r.cache_key,
            "cached": r.cached, "attempts": r.attempts, "usage": r.usage,
            "text_only_answer": norm(r.data["answer"]), "reasoning": r.data["reason"],
            "confidence": r.data["confidence"], "text_only": r.data, "raw_output": r.raw_text,
            "max_output_tokens": req.max_output_tokens}


def do_attribute(ctx, case, sch, brow, tri):
    sr = ctx.recs[case["case_id"]]["source_record"]
    b = brow["blind"]
    p = ctx.cfg["prompts"]["attribute"]
    system, user_t = load_prompt(ROOT / "prompts", p["name"])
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
                          V2.attr_validator(sch, len(b["evidence"]), brow["duration_s"]), p["version"])
    a = r.data
    return {**base_row(case, sr, "attribute", ctx), "teacher_status": "teacher_hypothesis",
            "human_review_status": "pending", "confirmed": False, "blind_cache_key": brow["cache_key"],
            "triage": tri, "model_version": r.model, "cache_key": r.cache_key, "cached": r.cached,
            "attempts": r.attempts, "usage": r.usage,
            **{k: a[k] for k in ("primary_category", "secondary_categories", "fine_grained_capabilities",
                                 "evidence_refs", "student_error_hypothesis", "confidence",
                                 "human_verification_items")},
            "attribution": a, "raw_output": r.raw_text}


# ------------------------------------------------------------ manifest / stages
def cmd_prepare(cfg, rc, out, ids: list[str] | None):
    path = out / "manifest.json"
    if path.exists():
        print(f"manifest exists ({len(read_json(path)['cases'])} cases); reusing")
        return
    in_path = ROOT / cfg["input_records"]
    recs = read_jsonl(in_path)
    problems = {}
    for r in recs:
        sr, v, why = r["source_record"], r["video"], []
        if sr["status"] != "wrong":
            why.append("status!=wrong")
        if not (v["exists"] and v["manifest_hash_match"] and Path(v["path"]).exists()):
            why.append("video missing/hash mismatch")
        if sr.get("ground_truth") not in LETTERS[:len(sr["options"])]:
            why.append("GT not a valid letter")
        if why:
            problems[r["case_id"]] = why
    valid = {r["case_id"]: r for r in recs if r["case_id"] not in problems}
    sel = ids if ids else sorted(valid)
    missing = [i for i in sel if i not in valid]
    if missing:
        raise SystemExit(f"ids not valid/known: {missing}")
    cases = [{"case_id": c, "question_id": valid[c]["source_record"]["question_id"],
              "video_id": valid[c]["source_record"]["video_id"],
              "question_type": valid[c]["source_record"]["question_type"],
              "video_path": valid[c]["video"]["path"], "video_sha256": valid[c]["video"]["sha256"],
              "source_line": valid[c]["provenance"]["line"]} for c in sel]
    multi = [r["case_id"] for r in recs if len(pred_letters(r["source_record"]["prediction"])) != 1]
    out.mkdir(parents=True, exist_ok=True)
    write_json(path, {"protocol": PROTOCOL, "created_at": now(), "input_file": str(in_path),
                      "input_sha256": sha256_file(in_path), "n_input": len(recs), "n_valid": len(valid),
                      "invalid": problems, "multi_letter_predictions": multi, "n_cases": len(cases),
                      "case_source": "explicit ids" if ids else "all valid records", "cases": cases})
    print(f"manifest: {len(cases)} cases (input {len(recs)}, valid {len(valid)}, invalid {len(problems)}, "
          f"multi-letter predictions {len(multi)})")


def blind_failures(out) -> dict:
    return {r["case_id"]: r["kind"] for r in read_jsonl(out / "progress.jsonl")
            if r["stage"] == "blind" and r["event"] == "failed"}


def run_stage(ctx, stage):
    out = ctx.out
    cases = read_json(out / "manifest.json")["cases"]
    res = out / FILES[stage]
    done = {r["case_id"] for r in read_jsonl(res)}
    sch = read_json(ROOT / "schemas" / f"{ctx.cfg['prompts'][stage]['schema']}.schema.json")
    blind = {r["case_id"]: r for r in read_jsonl(out / FILES["blind"])} if stage == "attribute" else {}
    todo = [c for c in cases if c["case_id"] not in done]
    tri = {}
    if stage == "attribute":
        for c in todo:
            sr = ctx.recs[c["case_id"]]["source_record"]
            tri[c["case_id"]] = triage_v3(sr, (blind.get(c["case_id"]) or {}).get("blind"), None)[0]
        todo = [c for c in todo if tri[c["case_id"]] == "student_error_candidate"]
    print(f"[{stage}] done {len(done)}, to run {len(todo)}, workers {ctx.rc['workers']}", flush=True)
    stop, counts, lock = threading.Event(), Counter(), threading.Lock()

    def work(c):
        if stop.is_set():
            return
        cid = c["case_id"]
        try:
            row = (do_blind(ctx, c, sch) if stage == "blind" else do_textonly(ctx, c, sch) if stage == "textonly"
                   else do_attribute(ctx, c, sch, blind[cid], tri[cid]))
            row["key_env_var"] = ctx.key_env
            append_jsonl(res, row)
            k = "ok"
        except CallFailed as e:
            k = f"failed_{e.kind}"
            append_jsonl(out / "progress.jsonl", {"time": now(), "stage": stage, "case_id": cid, "event": "failed",
                                                  "kind": e.kind, "attempts": e.attempts, "error": str(e)[:800]})
            if e.kind == "budget":
                stop.set()
        except Exception as e:  # noqa: BLE001 - one bad case must not stop the batch
            k = "failed_exception"
            append_jsonl(out / "progress.jsonl", {"time": now(), "stage": stage, "case_id": cid, "event": "failed",
                                                  "kind": "exception", "error": f"{type(e).__name__}: {e}"[:800]})
        with lock:
            counts[k] += 1
            n = sum(counts.values())
        if n % 20 == 0 or n == len(todo):
            floor = ctx.rc.get("min_quota_remaining_usd")
            if floor is not None:
                snap = ctx.meter.snapshot(f"{stage}_progress_{n}")
                rem = (snap.get("quota") or {}).get("remaining")
                if rem is not None and rem < floor and not stop.is_set():
                    print(f"[{stage}] QUOTA STOP: gateway remaining ${rem:.2f} < floor ${floor}", flush=True)
                    append_jsonl(out / "progress.jsonl", {"time": now(), "stage": stage, "event": "quota_stop",
                                                          "remaining": rem, "floor": floor})
                    stop.set()
                dev = billing_deviation(ctx, snap)
                if dev and not stop.is_set():
                    print(f"[{stage}] BILLING STOP: {dev}", flush=True)
                    append_jsonl(out / "progress.jsonl", {"time": now(), "stage": stage, "event": "billing_stop",
                                                          "detail": dev})
                    stop.set()
            rss = round(psutil.Process().memory_info().rss / 2**20)
            append_jsonl(out / "progress.jsonl", {"time": now(), "stage": stage, "event": "heartbeat", "n": n,
                                                  "rss_mb": rss, "sys_free_mb": round(psutil.virtual_memory().available / 2**20)})
            print(f"[{stage}] {n}/{len(todo)} {dict(counts)} est_cost={ctx.budget.snapshot()['est_cost_usd_unverified']} rss={rss}MB",
                  flush=True)

    with ThreadPoolExecutor(max_workers=int(ctx.rc["workers"])) as ex:
        for f in as_completed([ex.submit(work, c) for c in todo]):
            f.result()
    print(f"[{stage}] finished {dict(counts)}{' BUDGET STOP' if stop.is_set() else ''}", flush=True)
    return not stop.is_set()


def _neon(snap, model):
    return next((m for m in snap.get("model_stats") or [] if m["model"] == model), None)


def billing_deviation(ctx, snap) -> str | None:
    """Stop if the gateway bills this model differently from what we expect (list = our estimate, actual = ratio x list)."""
    g = ctx.cfg.get("billing_guard") or {}
    a, b = _neon(ctx.snap0, ctx.cfg["teacher"]["model"]) if ctx.snap0 else None, _neon(snap, ctx.cfg["teacher"]["model"])
    if not (a and b):
        return None
    est = ctx.budget.snapshot()["est_cost_usd_unverified"] - ctx.est0
    if est < g.get("min_est_usd", 3.0):
        return None
    lst, act = b["cost"] - a["cost"], b["actual_cost"] - a["actual_cost"]
    r_list, r_act = lst / est, act / est
    lo, hi = g.get("list_ratio_range", [0.8, 1.25])
    alo, ahi = g.get("actual_ratio_range", [0.15, 0.40])
    if not (lo <= r_list <= hi) or not (alo <= r_act <= ahi):
        return (f"since resume: our list estimate ${est:.2f}, gateway list ${lst:.2f} (x{r_list:.2f}, allowed {lo}-{hi}), "
                f"gateway actual ${act:.2f} (x{r_act:.2f}, allowed {alo}-{ahi})")
    return None


# ------------------------------------------------------------ offline: triage, comparison, stats
def latest(rows):
    d = {}
    for r in rows:
        d[r["case_id"]] = r
    return d


def cmd_report(cfg, rc, out):
    man = read_json(out / "manifest.json")
    recs = {r["case_id"]: r["source_record"] for r in read_jsonl(ROOT / cfg["input_records"])}
    blind, text, attr = (latest(read_jsonl(out / FILES[s])) for s in ("blind", "textonly", "attribute"))
    prog = read_jsonl(out / "progress.jsonl")
    old = ROOT / cfg["old_run_dir"]
    oblind, otext, oattr = (latest(read_jsonl(old / f)) for f in ("blind_answers.jsonl", "text_only.jsonl",
                                                                   "attributions.jsonl"))
    cases = [c["case_id"] for c in man["cases"]]
    bfail = blind_failures(out)

    # failed samples: per stage, cases with no result (latest failure reason kept)
    lastfail = {}
    for r in prog:
        if r["event"] == "failed":
            lastfail[(r["stage"], r["case_id"])] = r
    failed = []
    for stage, have in (("blind", blind), ("textonly", text)):
        for cid in cases:
            if cid not in have:
                f = lastfail.get((stage, cid), {})
                failed.append({"case_id": cid, "stage": stage, "kind": f.get("kind", "not_run"),
                               "error": f.get("error"), "time": f.get("time")})

    tri_rows, comp_rows = [], []
    for cid in cases:
        sr = recs[cid]
        b = (blind.get(cid) or {}).get("blind")
        t, reason = triage_v3(sr, b, bfail.get(cid))
        legacy = V2.triage(sr, b) if b is not None else None
        tr = {"case_id": cid, "question_type": sr["question_type"], "gt": sr["ground_truth"],
              "student_prediction": sr["prediction"], "teacher_model": cfg["teacher"]["model"],
              "teacher_answer": norm(b["answer"]) if b else None, "teacher_confidence": b["answer_confidence"] if b else None,
              "defensible_options": sorted({norm(x) for x in b["defensible_options"]}) if b else None,
              "text_only_answer": text[cid]["text_only_answer"] if cid in text else None,
              "text_only_eq_gt": (text[cid]["text_only_answer"] == sr["ground_truth"]) if cid in text else None,
              "language_shortcut_risk": bool(cid in text and text[cid]["text_only_answer"] == sr["ground_truth"]
                                             and text[cid]["confidence"] in ("medium", "high")),
              "triage": t, "triage_reason": reason, "legacy_v2_rule_triage": legacy,
              "attributed": cid in attr, "evaluation_only": True, "training_eligible": False}
        tri_rows.append(tr)
        ob = (oblind.get(cid) or {}).get("blind")
        oa = (oattr.get(cid) or {}).get("attribution")
        ot = V2.triage(sr, ob) if ob else None
        na = attr.get(cid)
        cr = {"case_id": cid, "question_type": sr["question_type"], "gt": sr["ground_truth"],
              "student_prediction": sr["prediction"],
              "old_model": "gemini-3.8-flash", "new_model": cfg["teacher"]["model"],
              "old_blind_answer": norm(ob["answer"]) if ob else None, "new_blind_answer": tr["teacher_answer"],
              "blind_agree": (norm(ob["answer"]) == tr["teacher_answer"]) if ob and b else None,
              "old_gt_defensible": (sr["ground_truth"] in {norm(x) for x in ob["defensible_options"]}) if ob else None,
              "new_gt_defensible": (sr["ground_truth"] in tr["defensible_options"]) if b else None,
              "old_triage_v2rule": ot, "new_triage_v2rule": legacy, "new_triage_v3": t,
              "old_text_only": norm(otext[cid]["text_only"]["answer"]) if cid in otext else None,
              "new_text_only": tr["text_only_answer"],
              "old_primary": oa["primary_category"] if oa else None,
              "new_primary": na["primary_category"] if na else None,
              "new_fine_grained": na["fine_grained_capabilities"] if na else None}
        cr["divergent"] = bool(cr["blind_agree"] is False or (ot and legacy and ot != legacy)
                               or (cr["old_primary"] and cr["new_primary"] and cr["old_primary"] != cr["new_primary"]))
        comp_rows.append(cr)
    write_jsonl(out / "triage_results.jsonl", tri_rows)
    write_jsonl(out / "teacher_comparison.jsonl", comp_rows)
    write_jsonl(out / "failed_samples.jsonl", failed)

    # ---- statistics (every count carries its denominator)
    def dist(rows, key):
        c = Counter(r[key] for r in rows if r.get(key) is not None)
        n = sum(c.values())
        return {"denominator": n, "counts": dict(c.most_common()),
                "share": {k: round(v / n, 3) for k, v in c.most_common()} if n else {}}

    ok = [r for r in tri_rows if r["teacher_answer"] is not None]
    cand = [r for r in tri_rows if r["triage"] == "student_error_candidate"]
    A = list(attr.values())
    assert all(a["confirmed"] is False and a["teacher_status"] == "teacher_hypothesis" for a in A)
    both = [r for r in comp_rows if r["blind_agree"] is not None]
    both_attr = [r for r in comp_rows if r["old_primary"] and r["new_primary"]]
    U = V2.usage_of(out / "requests.jsonl")
    tin = sum(v for k, v in U.items() if k.endswith(".input_tokens"))
    tout = sum(v for k, v in U.items() if k.endswith((".output_tokens", ".thinking_tokens")))
    errs = Counter((r["task"], r["kind"]) for r in read_jsonl(out / "errors.jsonl"))
    rate = lambda rows, k: {"numerator": sum(bool(r[k]) for r in rows), "denominator": len(rows),  # noqa: E731
                            "rate": round(sum(bool(r[k]) for r in rows) / len(rows), 3) if rows else None}
    fine = Counter(t for a in A for t in a["fine_grained_capabilities"])
    S = {
        "protocol": PROTOCOL, "time": now(), "teacher_model": cfg["teacher"]["model"],
        "model_versions_returned": dict(Counter(r["model_version"] for d in (blind, text, attr) for r in d.values())),
        "n_input_records": man["n_input"], "n_valid": man["n_valid"], "n_cases": len(cases),
        "stage_completion": {s: {"completed": len(d), "denominator": (len(cases) if s != "attribute" else len(cand))}
                             for s, d in (("blind", blind), ("textonly", text), ("attribute", attr))},
        "failed_samples_by_stage": dict(Counter(f["stage"] + "/" + f["kind"] for f in failed)),
        "attempt_errors_logged (retried, not necessarily final)": {f"{a}/{b}": v for (a, b), v in errs.items()},
        "option_labels_normalised_cases": sum(bool(r.get("option_labels_normalised")) for r in blind.values()),
        "usage": U, "input_tokens": tin, "output_plus_thinking_tokens": tout,
        "gateway_cost_delta": gateway_delta(out / "cost" / "gateway_snapshots.jsonl", cfg["teacher"]["model"]),
        "distributions": {
            "A_original_badcases_question_type (all input bad cases)": dist(tri_rows, "question_type"),
            "B_diagnosed_question_type (blind completed)": dist(ok, "question_type"),
            "C_candidates_question_type (student_error_candidate)": dist(cand, "question_type"),
        },
        "triage_v3": dist(tri_rows, "triage"),
        "legacy_v2_rule_triage_on_new_blind": dist([r for r in tri_rows if r["legacy_v2_rule_triage"]],
                                                   "legacy_v2_rule_triage"),
        "blind_vs_gt": rate([dict(x=r["teacher_answer"] == r["gt"]) for r in ok], "x"),
        "gt_defensible": rate([dict(x=r["gt"] in r["defensible_options"]) for r in ok], "x"),
        "student_defensible": rate([dict(x=r["student_prediction"] in r["defensible_options"]) for r in ok], "x"),
        "blind_confidence": dist(ok, "teacher_confidence"),
        "text_only_vs_gt": rate([r for r in tri_rows if r["text_only_eq_gt"] is not None], "text_only_eq_gt"),
        "language_shortcut_risk (text-only==GT with medium/high conf)": rate(tri_rows, "language_shortcut_risk"),
        "language_shortcut_risk_among_candidates": rate(cand, "language_shortcut_risk"),
        "attribution_primary (over attributed candidates)": dist(A, "primary_category"),
        "attribution_confidence": dist(A, "confidence"),
        "fine_grained_tags (cases may carry several)": {"denominator_cases": len(A), "counts": dict(fine.most_common()),
                                                         "cases_with_any_tag": sum(bool(a["fine_grained_capabilities"]) for a in A)},
        "attribution_primary_by_question_type": {q: dict(Counter(a["primary_category"] for a in A if a["question_type"] == q))
                                                 for q in sorted({a["question_type"] for a in A})},
        "old_vs_new": {
            "blind_answer_agreement (both teachers answered)": rate(both, "blind_agree"),
            "old_gt_defensible": rate([r for r in both], "old_gt_defensible"),
            "new_gt_defensible": rate([r for r in both], "new_gt_defensible"),
            "gt_support_transitions old->new": dict(Counter(f"{r['old_gt_defensible']}->{r['new_gt_defensible']}" for r in both)),
            "triage_v2rule_transitions old->new": dict(Counter(f"{r['old_triage_v2rule']}->{r['new_triage_v2rule']}"
                                                                for r in both).most_common()),
            "old_candidates": sum(r["old_triage_v2rule"] == "student_error_candidate" for r in comp_rows),
            "new_candidates_v3": len(cand),
            "candidates_in_both": sum(r["old_triage_v2rule"] == "student_error_candidate"
                                      and r["new_triage_v3"] == "student_error_candidate" for r in comp_rows),
            "attribution_primary_agreement (both attributed)": rate(
                [dict(x=r["old_primary"] == r["new_primary"]) for r in both_attr], "x"),
            "attribution_transitions old->new": dict(Counter(f"{r['old_primary']}->{r['new_primary']}"
                                                              for r in both_attr).most_common()),
            "old_attr_category_dist (old candidates)": dist([r for r in comp_rows if r["old_primary"]], "old_primary"),
            "divergent_cases": sum(r["divergent"] for r in comp_rows),
            "new_blind_cases_missing_in_old": sum(1 for r in comp_rows if r["new_blind_answer"] and not r["old_blind_answer"]),
        },
        "status_note": "Attribution labels are teacher_hypothesis, confirmed=false, human review pending. Shares are over "
                       "Student bad cases (or the stated subset), not Student capability error rates.",
    }
    write_json(out / "summary_statistics.json", S)
    print(json.dumps({k: S[k] for k in ("stage_completion", "failed_samples_by_stage", "triage_v3",
                                        "attribution_primary (over attributed candidates)", "old_vs_new")},
                     indent=1, ensure_ascii=False)[:6000])
    return S


def write_run_config(cfg, rc, out, cmd):
    p = out / "run_config.json"
    hist = read_json(p)["invocations"] if p.exists() else []
    hist.append({"time": now(), "cmd": cmd, "pid": os.getpid()})
    write_json(p, {"protocol": PROTOCOL, "teacher": {k: v for k, v in cfg["teacher"].items()},
                   "network_proxy": (cfg.get("network") or {}).get("proxy"), "media": cfg["media"],
                   "video_strategy": "original IntentBench mp4 (h264+aac) sent inline as base64; no re-encode, no frame "
                                     "subsampling by us; API default video sampling (no fps/mediaResolution override)",
                   "prompts": {s: {**v, "sha256_16": prompt_hash(v["name"])} for s, v in cfg["prompts"].items()},
                   "run": rc, "input_records": cfg["input_records"],
                   "input_sha256": sha256_file(ROOT / cfg["input_records"]), "invocations": hist})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "blind", "textonly", "attribute", "report", "all"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "teacher_diagnosis_neon.yaml"))
    ap.add_argument("--ids")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    rc = cfg["runs"][a.run]
    out = ROOT / rc["output_dir"]
    if a.cmd in ("prepare", "all"):
        cmd_prepare(cfg, rc, out, a.ids.split(",") if a.ids else None)
        if a.cmd == "prepare":
            return
    if a.cmd == "report":
        return cmd_report(cfg, rc, out)
    lock = out / "RUN.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another run is active")
    os.write(fd, f"pid={os.getpid()} started={now()} cmd={a.cmd}\n".encode())
    os.close(fd)
    try:
        write_run_config(cfg, rc, out, a.cmd)
        ctx = Ctx(cfg, rc, out)
        ctx.snap0 = ctx.meter.snapshot(f"before_{a.cmd}")
        ctx.est0 = ctx.budget.snapshot()["est_cost_usd_unverified"]
        if "model_stats" not in ctx.snap0:
            raise SystemExit(f"gateway usage snapshot failed, refusing to run without the quota guard: {ctx.snap0}")
        # attribution before text-only: if quota runs out, the weakest signal (text-only) is what is left unfinished
        for s in (["blind", "attribute", "textonly"] if a.cmd == "all" else [a.cmd]):
            print(f"=== stage {s} start {now()}", flush=True)
            if not run_stage(ctx, s):
                break
        ctx.meter.snapshot(f"after_{a.cmd}")
        print("budget:", json.dumps(ctx.budget.snapshot()), flush=True)
    finally:
        lock.unlink(missing_ok=True)
    cmd_report(cfg, rc, out)


if __name__ == "__main__":
    main()

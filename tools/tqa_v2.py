"""TQA V2 production driver (user-approved 2026-11-30). Config: configs/tqa_v2.yaml. Writes only outputs/tqa_v2/.

V2 vs V1:
  - generation prompt tqa_generate_v2: natural-language locating (no line numbers / ids / timestamps / names),
    options at the same semantic level; evidence, anchor_utts, card stay as internal metadata;
  - Student-condition blind check (student_blind_v2): ONE concatenated video with sound + question + options only;
  - code pre-check for internal references and character names (hard), stem/correct-only word overlap (review only);
  - limited automatic repair (tqa_rewrite_v2) driven by the failed checks, then full re-verification;
  - Q-only hard rule, audit (answer uniqueness, evidence, capability, ToM depth) and all V1 decide() rules unchanged.
V1 code is imported read only (tqa_pilot, gdqa_pilot); V1 prompts/configs/outputs are never written.

  python -I tools/tqa_v2.py history --approved         rewrite + verify + repair the 40 V1 valid QA
  python -I tools/tqa_v2.py batch --k 1 --approved     one new batch: select..generate, verify + repair
  python -I tools/tqa_v2.py auto --approved            history, then batches until the target or a stop rule
  python -I tools/tqa_v2.py export                     dedup, answer balancing, rlvr_train.jsonl + audit/ (offline)
  python -I tools/tqa_v2.py stats                      stats.json for the report (offline)
  python -I tools/tqa_v2.py selftest                   offline checks of the code paths (no API)
Every stage is resumable: finished attempts are read back from attempts.jsonl; Teacher calls are cached.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402
import tqa_pilot as T  # noqa: E402
import gdqa_pilot as G  # noqa: E402
from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, write_json  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.schemas import schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, Media, now  # noqa: E402

VCFG = yaml.safe_load(open(ROOT / "configs" / "tqa_v2.yaml", encoding="utf-8"))
V1_PILOT_CFG = yaml.safe_load(open(ROOT / "configs" / "tqa_pilot_v1.yaml", encoding="utf-8"))
OUT = ROOT / VCFG["root"]
VID = OUT / "videos"
PROTO = "tqa-v2"
LOCK = threading.Lock()
VLOCKS = defaultdict(threading.Lock)
V1 = {"pilot": (ROOT / "outputs" / "tqa_pilot_v1", "valid_qa_tiers_v1.jsonl", "selection_60.json"),
      "batch01": (ROOT / "outputs" / "tqa_scale_v1" / "batch_01", "valid_qa_tiers_batch01.jsonl", "selection_60.json")}
SAMPLE = ROOT / VCFG["sample_dir"]


class Stop(Exception):
    pass


# ------------------------------------------------------------------ context
def make_cfg(run):
    c = T.cfg_base()
    c["output_dir"] = VCFG["root"]
    c["shared_cache_dir"] = VCFG["root"] + "/cache"
    c["runs"] = {run: {"budget": VCFG["run_budget"]}}
    c["min_quota_remaining_usd"] = float(VCFG["min_quota_remaining_usd"])
    c["workers"] = VCFG["workers"]
    return c


class NetBreaker:
    """V2 only (2026-11-30): stops a batch while the network is down instead of burning retries.
    Counts consecutive connection/timeout failures across all worker threads; on a success the count resets. Past the
    threshold it probes DNS + the free usage endpoint once (to name the cause) and raises Stop, which aborts the stage.
    It only wraps calls: the request, model, prompts and cache keys are unchanged (name is forwarded)."""

    def __init__(self, inner, cfg, out):
        self.inner, self.cfg, self.out = inner, cfg, out
        self.name = inner.name                      # cache keys hash teacher.name; keep it identical
        self.lock = threading.Lock()
        self.streak = 0
        self.tripped = None
        self.limit = int(cfg.get("breaker_consecutive_net_errors", 24))

    def probe(self):
        """Free check of the two layers that failed on 11-30: DNS and the gateway's usage endpoint."""
        import socket
        import httpx
        from urllib.parse import urlparse
        t = self.cfg["teacher"]
        base = os.environ.get(t["base_url_env"], "")
        res = {"dns": None, "usage": None}
        try:
            res["dns"] = socket.getaddrinfo(urlparse(base).hostname, 443)[0][4][0]
        except Exception as e:  # noqa: BLE001
            res["dns"] = f"FAIL {type(e).__name__}: {e}"
        try:
            import teacher_diagnosis_v2 as V2
            _, key = V2.resolve_key(t)
            r = httpx.Client(timeout=20, trust_env=False).get(base.rstrip("/") + "/v1/usage", headers={"Authorization": f"Bearer {key}"})
            res["usage"] = r.status_code
        except Exception as e:  # noqa: BLE001
            res["usage"] = f"FAIL {type(e).__name__}: {str(e)[:120]}"
        return res

    def complete(self, req):
        if self.tripped:
            raise Stop(f"network breaker open: {self.tripped}")
        try:
            r = self.inner.complete(req)
        except Exception as e:  # noqa: BLE001 - classify, then re-raise unchanged
            if getattr(e, "kind", None) in ("connection", "timeout"):
                with self.lock:
                    self.streak += 1
                    n = self.streak
                if n >= self.limit and not self.tripped:
                    self.tripped = {"at": now(), "streak": n, "last": str(e)[:200], "probe": self.probe()}
                    append_jsonl(self.out / "net_events.jsonl", {"time": now(), "event": "breaker_tripped", **self.tripped})
                    print(f"NET BREAKER: {n} consecutive connection failures; probe={self.tripped['probe']}", flush=True)
            raise
        with self.lock:
            self.streak = 0
        return r


def force_direct(ctx):
    """V2 only (user 2026-11-30, netdiag): the local proxy 127.0.0.1:7890 drops requests that stay silent ~60 s.
    Replace the httpx clients built by gdqa_pilot.Ctx with direct clients that ignore the Windows system proxy
    (trust_env=False). Same timeout; nothing else in the request changes. Shared code and V1 configs are untouched."""
    import httpx
    mode = (VCFG.get("network") or {}).get("mode", "direct")
    if mode != "direct":
        return None
    inner = ctx.teacher
    while not hasattr(inner, "_client") and hasattr(inner, "inner"):
        inner = inner.inner
    assert hasattr(inner, "_client"), "GeminiTeacher not found under the teacher wrappers"
    timeout = float(ctx.cfg["teacher"]["timeout_s"])
    old = inner._client
    inner._client = httpx.Client(timeout=timeout, trust_env=False)
    old.close()
    if ctx.meter is not None:
        ctx.meter._c.close()
        ctx.meter._c = httpx.Client(timeout=30, trust_env=False)
    return {"teacher_proxy": None, "trust_env": inner._client._trust_env, "timeout_s": timeout,
            "meter_trust_env": ctx.meter._c._trust_env if ctx.meter is not None else None}


def discount_unbilled_dns(ctx, cfg):
    """V1's NeonBudget reserves the failed-attempt charge for every logged connection/timeout error. A getaddrinfo
    failure never reaches the gateway, so it cannot be billed; the 11-30 outage would otherwise show batch_02 $29.30
    spent against $6.37 of successful calls and trip the $40 run cap early. Subtract exactly those charges (V2 only;
    the charge formula is copied from teacher_diagnosis_v2.Budget so no shared code changes)."""
    e, out = cfg["estimate"], ctx.out
    rows = read_jsonl(out / "errors.jsonl")
    n = sum(1 for r in rows if r.get("kind") in ("connection", "timeout") and "getaddrinfo" in str(r.get("message", "")))
    if not n or ctx.budget is None:
        return 0
    charge = e["failed_attempt_charge"] * (7000 / 1e6 * float(cfg["pricing_unverified"]["price_in_per_m"])
                                           + e["out_tokens_video_call"] / 1e6 * float(cfg["pricing_unverified"]["price_out_per_m"]))
    with ctx.budget.lock:
        ctx.budget.cost = max(0.0, ctx.budget.cost - n * charge)
    append_jsonl(out / "net_events.jsonl", {"time": now(), "event": "budget_dns_discount", "n_dns_errors": n,
                                             "usd": round(n * charge, 4)})
    return {"n_dns_errors": n, "usd": round(n * charge, 4)}


class R2:
    """Minimal stand-in for tqa_pilot.Run, pointed at outputs/tqa_v2/<run>/."""
    def __init__(self, run):
        self.mock = False
        self.cfg = make_cfg(run)
        self.ctx = G.Ctx(self.cfg, run)
        self.net = force_direct(self.ctx)
        self.breaker = NetBreaker(self.ctx.teacher, self.cfg, self.ctx.out)
        self.ctx.teacher = self.breaker
        self.budget_fix = discount_unbilled_dns(self.ctx, self.cfg)
        self.out = self.ctx.out
        T.R_CFG = self.cfg
        print(f"[{run}] network: {self.net} budget_fix={self.budget_fix}", flush=True)

    def p(self, name):
        return self.out / name


_ROWS = None


def rows_by():
    global _ROWS
    if _ROWS is None:
        _ROWS = G.mintrec_rows(make_cfg("x"))
    return _ROWS


def dialogue(did):
    return G.dialogue(make_cfg("x"), rows_by(), did)


# ------------------------------------------------------------------ student videos (offline, ffmpeg)
def video(did):
    idxp = VID / f"d{did}.json"
    with LOCK:
        lk = VLOCKS[did]
    with lk:
        if idxp.exists():
            return read_json(idxp)
        VID.mkdir(parents=True, exist_ok=True)
        v = VCFG["video"]
        D = dialogue(did)
        out = VID / f"d{did}.mp4"
        norm = ["-vf", f"scale={v['width']}:{v['height']}:force_original_aspect_ratio=decrease,pad={v['width']}:{v['height']}:(ow-iw)/2:(oh-ih)/2,"
                       f"fps={v['fps']},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(v["crf"]),
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "96k"]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); parts, seg, t = [], [], 0.0
            black = td / "black.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s={v['width']}x{v['height']}:r={v['fps']}",
                            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", str(v["gap_s"]), *norm, "-shortest", str(black)], check=True)
            for i, cl in enumerate(D["clips"]):
                p = td / f"c{i:02d}.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", cl["path"], *norm, str(p)], check=True)
                dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                           capture_output=True, text=True, check=True).stdout.strip())
                if i:
                    parts.append(black); t += v["gap_s"]
                parts.append(p); seg.append({"utt": cl["utt"], "start_s": round(t, 2), "end_s": round(t + dur, 2)}); t += dur
            (td / "list.txt").write_text("".join(f"file '{x.as_posix()}'\n" for x in parts), encoding="utf-8")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(td / "list.txt"), "-c", "copy", str(out)], check=True)
        idx = {"dialogue_id": did, "video": out.name, "duration_s": round(t, 2), "segments": seg,
               "note": "internal only; never sent to the Student or the student-condition verifier"}
        write_json(idxp, idx)
        return idx


def utt_at(idx, t, tol=0.5):
    if t is None:
        return None
    for s in idx["segments"]:
        if s["start_s"] - tol <= t <= s["end_s"] + tol:
            return s["utt"]
    return None


# ------------------------------------------------------------------ code pre-checks
INTERNAL = [(r"\b(?:lines?|utterances?|utts?|clips?)\s*#?\s*\d+", "line_number"), (r"\bspeaker of\b", "speaker_of_line"),
            (r"\b[ef]\d{1,2}\b", "evidence_id"), (r"\b\d+(?:\.\d+)?\s?(?:s|sec|secs|seconds)\b", "timestamp"),
            (r"\b\d{1,2}:\d{2}\b", "timestamp")]
STOP = set("""a an the of to in on at for and or but is are was were be been being he she his her him they them their it its this that
these those what why which who whom how when while after before during as by with from into about than then there here does do did
has have had not no just so very only one two all any some each other another again ever never also can could would should will
herself himself themselves our we you your i me my scene man woman person people""".split())


def words(s):
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in re.findall(r"[a-z]+", s.lower().replace("'s", "")) if w not in STOP and len(w) > 2}


def internal_refs(text):
    return sorted({why for pat, why in INTERNAL if re.search(pat, text, re.I)})


def speaker_names(did):
    out = set()
    for r in rows_by()[did]:
        n = (r["speaker_name"] or "").strip()
        if n and "person" not in n.lower() and len(n) >= 3:
            out.add(n.lower())
    return out


def precheck(q, did, ref_stem=None):
    texts = [q["question"]] + [o["text"] for o in q["options"]]
    hard, review = [], []
    refs = internal_refs(" ".join(texts))
    if refs:
        hard.append("locate:internal_reference")
    names = sorted({n for n in speaker_names(did) for t in texts if re.search(rf"\b{re.escape(n)}\b", t, re.I)})
    if names:
        hard.append("format:character_name")
    cor = next(o["text"] for o in q["options"] if o["label"] == q["answer"])
    dis = set().union(*[words(o["text"]) for o in q["options"] if o["label"] != q["answer"]])
    only = (words(q["question"]) & words(cor)) - dis - (words(ref_stem) if ref_stem else set())
    if only:
        review.append("lexical:stem_word_only_in_correct")
    return {"hard": hard, "review": review, "internal_refs": refs, "names": names, "stem_words_only_in_correct": sorted(only)}


# ------------------------------------------------------------------ teacher calls
def student_blind(ctx, did, q, item_id):
    sys_t, user_t = load_prompt(ROOT / "prompts", "student_blind_v2")
    sch = G.schema("student_blind_v2")
    idx = video(did)
    user = fill(user_t, question=q["question"], schema=json.dumps(sch, ensure_ascii=False, indent=1),
                **{f"option_{l.lower()}": G.opt_text(q, l) for l in G.LABELS})
    r = ctx.caller().call(ctx.req("student_blind", item_id, sys_t, user, [Media("video", str(VID / idx["video"]), "video/mp4")],
                                  idx["duration_s"]), lambda d: schema_errors(sch, d), "student-blind-v2")
    return {**r.data, "cache_key": r.cache_key}


def verify(ctx, did, q, item_id):
    D = dialogue(did)
    gq = T.as_gdqa_q(q)
    res, errs = {}, []
    for key, fn in (("text_qonly", lambda: [G.text_only(ctx, D, gq, item_id, False, i) for i in range(2)]),
                    ("student_blind", lambda: student_blind(ctx, did, q, item_id)),
                    ("audit", lambda: G.audit(ctx, D, gq, item_id))):
        try:
            res[key] = fn()
        except CallFailed as e:
            res[key] = None; errs.append({"check": key, "kind": e.kind, "error": str(e)[:300]})
            if e.kind == "budget":
                raise Stop(f"budget: {e}")
    return res, errs


def card_notes(card, q):
    utts = set(q["anchor_utts"]) | {e["utt"] for e in q["evidence"]}
    out = []
    for e in card.get("entries", []):
        if e["utt"] in utts:
            out.append(f"- line {e['utt']} | {e['person']} | " + "; ".join(o["fact"] for o in e["observations"][:4]))
    for f in card.get("in_scene_facts", []):
        if f["utt"] in utts and f.get("verified"):
            out.append(f"- line {f['utt']} fact: {f['fact']}")
    return "\n".join(out[:16]) or "(none)"


def rewrite(ctx, did, card, q, mode, feedback, item_id):
    sys_t, user_t = load_prompt(ROOT / "prompts", "tqa_rewrite_v2")
    sch = G.schema("tqa_rewrite_v2")
    D = dialogue(did)
    internal_q = {k: q[k] for k in ("question", "answer", "capability", "target_category", "anchor_utts")}
    internal_q["options"] = [{"label": o["label"], "text": o["text"], "role": o["role"]} for o in q["options"]]
    internal_q["evidence"] = [{"line": e["utt"], "modality": e["modality"], "observation": e["observation"]} for e in q["evidence"]]
    system = fill(sys_t, mode=mode, feedback_rule="8. Fix every problem listed under Feedback without breaking rules 1-7.\n" if feedback else "")
    user = fill(user_t, transcript=D["transcript"], card_notes=card_notes(card, q), question_json=json.dumps(internal_q, ensure_ascii=False, indent=1),
                feedback=f"\nFeedback from checks of the current version:\n{feedback}\n" if feedback else "",
                schema=json.dumps(sch, ensure_ascii=False, indent=1))
    old = {o["label"]: o["text"] for o in q["options"]}

    def check(d):
        errs = schema_errors(sch, d)
        if errs:
            return errs
        if [o["label"] for o in d["options"]] != list("ABCD"):
            errs.append("options must be A-D in order")
        if mode == "stem_only" and any(o["text"] != old[o["label"]] for o in d["options"]):
            errs.append("mode stem_only: copy every option text unchanged")
        refs = internal_refs(d["question"] + " " + " ".join(o["text"] for o in d["options"]))
        if refs:
            errs.append(f"internal references not allowed: {refs}")
        names = [n for n in speaker_names(did) if re.search(rf"\b{re.escape(n)}\b", d["question"] + " " + " ".join(o["text"] for o in d["options"]), re.I)]
        if names:
            errs.append(f"character names not allowed: {names}")
        return errs
    r = ctx.caller().call(ctx.req("tqa_rewrite", item_id, system, user), check, "tqa-rewrite-v2")
    newq = {**q, "question": r.data["question"],
            "options": [{**o, "text": next(x["text"] for x in r.data["options"] if x["label"] == o["label"])} for o in q["options"]]}
    return newq, {"mode": mode, "locator_type": r.data["locator_type"], "rationale": r.data["rationale"], "cache_key": r.cache_key}


# ------------------------------------------------------------------ decision
def decide(q, did, ver, pre):
    D = dialogue(did)
    sb = ver.get("student_blind")
    idx = video(did)
    blind = None
    if sb:
        rel = [{"utt": u} for u in (utt_at(idx, x.get("time_s")) for x in sb["relied_on"]) if u is not None]
        blind = {"answer": sb["answer"], "confidence": sb["confidence"], "other_defensible_options": sb["other_defensible_options"],
                 "answerable_from_clips": sb["answerable_from_video"], "relied_on": rel}
    v = {"text_qonly": ver.get("text_qonly"), "text_transcript": [], "blind": blind, "audit": ver.get("audit")}
    status, hard, review, m = T.decide(q, v, D, q["target_category"])
    hard, review = set(hard) | set(pre["hard"]), set(review) | set(pre["review"])
    review.discard("verify:text_only_missing")
    m.pop("transcript_sufficient", None); m.pop("text_transcript_correct", None)
    loc = {}
    if sb:
        if sb["anchor"] != "unique":
            hard.add(f"locate:anchor_{sb['anchor']}")
        au = utt_at(idx, sb.get("anchor_time_s"), tol=1.0)
        target = set(q["anchor_utts"]) | {e["utt"] for e in q["evidence"]}
        loc = {"anchor": sb["anchor"], "anchor_time_s": sb.get("anchor_time_s"), "anchor_utt": au, "on_target": au in target if au is not None else None}
        if au is not None and au not in target:
            review.add("locate:anchor_off_target")
    complete = bool(ver.get("text_qonly")) and len(ver["text_qonly"]) == 2 and sb is not None and ver.get("audit") is not None
    if not complete:
        hard.add("verify:incomplete")
    hard, review = sorted(hard), sorted(review)
    tq = ver.get("text_qonly") or []
    valid = complete and not hard
    strict = valid and not any(r["correct"] and r["confidence"] in ("medium", "high") for r in tq)
    tier = "valid_strict" if strict else ("valid_standard" if valid else "rejected")
    return {"status": "auto_rejected" if hard else ("needs_review" if review else "auto_accepted"), "tier": tier,
            "hard": hard, "review": review, "locate": loc, "metrics": m}


def repairable(dec):
    pre = tuple(VCFG["repair"]["repairable_prefixes"])
    return bool(dec["hard"]) and "verify:incomplete" not in dec["hard"] and all(h.startswith(pre) for h in dec["hard"])


def feedback_for(dec, ver, pre):
    lines = []
    tq = ver.get("text_qonly") or []
    for h in dec["hard"]:
        if h.startswith("shortcut:"):
            hits = [r for r in tq if r["correct"]]
            lines.append(f"- A reader who saw ONLY the question and options (no video) picked the correct option in {len(hits)}/2 runs. "
                         "Their reasons: " + " | ".join(r["reason"][:300] for r in hits) +
                         "\n  Remove whatever makes it guessable: plot or episode details in the stem, wording that fits only the correct option, "
                         "or a correct option that is more specific, deeper or more socially plausible than the distractors. "
                         "Make every distractor as specific and as plausible without the video as the correct option.")
        elif h.startswith("locate:internal_reference"):
            lines.append(f"- The text contains internal references {pre['internal_refs']}; describe the moment as a viewer would.")
        elif h.startswith("format:character_name"):
            lines.append(f"- The text uses character names {pre['names']}; use visible descriptions instead.")
        elif h.startswith("locate:anchor_"):
            sb = ver.get("student_blind") or {}
            lines.append(f"- A viewer of the video could not find exactly one matching moment (result: {h.split('_', 1)[1]}). "
                         f"Their notes: {'; '.join(sb.get('issues') or [])[:400]}. Make the description pick out exactly one moment.")
        elif h.startswith("correctness:"):
            sb = ver.get("student_blind") or {}
            lines.append(f"- A careful viewer answered {sb.get('answer')} (other defensible: {sb.get('other_defensible_options')}); "
                         f"reasoning: {(sb.get('reasoning_brief') or '')[:400]}; issues: {'; '.join(sb.get('issues') or [])[:300]}. "
                         "Make the moment and the question unambiguous so only the intended answer fits; do not change which option is correct.")
        elif h.startswith("format:"):
            lines.append(f"- Format problem {h}: options must have similar length (longest at most 1.4x the shortest) and must not paraphrase each other.")
    return "\n".join(lines)


# ------------------------------------------------------------------ item processing (resumable)
def load_attempts(R):
    by = defaultdict(list)
    for a in read_jsonl(R.p("attempts.jsonl")):
        by[a["iid"]].append(a)
    for v in by.values():
        v.sort(key=lambda a: a["attempt"])
    return by


def call_incomplete(a):
    """True if the attempt did not get every check because a call failed (not a quality verdict). Budget stops excluded."""
    if a["decision"]["tier"] == "incomplete_call":
        return True
    return any(e.get("kind") != "budget" for e in (a.get("errors") or []))


def process_item(R, item, prior, max_repairs, initial):
    """initial(item) -> (q, how, meta, ver_or_None). Repairs up to max_repairs times when only repairable checks failed."""
    ctx, iid, did = R.ctx, item["iid"], item["dialogue_id"]
    atts = [a for a in prior if not call_incomplete(a)]
    card = item["card"]
    while True:
        if atts and (atts[-1]["decision"]["tier"] != "rejected" or not repairable(atts[-1]["decision"]) or atts[-1]["attempt"] >= max_repairs):
            return atts[-1]
        n = len(atts)
        try:
            if n == 0:
                q, how, meta, ver = initial(item)
            else:
                last = atts[-1]
                fb = feedback_for(last["decision"], last["verification"], last["precheck"])
                q, meta = rewrite(ctx, did, card, last["q"], "stem_and_options", fb, f"{iid}:rw{n}")
                how, ver = "repair", None
                meta["feedback"] = fb
        except CallFailed as e:
            if e.kind == "budget":
                raise Stop(str(e))
            rec = {"iid": iid, "attempt": n, "time": now(), "how": "call_failed", "error": {"kind": e.kind, "error": str(e)[:300]},
                   "decision": {"tier": "incomplete_call", "hard": ["verify:incomplete"], "review": []}}
            with LOCK:
                append_jsonl(R.p("attempts.jsonl"), rec)
            return rec
        pre = precheck(q, did, item.get("ref_stem"))
        errs = []
        if ver is None:
            if pre["hard"]:
                ver = {}                                       # skip paid checks; go straight to repair
            else:
                ver, errs = verify(ctx, did, q, T.blind_id(PROTO, iid, n))   # verifier ids carry no source/group
        dec = decide(q, did, ver, pre) if ver else {"status": "auto_rejected", "tier": "rejected", "hard": pre["hard"],
                                                    "review": pre["review"], "locate": {}, "metrics": {}}
        rec = {"protocol": PROTO, "iid": iid, "attempt": n, "time": now(), "how": how, "meta": meta, "q": q, "precheck": pre,
               "verification": ver, "errors": errs, "decision": dec, "training_eligible": False}
        if call_incomplete(rec):
            # 11-30: any failed (non-budget) check makes the attempt incomplete, even if another check already
            # rejected it; otherwise an outage freezes a repairable question as "rejected" (164:q1, 333:q1 in batch_02).
            rec["decision"]["tier"] = "incomplete_call"
        with LOCK:
            append_jsonl(R.p("attempts.jsonl"), rec)
        print(f"{iid} a{n} {how} -> {dec['tier']} {dec['hard']}", flush=True)
        if rec["decision"]["tier"] == "incomplete_call":
            return rec
        atts.append(rec)


def run_items(R, items, max_repairs, initial):
    prior = load_attempts(R)
    stop = []

    def work(it):
        if stop:
            return
        try:
            process_item(R, it, prior.get(it["iid"], []), max_repairs, initial)
        except Stop as e:
            stop.append(str(e))
    with ThreadPoolExecutor(int(VCFG["workers"])) as ex:
        list(ex.map(work, items))
    if stop:
        raise Stop(stop[0])


def final_attempts(R):
    out = {}
    for iid, atts in load_attempts(R).items():
        out[iid] = atts[-1]
    return out


# ------------------------------------------------------------------ history: 40 V1 valid QA
def v1_valid_items():
    items = []
    for b, (d, tiers, _) in V1.items():
        tv = {t["uid"]: t for t in read_jsonl(d / tiers) if t["tier"].startswith("valid")}
        gens = {g["dialogue_id"]: g for g in read_jsonl(d / "generated.jsonl")}
        cards = {c["dialogue_id"]: c["output"] for c in read_jsonl(d / "cards.jsonl")}
        for uid, t in sorted(tv.items()):
            did, qid = uid.split(":"); did = int(did)
            q = next(x for x in gens[did]["output"]["questions"] if x["qid"] == qid)
            items.append({"iid": f"h-{b}-{did}-{qid}", "source": "history", "v1_batch": b, "v1_uid": uid, "v1_tier": t["tier"],
                          "group": t["group"], "dialogue_id": did, "q_v1": q, "card": cards[did], "ref_stem": q["question"]})
    return items


def sample_reuse():
    """10 already verified rewrites (outputs/tqa_rewrite_sample_v1, read only) -> {(batch, uid): (rewrite, verification)}"""
    if not (SAMPLE / "rewrites.json").exists():
        return {}
    rw = {(x["batch"], x["uid"]): x for x in read_json(SAMPLE / "rewrites.json")["items"]}
    res = defaultdict(dict)
    for r in read_jsonl(SAMPLE / "verify_run" / "results.jsonl"):
        if not r["error"]:
            res[(r["batch"], r["uid"])][r["kind"]] = r["result"]
    out = {}
    for k, x in rw.items():
        r = res.get(k, {})
        if all(kk in r for kk in ("qonly_rw", "sblind_rw", "audit_rw")):
            out[k] = (x, {"text_qonly": r["qonly_rw"], "student_blind": r["sblind_rw"], "audit": r["audit_rw"]})
    return out


def cmd_history(a):
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    R = R2("history")
    items = v1_valid_items()
    write_json(R.p("items.json"), [{k: v for k, v in it.items() if k not in ("card",)} for it in items])
    reuse = sample_reuse()
    R.ctx.snapshot("history_start")

    def initial(it):
        k = (it["v1_batch"], it["v1_uid"])
        if k in reuse:
            x, ver = reuse[k]
            return {**it["q_v1"], "question": x["rewrite"]}, "reused_sample_v1", {"locator_type": x["locator_type"], "source": str(SAMPLE)}, ver
        opt_refs = internal_refs(" ".join(o["text"] for o in it["q_v1"]["options"]))
        mode = "stem_and_options" if opt_refs else "stem_only"     # 2 V1 questions cite lines inside options
        q, meta = rewrite(R.ctx, it["dialogue_id"], it["card"], it["q_v1"], mode, "", f"{it['iid']}:rw0")
        return q, "rewrite", meta, None
    try:
        run_items(R, items, int(VCFG["repair"]["history_attempts"]), initial)
    finally:
        R.ctx.snapshot("history_end")
    fa = final_attempts(R)
    c = Counter(fa[i["iid"]]["decision"]["tier"] for i in items if i["iid"] in fa)
    print("history final tiers", dict(c))
    return c


# ------------------------------------------------------------------ new batches
def used_dialogues():
    used = set(V1_PILOT_CFG["exclude_dialogues"])
    for b, (d, _, sel) in V1.items():
        used |= {x["dialogue_id"] for x in read_json(d / sel)["selected"]}
    b1 = ROOT / "outputs" / "tqa_scale_v1" / "batch_01" / "selection_60.json"
    used |= {x["dialogue_id"] for x in read_json(b1)["selected"]}
    for p in sorted(OUT.glob("batch_*/selection_60.json")):
        used |= {x["dialogue_id"] for x in read_json(p)["selected"]}
    return used


def set_pcfg(k, R):
    T.PCFG = {**V1_PILOT_CFG, "output_dir": str(R.out.relative_to(ROOT)).replace("\\", "/"), "seed": VCFG["batch"]["seed_base"] + k,
              "n_annotate": VCFG["batch"]["n_annotate"], "workers": VCFG["workers"],
              "max_questions_per_dialogue": VCFG["batch"]["max_questions_per_dialogue"]}


def assign_targets(R):
    sel = {x["dialogue_id"]: x for x in read_json(R.p("selection_60.json"))["selected"]}
    ann = {r["dialogue_id"]: r["output"] for r in read_jsonl(R.p("text_annot.jsonl"))}
    rows = []
    for did, an in sorted(ann.items()):
        s = T.scores(an, sel[did]); rows.append({"dialogue_id": did, **s})
    rng = random.Random(VCFG["batch"]["seed_base"] + 7)
    rng.shuffle(rows)
    g = {"T1_v2": [], "T2_v2": []}
    share = VCFG["batch"]["t2_share"]
    for r in rows:
        e1, e2 = r["T1"]["eligible"], r["T2"]["eligible"]
        n = len(g["T1_v2"]) + len(g["T2_v2"])
        if e1 and e2:
            g["T2_v2" if len(g["T2_v2"]) < share * (n + 1) else "T1_v2"].append(r["dialogue_id"])
        elif e2:
            g["T2_v2"].append(r["dialogue_id"])
        elif e1:
            g["T1_v2"].append(r["dialogue_id"])
    write_json(R.p("ranking.json"), {"time": now(), "groups": {k: sorted(v) for k, v in g.items()}, "rows": rows,
                                     "note": "V2: no T3, no targeted/random split; T1/T2 by eligibility, balanced"})
    print("assigned", {k: len(v) for k, v in g.items()}, "of", len(rows), flush=True)


def generate_v2(R):
    grp = T.group_of(R)
    cards = {r["dialogue_id"]: r for r in read_jsonl(R.p("cards.jsonl"))}
    sys_t, user_t = G.prompt("tqa_generate_v2")
    sch = G.schema("tqa_qa_v1")
    n_q = int(VCFG["batch"]["max_questions_per_dialogue"])
    outp = R.p("generated.jsonl")
    done = {r["dialogue_id"] for r in read_jsonl(outp)}

    def work(did):
        if did in done or did not in cards:
            return
        card = cards[did]["output"]; tgt = T.target_of(grp[did])
        if card["scene_verdict"] != "usable" and not any(f["verified"] for f in card["in_scene_facts"]):
            with LOCK:
                append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "group": grp[did], "target": tgt,
                                    "skipped_before_generation": True, "reason": card["skip_reason"],
                                    "output": {"questions": [], "skipped": [{"slot": i, "reason": "card: " + card["skip_reason"]} for i in range(1, n_q + 1)]}})
            return
        D = dialogue(did)
        tlabel = {"T1": "T1_answer_alignment", "T2": "T2_cross_turn"}[tgt]
        system = fill(sys_t, max_q=n_q, target=tlabel, target_block=T.TARGET_BLOCKS[tgt])
        user = fill(user_t, dialogue_id=did, n_clips=len(D["clips"]), clip_total_s=D["total_s"], transcript=D["transcript"],
                    card=json.dumps(card, ensure_ascii=False, indent=1), schema=json.dumps(sch, ensure_ascii=False))
        try:
            r = R.ctx.caller().call(R.ctx.req("tqa_generate", f"g{did}", system, user, D["media"], D["total_s"]),
                                    T.gen_check(sch, D, n_q, card, tgt), "tqa-gen-v2")
        except CallFailed as e:
            with LOCK:
                append_jsonl(R.p("failed.jsonl"), {"time": now(), "stage": "generate", "id": did, "kind": e.kind, "error": str(e)[:300]})
            if e.kind == "budget":
                raise Stop(str(e))
            return
        with LOCK:
            append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "group": grp[did], "target": tgt,
                                "skipped_before_generation": False, "model": r.model, "cache_key": r.cache_key, "usage": r.usage,
                                "output": r.data, **G.STATUS})
        print(f"gen {did} {grp[did]} q={len(r.data['questions'])}", flush=True)
    with ThreadPoolExecutor(int(VCFG["workers"])) as ex:
        list(ex.map(work, sorted(grp)))


def batch_items(R):
    cards = {r["dialogue_id"]: r["output"] for r in read_jsonl(R.p("cards.jsonl"))}
    items = []
    for g in read_jsonl(R.p("generated.jsonl")):
        for q in g["output"]["questions"]:
            items.append({"iid": f"n-{R.out.name}-{g['dialogue_id']}-{q['qid']}", "source": "new", "batch": R.out.name, "group": g["group"],
                          "dialogue_id": g["dialogue_id"], "q_gen": q, "card": cards[g["dialogue_id"]]})
    return items


def cmd_batch(a):
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    run = f"batch_{a.k:02d}"
    R = R2(run)
    set_pcfg(a.k, R)
    if not R.p("selection_60.json").exists():
        T.PCFG["exclude_dialogues"] = sorted(used_dialogues())
        T.cmd_select(R, argparse.Namespace(no_fp=False))
    ns = argparse.Namespace(approved=True)
    try:
        T.cmd_annotate(R, ns)
        if not R.p("ranking.json").exists():
            assign_targets(R)
        elif not any(read_json(R.p("ranking.json")).get("groups", {}).values()):
            # the annotate stage failed before ranking on 11-30 and wrote an empty ranking; keep that file as
            # evidence (renamed, never deleted) and rebuild so a resumed batch is not stuck with 0 dialogues.
            old = R.p(f"ranking.empty_{now().replace(':', '')}.json")
            os.replace(R.p("ranking.json"), old)
            print(f"rebuild empty ranking; previous kept at {old.name}", flush=True)
            assign_targets(R)
        T.cmd_cards(R, ns)
        R.ctx.snapshot("generate_start")
        generate_v2(R)
        R.ctx.snapshot("generate_end")
        items = batch_items(R)

        def initial(it):
            return it["q_gen"], "generated", {}, None
        R.ctx.snapshot("verify_start")
        run_items(R, items, int(VCFG["repair"]["new_attempts"]), initial)
    finally:
        R.ctx.snapshot("batch_end")
    fa = final_attempts(R)
    c = Counter(fa[i["iid"]]["decision"]["tier"] for i in items if i["iid"] in fa)
    print(run, "questions", len(items), "final tiers", dict(c), flush=True)
    return len(items), c


# ------------------------------------------------------------------ auto loop
def valid_counts():
    tot = {"history": 0, "new": 0}
    for d in [OUT / "history"] + sorted(OUT.glob("batch_*")):
        if not (d / "attempts.jsonl").exists():
            continue
        last = {}
        for a in read_jsonl(d / "attempts.jsonl"):
            if a["iid"] not in last or a["attempt"] >= last[a["iid"]]["attempt"]:
                last[a["iid"]] = a
        n = sum(x["decision"]["tier"].startswith("valid") for x in last.values())
        tot["history" if d.name == "history" else "new"] += n
    return tot


def unresolved_calls(d):
    """Batch health from API success, not from data quality (2026-11-30): dialogues selected but not annotated, carded
    but not generated, plus questions whose checks never completed. share = worst of the dialogue share and the
    question share, so a verify-stage outage and an annotate-stage outage both trip the same stop rule."""
    sel = read_json(d / "selection_60.json")["selected"] if (d / "selection_60.json").exists() else []
    n_sel = len(sel)
    ann = {r["dialogue_id"] for r in read_jsonl(d / "text_annot.jsonl")}
    rk = d / "ranking.json"
    assigned = {x for v in read_json(rk)["groups"].values() for x in v} if rk.exists() else set()
    carded = {r["dialogue_id"] for r in read_jsonl(d / "cards.jsonl")}
    gen = {r["dialogue_id"] for r in read_jsonl(d / "generated.jsonl")}
    last = {}
    for x in read_jsonl(d / "attempts.jsonl"):
        if x["iid"] not in last or x["attempt"] >= last[x["iid"]]["attempt"]:
            last[x["iid"]] = x
    inc = sum(x["decision"]["tier"] == "incomplete_call" for x in last.values())
    a_miss, c_miss, g_miss = n_sel - len(ann), len(assigned - carded), len(carded - gen)
    n_q = len(last)
    share = max((a_miss + c_miss + g_miss) / max(1, n_sel), inc / max(1, n_q))
    return {"selected": n_sel, "annot_missing": a_miss, "assigned": len(assigned), "card_missing": c_miss, "gen_missing": g_miss,
            "questions": n_q, "verify_incomplete": inc, "share": round(share, 3)}


def cmd_progress(_a):
    """Read only: per-run stage counts, unresolved calls, recent errors, spend. No API calls."""
    from datetime import datetime, timedelta, timezone
    cut = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    tot_list = 0.0
    for d in [OUT / "history"] + sorted(OUT.glob("batch_*")):
        if not d.is_dir():
            continue
        last = {}
        for x in read_jsonl(d / "attempts.jsonl"):
            if x["iid"] not in last or x["attempt"] >= last[x["iid"]]["attempt"]:
                last[x["iid"]] = x
        tiers = dict(Counter(x["decision"]["tier"] for x in last.values()))
        errs = [e for e in read_jsonl(d / "errors.jsonl") if e["time"] >= cut]
        c = cost_of(d); tot_list += c["list_local"]
        line = f"{d.name:9} tiers={tiers}"
        if d.name != "history":
            line += (f" annot={sum(1 for _ in read_jsonl(d / 'text_annot.jsonl'))} cards={sum(1 for _ in read_jsonl(d / 'cards.jsonl'))}"
                     f" gen_dialogues={sum(1 for _ in read_jsonl(d / 'generated.jsonl'))} unresolved={unresolved_calls(d)}")
        line += f" errors_last30min={dict(Counter(e['kind'] for e in errs))} list=${c['list_local']:.2f}"
        print(line)
    vc = valid_counts()
    print(f"VALID history={vc['history']} new={vc['new']} total={vc['history'] + vc['new']} "
          f"(target total>={VCFG['target_valid_total']}, new>={VCFG['target_valid_new']})  V2 list spend ${tot_list:.2f}")
    log = OUT / "auto_log.jsonl"
    if log.exists():
        print("last auto events:", [r["event"] for r in list(read_jsonl(log))[-4:]])


def cmd_auto(a):
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    log = OUT / "auto_log.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        cmd_history(a)
        low = 0
        for k in range(1, int(VCFG["max_batches"]) + 1):
            vc = valid_counts()
            append_jsonl(log, {"time": now(), "event": "before_batch", "k": k, **vc})
            if vc["history"] + vc["new"] >= VCFG["target_valid_total"] and vc["new"] >= VCFG["target_valid_new"]:
                append_jsonl(log, {"time": now(), "event": "target_reached", **vc}); print("TARGET REACHED", vc); return
            n, c = cmd_batch(argparse.Namespace(k=k, approved=True))
            dec = {t: v for t, v in c.items() if t != "incomplete_call"}
            n_dec = sum(dec.values())
            inc = c.get("incomplete_call", 0)
            un = unresolved_calls(OUT / f"batch_{k:02d}")
            # low yield is a DATA verdict: only decided questions count. An outage must never be read as bad quality.
            rate = sum(v for t, v in dec.items() if t.startswith("valid")) / max(1, n_dec)
            low = low + 1 if (n_dec >= 10 and rate < VCFG["stop"]["min_valid_rate"]) else 0
            append_jsonl(log, {"time": now(), "event": "batch_done", "k": k, "questions": n, "tiers": dict(c),
                               "decided": n_dec, "incomplete_call": inc, "valid_rate_over_decided": round(rate, 3),
                               "unresolved_calls": un})
            if inc > float(VCFG["stop"].get("max_unresolved_call_share", 0.2)) * max(1, n):
                append_jsonl(log, {"time": now(), "event": "stop_api_failure", "k": k, "incomplete_call": inc, "questions": n, **un})
                print("STOP: API failure, not low yield", {"incomplete_call": inc, "questions": n}); return
            # systemic API failure: do not open a new batch (it would consume 100 more dialogues of the pool)
            # while this one still has many dialogues/questions that never got a successful call; rerun to retry them first.
            if un["share"] > float(VCFG["stop"].get("max_unresolved_call_share", 0.2)):
                append_jsonl(log, {"time": now(), "event": "stop_unresolved_calls", "k": k, **un})
                print("STOP: unresolved calls", un); return
            if low >= VCFG["stop"]["consecutive_low_batches"]:
                append_jsonl(log, {"time": now(), "event": "stop_low_yield", "k": k, "rate": round(rate, 3), "decided": n_dec})
                print("STOP: low yield over decided questions", {"rate": round(rate, 3), "decided": n_dec}); return
        vc = valid_counts()
        append_jsonl(log, {"time": now(), "event": "max_batches", **vc})
        if vc["history"] + vc["new"] >= VCFG["target_valid_total"] and vc["new"] >= VCFG["target_valid_new"]:
            print("TARGET REACHED", vc)
        else:
            print("STOP: max batches", vc)
    except (Stop, SystemExit) as e:
        append_jsonl(log, {"time": now(), "event": "stopped", "reason": str(e)[:300], **valid_counts()})
        print("STOPPED:", e)


# ------------------------------------------------------------------ export (offline)
def all_final():
    out = []
    for d in [OUT / "history"] + sorted(OUT.glob("batch_*")):
        if not (d / "attempts.jsonl").exists():
            continue
        meta = {}
        if d.name == "history":
            meta = {x["iid"]: x for x in read_json(d / "items.json")}
        last, n_att = {}, Counter()
        for a in read_jsonl(d / "attempts.jsonl"):
            n_att[a["iid"]] += 1
            if a["iid"] not in last or a["attempt"] >= last[a["iid"]]["attempt"]:
                last[a["iid"]] = a
        grp = {}
        if (d / "generated.jsonl").exists():
            for g in read_jsonl(d / "generated.jsonl"):
                grp[g["dialogue_id"]] = g["group"]
        for iid, a in last.items():
            did = int(iid.split("-")[-2])
            out.append({"run": d.name, "iid": iid, "dialogue_id": did, "final": a, "n_attempts": n_att[iid],
                        "meta": meta.get(iid, {"group": grp.get(did)})})
    return out


def fingerprint_status():
    st = {}
    for b, (d, _, sel) in V1.items():
        for x in read_json(d / sel)["selected"]:
            st[x["dialogue_id"]] = (x.get("fingerprint_status"), x.get("clip_coverage"))
    for p in OUT.glob("batch_*/selection_60.json"):
        for x in read_json(p)["selected"]:
            st[x["dialogue_id"]] = (x.get("fingerprint_status"), x.get("clip_coverage"))
    return st


def cmd_export(_a):
    rows = all_final()
    ibt = G.IBText(make_cfg("x"))
    fps = fingerprint_status()
    valid = [r for r in rows if r["final"]["decision"]["tier"].startswith("valid")]
    valid.sort(key=lambda r: (r["run"] != "history", r["iid"]))
    kept, dup = [], []
    for r in valid:
        q = r["final"]["q"]
        w = words(q["question"] + " " + G.opt_text(q, q["answer"]))
        hit = next((k for k in kept if len(w & k[1]) / max(1, len(w | k[1])) > VCFG["dedup_jaccard"]), None)
        (dup.append({"iid": r["iid"], "dup_of": hit[0]["iid"]}) if hit else kept.append((r, w)))
    kept = [k[0] for k in kept]
    rng = random.Random(VCFG["export_seed"])
    letters = list("ABCD") * (len(kept) // 4 + 1)
    rng.shuffle(letters)
    ex = OUT / "export"; (ex / "audit").mkdir(parents=True, exist_ok=True)
    train, leak_rows = [], []
    for i, r in enumerate(kept):
        a, q, did = r["final"], r["final"]["q"], r["dialogue_id"]
        tgt = letters[i]
        dis = [o for o in q["options"] if o["label"] != q["answer"]]
        rng.shuffle(dis)
        cor = next(o for o in q["options"] if o["label"] == q["answer"])
        order = dis[:]; order.insert("ABCD".index(tgt), cor)
        opts = {l: o["text"] for l, o in zip("ABCD", order)}
        perm = {l: o["label"] for l, o in zip("ABCD", order)}
        ng = ibt.hits([q["question"]] + [o["text"] for o in q["options"]])
        fp = fps.get(did, (None, None))
        show = rows_by()[did][0]["Source"]
        idx = video(did)
        rid = f"tqa2-{r['run']}-{did:04d}-{q['qid']}"
        rec = {"id": rid, "media": {"video": f"{VCFG['root']}/videos/{idx['video']}", "duration_s": idx["duration_s"]},
               "prompt": {"question": q["question"], "options": opts}, "answer": tgt, "answer_text": cor["text"],
               "labels": {"target_category": q["target_category"], "capability": q["capability"], "source": "history" if r["run"] == "history" else "new",
                          "run": r["run"], "show": show, "group": (r["meta"] or {}).get("group")},
               "split": "rl_train", "quality_tier": a["decision"]["tier"], "audit_ref": f"audit/{rid}.json",
               "leak_check": {"fingerprint": fp[0], "clip_coverage": fp[1], "intentbench_ngram_hits": ng},
               "auto_qc_passed": True, "human_spot_check": "not_done", "training_eligible": False}
        train.append(rec)
        write_json(ex / "audit" / f"{rid}.json", {
            "id": rid, "iid": r["iid"], "dialogue_id": did, "option_permutation_new_to_internal": perm,
            "internal_question": q, "anchor_utts": q["anchor_utts"],
            "anchor_time_s": [s for s in idx["segments"] if s["utt"] in q["anchor_utts"]],
            "card_entries": q.get("card_entries"), "evidence": q["evidence"], "cot": q["cot"],
            "attempt": a["attempt"], "how": a["how"], "rewrite_meta": a.get("meta"), "precheck": a["precheck"],
            "verification": a["verification"], "decision": a["decision"], "v1_source": (r["meta"] or {}).get("v1_uid"),
            "teacher_model": "gemini-3.8-flash", "prompts": ["tqa_generate_v2" if r["run"] != "history" else "tqa_generate_v1+tqa_rewrite_v2",
                                                             "gdqa_text_v1", "student_blind_v2", "gdqa_audit_v1"]})
        leak_rows.append({"id": rid, **rec["leak_check"]})
    with open(ex / "rlvr_train.jsonl", "w", encoding="utf-8") as f:
        for t in train:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    write_json(ex / "export_summary.json", {"time": now(), "n_valid_before_dedup": len(valid), "n_exported": len(train), "duplicates": dup,
                                            "answer_letters": dict(Counter(t["answer"] for t in train)),
                                            "leak": {"fingerprint": dict(Counter(str(x["fingerprint"]) for x in leak_rows)),
                                                     "intentbench_ngram_any": sum(bool(x["intentbench_ngram_hits"]) for x in leak_rows)}})
    print("exported", len(train), "dups", len(dup), Counter(t["answer"] for t in train))


# ------------------------------------------------------------------ stats (offline)
def cost_of(d):
    lst = 0.0; n = 0; byt = Counter(); byc = defaultdict(float)
    for r in read_jsonl(d / "requests.jsonl"):
        u = r.get("usage") or {}
        c = ((u.get("input_tokens") or 0) * 0.75 + ((u.get("output_tokens") or 0) + (u.get("thinking_tokens") or 0)) * 3.75) / 1e6
        lst += c; n += 1; byt[r["task"]] += 1; byc[r["task"]] += c
    snaps = [s for s in read_jsonl(d / "cost" / "gateway_snapshots.jsonl") if "model_stats" in s] if (d / "cost" / "gateway_snapshots.jsonl").exists() else []
    f = lambda s, k: sum(x[k] for x in s["model_stats"] if "gemini-3.8-flash" in x["model"])  # noqa: E731
    gw = None
    if len(snaps) >= 2:
        gw = {"requests": f(snaps[-1], "requests") - f(snaps[0], "requests"), "list": round(f(snaps[-1], "cost") - f(snaps[0], "cost"), 4),
              "actual": round(f(snaps[-1], "actual_cost") - f(snaps[0], "actual_cost"), 4),
              "quota_first": (snaps[0].get("quota") or {}).get("remaining"), "quota_last": (snaps[-1].get("quota") or {}).get("remaining")}
    return {"requests": n, "list_local": round(lst, 4), "by_task": {k: [byt[k], round(byc[k], 4)] for k in byt}, "gateway_flash": gw}


def cmd_stats(_a):
    rows = all_final()
    S = {"time": now(), "runs": {}}
    for run in sorted({r["run"] for r in rows}):
        R_ = [r for r in rows if r["run"] == run]
        d = OUT / run
        atts = list(read_jsonl(d / "attempts.jsonl"))
        first = {}
        for a in atts:
            if a["iid"] not in first or a["attempt"] < first[a["iid"]]["attempt"]:
                first[a["iid"]] = a
        tiers = Counter(r["final"]["decision"]["tier"] for r in R_)
        first_valid = sum(a["decision"]["tier"].startswith("valid") for a in first.values())
        rep = [r for r in R_ if r["n_attempts"] > 1]
        rep_ok = sum(r["final"]["decision"]["tier"].startswith("valid") for r in rep)
        st = {"items": len(R_), "final_tiers": dict(tiers), "valid": sum(v for k, v in tiers.items() if k.startswith("valid")),
              "first_attempt_valid": first_valid, "repaired_items": len(rep), "repair_success": rep_ok,
              "first_attempt_hard": dict(Counter(h for a in first.values() for h in a["decision"]["hard"])),
              "final_hard": dict(Counter(h for r in R_ for h in r["final"]["decision"]["hard"])),
              "final_review": dict(Counter(h for r in R_ for h in r["final"]["decision"]["review"])),
              "how_first": dict(Counter(a["how"] for a in first.values())),
              "capability_valid": dict(Counter(r["final"]["q"]["capability"] for r in R_ if r["final"]["decision"]["tier"].startswith("valid"))),
              "target_valid": dict(Counter(r["final"]["q"]["target_category"] for r in R_ if r["final"]["decision"]["tier"].startswith("valid"))),
              "locate_valid": dict(Counter(str((r["final"]["decision"].get("locate") or {}).get("on_target")) for r in R_ if r["final"]["decision"]["tier"].startswith("valid"))),
              "cost": cost_of(d)}
        if run == "history":
            st["by_v1_batch"] = dict(Counter((r["meta"].get("v1_batch"), r["final"]["decision"]["tier"]) for r in R_))
            st["by_v1_batch"] = {f"{k[0]}/{k[1]}": v for k, v in st["by_v1_batch"].items()}
        else:
            if (d / "selection_60.json").exists():
                st["selected"] = len(read_json(d / "selection_60.json")["selected"])
                st["fingerprint"] = read_json(d / "selection_60.json")["fingerprint_summary"]
            st["annotated"] = sum(1 for _ in read_jsonl(d / "text_annot.jsonl"))
            st["assigned"] = {k: len(v) for k, v in read_json(d / "ranking.json")["groups"].items()} if (d / "ranking.json").exists() else None
            st["carded"] = sum(1 for _ in read_jsonl(d / "cards.jsonl"))
            gens = list(read_jsonl(d / "generated.jsonl"))
            st["generated_dialogues"] = len(gens); st["questions"] = sum(len(g["output"]["questions"]) for g in gens)
            st["failed_calls"] = dict(Counter(f"{x['stage']}:{x['kind']}" for x in read_jsonl(d / "failed.jsonl")))
            fq = [a for a in first.values()]
            st["first_precheck_internal_ref"] = sum("locate:internal_reference" in a["precheck"]["hard"] for a in fq)
        S["runs"][run] = st
    if (OUT / "export" / "export_summary.json").exists():
        S["export"] = read_json(OUT / "export" / "export_summary.json")
    write_json(OUT / "stats.json", S)
    print(json.dumps({k: {kk: v[kk] for kk in ("items", "valid", "first_attempt_valid", "repaired_items", "repair_success")} for k, v in S["runs"].items()}, indent=1))


# ------------------------------------------------------------------ selftest (offline)
def cmd_selftest(_a):
    q = {"question": "When the man in the suit speaks in line 15, what does he mean?", "answer": "A",
         "options": [{"label": "A", "text": "He reassures Glenn about it"}, {"label": "B", "text": "x y z"}, {"label": "C", "text": "x"}, {"label": "D", "text": "y"}]}
    p = precheck(q, 121)
    assert "locate:internal_reference" in p["hard"] and "format:character_name" in p["hard"], p
    q2 = {**q, "question": "Near the end, the man in the suit says she will be fine. Why, after waiting in line for 3 hours?",
          "options": [{"label": "A", "text": "He wants to reassure the hostess"}] + q["options"][1:]}
    p2 = precheck(q2, 121)
    assert not p2["hard"], p2
    assert internal_refs("at 12.5 s she") and not internal_refs("three ounces of yellow") and not internal_refs("2 people died")
    assert repairable({"hard": ["shortcut:question_options_only"]}) and not repairable({"hard": ["tom:capability_mismatch"]})
    assert not repairable({"hard": ["shortcut:question_options_only", "evidence:claim_unsupported"]})
    items = v1_valid_items(); reuse = sample_reuse()
    assert len(items) == 40, len(items)
    assert len(reuse) == 10 and all((i["v1_batch"], i["v1_uid"]) in {(it["v1_batch"], it["v1_uid"]) for it in items} for i in [{"v1_batch": k[0], "v1_uid": k[1]} for k in reuse])
    print("used dialogues", len(used_dialogues()))
    print("SELFTEST ok: precheck, repairable, 40 history items, 10 reusable samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["history", "batch", "auto", "export", "stats", "selftest", "progress"])
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--approved", action="store_true")
    a = ap.parse_args()
    if a.cmd == "batch":
        try:
            return cmd_batch(a)
        except Stop as e:
            append_jsonl(OUT / "auto_log.jsonl", {"time": now(), "event": "stopped", "cmd": f"batch {a.k}", "reason": str(e)[:300], **valid_counts()})
            print("STOPPED:", e); raise SystemExit(2)
    {"history": cmd_history, "batch": cmd_batch, "auto": cmd_auto, "export": cmd_export, "stats": cmd_stats, "selftest": cmd_selftest,
     "progress": cmd_progress}[a.cmd](a)


if __name__ == "__main__":
    main()

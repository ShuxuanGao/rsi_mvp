"""Global diagnosis-guided QA pilot (Task A): Baseline (free) vs Global (diagnosis-guided) generation on MIntRec2.0 train.

Both arms use the same dialogues, the same Teacher (configs/gdqa_pilot_v1.yaml), the same generator skeleton
(prompts/gdqa_generate_v1.md; only {arm_block} differs) and the same verifiers and decision rules.

Offline stages (no API):
  python tools/gdqa_pilot.py select              recompute the dialogue list from the rule, assert it equals the config
  python tools/gdqa_pilot.py leakcheck           frame fingerprints of every clip vs IntentBench (reuses leak_check_v1)
  python tools/gdqa_pilot.py estimate            call count and list-price estimate per run
  python tools/gdqa_pilot.py selftest            whole pipeline with a mock Teacher -> outputs/gdqa_pilot_v1/mock_selftest
API stages (refuse to run without --approved; hard budget caps from the config):
  python tools/gdqa_pilot.py run --run smoke --approved
  python tools/gdqa_pilot.py run --run pilot --approved
Scoring is offline and re-runnable:
  python tools/gdqa_pilot.py score --run smoke

Nothing in the existing pipeline, prompts or outputs is modified. Every row: teacher_hypothesis, human_review_status=pending,
training_eligible=false. IntentBench is read only for the leak check; no IntentBench video or question is a generation input.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import yaml  # noqa: E402

from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, write_json  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.schemas import load_schema, schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, Media, MockTeacher, Request, now  # noqa: E402

CFG_PATH = ROOT / "configs" / "gdqa_pilot_v1.yaml"
PROTOCOL = "gdqa-pilot-v1"
LABELS = "ABCD"
STATUS = {"teacher_status": "teacher_hypothesis", "human_review_status": "pending", "training_eligible": False}


def load_cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------ dialogues
def mintrec_rows(cfg):
    rows = list(csv.DictReader(open(Path(cfg["mintrec_audit"]) / "merged_annotations.csv", encoding="utf-8-sig")))
    by = defaultdict(list)
    for r in rows:
        by[int(r["Dialogue_id"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["Utterance_id"]))
    return by


def dialogue(cfg, by, did):
    us = by[did]
    assert all(u["split"] == "train" for u in us), f"d{did}: train split only"
    lines, clips, prev_end = [], [], None
    for u in us:
        s, e = float(u["start_s"] or 0), float(u["end_s"] or 0)
        p = Path(cfg["mintrec_root"]) / u["video_dirs"] / u["video_file"]
        clips.append({"utt": int(u["Utterance_id"]), "speaker": u["speaker_name"], "text": u["Text"], "label": u["Label"],
                      "path": str(p), "dur": float(u["video_dur_s"] or 0), "start_s": s, "end_s": e,
                      "gap_before": None if prev_end is None else round(s - prev_end, 2),
                      "ts": f"{u['Start_timestamp']}-{u['End_timestamp']}"})
        prev_end = e
    for i, c in enumerate(clips):
        c["gap_after"] = clips[i + 1]["gap_before"] if i + 1 < len(clips) else None
        g = "" if c["gap_before"] is None else f"{c['gap_before']:+.2f}s"
        lines.append(f"{c['utt']} | {c['ts']} | {g} | {c['speaker']} | {c['text']}")
    media = [Media("video", c["path"], "video/mp4", label=f"Clip for line {c['utt']} | speaker {c['speaker']} | "
                                                         f"episode {c['ts']}") for c in clips]
    return {"id": did, "source": us[0]["Source"], "clips": clips, "transcript": "\n".join(lines), "media": media,
            "total_s": round(sum(c["dur"] for c in clips), 2), "mb": sum(os.path.getsize(c["path"]) for c in clips) / 1e6}


def cmd_select(cfg, a):
    s = cfg["select"]
    pre = read_json(cfg["mintrec_prereview"])["dialogues"]
    picked, rows = [], []
    for x in read_jsonl(cfg["mintrec_candidates"]):
        mg = max([m["seconds"] for m in x["missing_intervals"]] or [0])
        mb = sum(os.path.getsize(u["video_path"]) for u in x["utterances"]) / 1e6
        tier = (pre.get(str(x["dialogue_id"])) or {}).get("provisional_tier")
        why = [n for n, bad in (("split", x["split"] != s["split"]), ("coverage", x["coverage"] < s["min_coverage"]),
                                ("max_gap", mg > s["max_gap_s"]), ("clip_total", x["clip_total_s"] > s["max_clip_total_s"]),
                                ("n_utt", x["n_utterances"] > s["max_utterances"]), ("request_mb", mb > s["max_request_mb"]),
                                ("prereview_tier", tier in s["exclude_prereview_tier"])) if bad]
        rows.append({"dialogue_id": x["dialogue_id"], "source": x["source"], "n_utt": x["n_utterances"],
                     "clip_total_s": x["clip_total_s"], "coverage": x["coverage"], "max_gap_s": mg, "request_mb": round(mb, 1),
                     "prereview_tier": tier, "entry_points": sorted({e["type"] for e in x["tom_entry_points"]}),
                     "excluded_by": why})
        if not why:
            picked.append(x["dialogue_id"])
    out = ROOT / cfg["output_dir"]
    write_json(out / "selection.json", {"protocol": PROTOCOL, "time": now(), "rule": s, "picked": picked, "rows": rows})
    print("picked", len(picked), picked)
    assert s["min_dialogues"] <= len(picked) <= s["max_dialogues"], "selection size outside 10-20"
    assert picked == cfg["dialogues"], f"config dialogues {cfg['dialogues']} != rule result {picked}"


# ------------------------------------------------------------ leak checks (offline)
def cmd_leakcheck(cfg, a):
    import numpy as np
    import leak_check_v1 as L
    by = mintrec_rows(cfg)
    ib = L.load("ib")
    hits, n_fp, short, n = [], 0, 0, 0
    for did in cfg["dialogues"]:
        for c in dialogue(cfg, by, did)["clips"]:
            n += 1
            fp = L.fp_video(c["path"])
            if len(fp["hashes"]) < 2:
                short += 1
                continue
            n_fp += 1
            h = np.unpackbits(np.array(fp["hashes"], dtype=np.uint8), axis=1)[:, :144].astype(np.uint8)
            arr = {"bits": h, "col": np.array(fp["colours"], dtype=np.int16)}
            old = L.MIN_RUN
            L.MIN_RUN = 2
            try:
                for oid, b in ib.items():
                    run, off, start, dist, motion = L.best_run(arr, b)
                    if run >= 2:
                        hits.append({"dialogue_id": did, "utt": c["utt"], "intentbench": oid, "run_s": run,
                                     "mean_hamming": round(dist, 1), "motion_bits": round(motion, 1)})
            finally:
                L.MIN_RUN = old
    ib_sources = Counter(q.get("source") for q in json.load(open(cfg["intentbench_qa"], encoding="utf-8")))
    res = {"time": now(), "dialogues": cfg["dialogues"], "clips": n, "clips_fingerprinted": n_fp, "clips_too_short": short,
           "intentbench_videos": len(ib), "intentbench_sources": ib_sources, "hits": hits,
           "status": "no_overlap_found" if not hits else "hits_need_human_inspection",
           "params": {"hamming_max_of_144": L.HAMMING_MAX, "colour_mae_max": 12, "min_run_s": 2},
           "limits": "1 frame/s; clips < 2 s not checked; re-encoded or cropped copies can be missed"}
    write_json(ROOT / cfg["output_dir"] / "leak_frames.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "hits"}, ensure_ascii=False), "hits:", len(hits))


_WORD = re.compile(r"[a-z']+")
STOP = set("a an the of to and or in on at for is are was were be been being it its he she they them his her their him "
           "this that these those with as by from about what why how who which when does do did not no yes very so "
           "because than then there here i you we me my your our s t".split())


def words(t):
    return _WORD.findall((t or "").lower())


def content(t):
    return {w for w in words(t) if w not in STOP and len(w) > 2}


def ngrams(t, n):
    w = words(t)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class IBText:
    def __init__(self, cfg):
        n = cfg["verify"]["intentbench_ngram"]
        self.n, self.grams = n, set()
        for q in json.load(open(cfg["intentbench_qa"], encoding="utf-8")):
            self.grams |= ngrams(q.get("problem", ""), n)
            for o in q.get("options", []):
                self.grams |= ngrams(re.sub(r"^[A-D]\.", "", o), n)

    def hits(self, texts):
        return sorted({g for t in texts for g in ngrams(t, self.n) if g in self.grams})


# ------------------------------------------------------------ teacher context
class Ctx:
    def __init__(self, cfg, run, mock=False):
        self.cfg, self.run, self.mock = cfg, run, mock
        self.out = ROOT / cfg["output_dir"] / ("mock_selftest" if mock else run)
        self.out.mkdir(parents=True, exist_ok=True)
        self.local = threading.local()
        self.meter = None
        if mock:
            self.teacher = MockTeacher(mock_responder)
            self.cache = self.out / "cache"
            self.budget = None
            return
        import teacher_diagnosis_neon as N
        import teacher_diagnosis_v2 as V2
        from rsi_mvp.cost import GatewayMeter
        from rsi_mvp.teacher import GeminiTeacher
        t = cfg["teacher"]
        _, key = V2.resolve_key(t)
        base = os.environ.get(t["base_url_env"], "")
        if not base:
            raise SystemExit(f"env var {t['base_url_env']} is empty")
        bcfg = {**cfg, "teacher": {**t}}
        self.budget = N.NeonBudget(bcfg, {"budget": cfg["runs"][run]["budget"]}, self.out)
        inner = GeminiTeacher(base_url=base, api_key=key, api_root=t["api_root"], proxy=cfg["network"]["proxy"],
                              timeout_s=float(t["timeout_s"]))
        inner = N.TruncationMeter(inner, self.budget, self.out / "raw_responses.jsonl")
        self.teacher = V2.GuardedTeacher(inner, key, self.out / "raw_responses.jsonl", self.budget, cfg)
        self.cache = ROOT / cfg["shared_cache_dir"]
        self.meter = GatewayMeter(self.out, base, key, cfg["network"]["proxy"])

    def caller(self):
        if not hasattr(self.local, "c"):
            t = self.cfg["teacher"]
            self.local.c = Caller(self.teacher, self.cache, self.out / "errors.jsonl", self.out / "requests.jsonl",
                                  max_attempts=int(t["max_attempts"]), backoff_s=0 if self.mock else float(t["backoff_s"]))
        return self.local.c

    def req(self, task, item, system, user, media=None, dur=0.0):
        t = self.cfg["teacher"]
        mo = int((t.get("max_output_tokens_by_task") or {}).get(task, t["max_output_tokens"]))
        r = Request(task, item, t["model"], system, user, media=media or [], temperature=float(t["temperature"]),
                    max_output_tokens=mo)
        r._duration_s = dur
        return r

    def snapshot(self, label):
        if self.meter:
            s = self.meter.snapshot(label)
            rem = (s.get("quota") or {}).get("remaining")
            if rem is not None and float(rem) < float(self.cfg["min_quota_remaining_usd"]):
                raise SystemExit(f"gateway quota remaining ${rem} < floor ${self.cfg['min_quota_remaining_usd']}: stop")


def prompt(name):
    return load_prompt(ROOT / "prompts", name)


def schema(name):
    return load_schema(str(ROOT / "schemas"), name)


def arm_block(cfg, arm):
    body = (ROOT / "prompts" / f"{cfg['arms'][arm]['block']}.md").read_text(encoding="utf-8").strip()
    if arm == "global":
        slots = "\n".join(f"Slot {i}: category {s['category']} (diagnosis: {s['diagnosis']}).\n"
                          f"  Hypothesis: {s['hypothesis']}\n  Construction rule: {s['rule']}"
                          for i, s in enumerate(cfg["arms"]["global"]["slots"], 1))
        body = fill(body, slots=slots)
    return body


# ------------------------------------------------------------ generation
def gen_validator(sch, D, arm, n_q, cfg):
    clip = {c["utt"]: c for c in D["clips"]}
    slot_cat = {i: s["category"] for i, s in enumerate(cfg["arms"]["global"]["slots"], 1)}
    tol = cfg["verify"]["timestamp_tolerance_s"]

    def check(d):
        errs = schema_errors(sch, d)
        if errs:
            return errs
        if len(d["questions"]) > n_q:
            errs.append(f"at most {n_q} questions")
        slots = [q["slot"] for q in d["questions"]] + [s["slot"] for s in d["skipped"]]
        if sorted(slots) != list(range(1, n_q + 1)):
            errs.append(f"slots 1..{n_q} must each appear exactly once in questions or skipped")
        for q in d["questions"]:
            tag = q["qid"]
            if [o["label"] for o in q["options"]] != list(LABELS):
                errs.append(f"{tag}: options must be labelled A,B,C,D in order")
            corr = [o["label"] for o in q["options"] if o["role"] == "correct"]
            if corr != [q["answer"]]:
                errs.append(f"{tag}: exactly one option has role correct and it must be the answer")
            want = slot_cat.get(q["slot"]) if arm == "global" else "free"
            if q["target_category"] != want:
                errs.append(f"{tag}: slot {q['slot']} target_category must be {want}")
            ids = {e["id"] for e in q["evidence"]}
            for e in q["evidence"]:
                if e["utt"] not in clip:
                    errs.append(f"{tag}: evidence {e['id']} cites line {e['utt']} not in the scene")
                elif e["clip_time_s"] > clip[e["utt"]]["dur"] + tol:
                    errs.append(f"{tag}: evidence {e['id']} time {e['clip_time_s']} beyond clip length {clip[e['utt']]['dur']:.1f}")
            for s in q["cot"]:
                bad = set(s["uses"]) - ids
                if bad:
                    errs.append(f"{tag}: cot step {s['step']} cites unknown evidence {sorted(bad)}")
        return errs
    return check


def generate(ctx, D, arm):
    cfg = ctx.cfg
    n_q = int(cfg["n_questions_per_arm"])
    sys_t, user_t = prompt("gdqa_generate_v1")
    sch = schema("gdqa_qa_v1")
    system = fill(sys_t, arm_block=arm_block(cfg, arm))
    user = fill(user_t, dialogue_id=D["id"], n_clips=len(D["clips"]), clip_total_s=D["total_s"], transcript=D["transcript"],
                n_questions=n_q, schema=json.dumps(sch, ensure_ascii=False, indent=1))
    r = ctx.caller().call(ctx.req("gdqa_generate", f"d{D['id']}:{arm}", system, user, D["media"], D["total_s"]),
                          gen_validator(sch, D, arm, n_q, cfg), "gdqa-gen-v1")
    return {"protocol": PROTOCOL, "stage": "generate", "time": now(), "dialogue_id": D["id"], "arm": arm,
            "teacher_model": r.model, "cache_key": r.cache_key, "cached": r.cached, "attempts": r.attempts,
            "usage": r.usage, "output": r.data, **STATUS}


# ------------------------------------------------------------ verification
def simple(sch):
    return lambda d: schema_errors(sch, d)


def opt_text(q, label):
    return next(o["text"] for o in q["options"] if o["label"] == label)


def shuffled(q, seed):
    order = list(LABELS)
    random.Random(seed).shuffle(order)          # new position i shows original option order[i]
    return order


def text_only(ctx, D, q, uid, with_transcript, run_i):
    sys_t, user_t = prompt("gdqa_text_v1")
    sch = schema("gdqa_text_v1")
    order = shuffled(q, f"{uid}:{int(with_transcript)}:{run_i}")
    if with_transcript:
        note = "You are given the transcript (speaker and words of each line) but no picture or sound."
        context = f"Transcript in order (line number | speaker | text):\n" + "\n".join(
            f"{c['utt']} | {c['speaker']} | {c['text']}" for c in D["clips"]) + "\n"
    else:
        note = "You get only the question and the options."
        context = ""
    system = fill(sys_t, context_note=note)
    user = fill(user_t, context=context, question=q["question"], schema=json.dumps(sch, ensure_ascii=False, indent=1),
                **{f"option_{l.lower()}": opt_text(q, order[i]) for i, l in enumerate(LABELS)})
    task = "gdqa_text_transcript" if with_transcript else "gdqa_text_qonly"
    r = ctx.caller().call(ctx.req(task, f"{uid}:r{run_i}", system, user), simple(sch), "gdqa-text-v1")
    ans = r.data["answer"]
    orig = order[LABELS.index(ans)] if ans in LABELS else ans
    return {"run": run_i, "order": "".join(order), "answer_shown": ans, "answer": orig, "confidence": r.data["confidence"],
            "correct": orig == q["answer"], "reason": r.data["reason"], "cache_key": r.cache_key}


def blind(ctx, D, q, uid):
    sys_, user_t = prompt("gdqa_blind_v1")
    sch = schema("gdqa_blind_v1")
    user = fill(user_t, dialogue_id=D["id"], transcript=D["transcript"], question=q["question"],
                schema=json.dumps(sch, ensure_ascii=False, indent=1),
                **{f"option_{l.lower()}": opt_text(q, l) for l in LABELS})
    r = ctx.caller().call(ctx.req("gdqa_blind", uid, sys_, user, D["media"], D["total_s"]), simple(sch), "gdqa-blind-v1")
    return {**r.data, "cache_key": r.cache_key}


def audit(ctx, D, q, uid):
    sys_, user_t = prompt("gdqa_audit_v1")
    sch = schema("gdqa_audit_v1")
    roles = {o["label"]: o["role"] for o in q["options"]}
    claims = [{"id": e["id"], "line": e["utt"], "modality": e["modality"], "clip_time_s": e["clip_time_s"],
               "claim": e["observation"]} for e in q["evidence"]]
    user = fill(user_t, dialogue_id=D["id"], transcript=D["transcript"], capability=q["capability"], question=q["question"],
                answer=q["answer"], claims_json=json.dumps(claims, ensure_ascii=False, indent=1),
                schema=json.dumps(sch, ensure_ascii=False, indent=1),
                **{f"option_{l.lower()}": opt_text(q, l) for l in LABELS}, **{f"role_{l.lower()}": roles[l] for l in LABELS})
    ids = {e["id"] for e in q["evidence"]}

    def check(d):
        errs = schema_errors(sch, d)
        if not errs and {c["id"] for c in d["claims"]} != ids:
            errs.append(f"claims must cover exactly evidence ids {sorted(ids)}")
        return errs
    r = ctx.caller().call(ctx.req("gdqa_audit", uid, sys_, user, D["media"], D["total_s"]), check, "gdqa-audit-v1")
    return {**r.data, "cache_key": r.cache_key}


def verify_question(ctx, D, arm, q):
    uid = f"d{D['id']}:{arm}:{q['qid']}"
    n = int(ctx.cfg["verify"]["text_only_runs"])
    res = {"uid": uid, "errors": []}
    for key, fn in (("text_qonly", lambda: [text_only(ctx, D, q, uid, False, i) for i in range(n)]),
                    ("text_transcript", lambda: [text_only(ctx, D, q, uid, True, i) for i in range(n)]),
                    ("blind", lambda: blind(ctx, D, q, uid)), ("audit", lambda: audit(ctx, D, q, uid))):
        try:
            res[key] = fn()
        except CallFailed as e:
            res[key] = None
            res["errors"].append({"check": key, "kind": e.kind, "error": str(e)[:300]})
    return res


# ------------------------------------------------------------ run
def cmd_run(cfg, a):
    if not a.approved and not a.mock:
        raise SystemExit("API run refused: pass --approved only after the user has approved this run and its budget cap")
    ctx = Ctx(cfg, a.run, mock=a.mock)
    dids = cfg["runs"][a.run]["dialogues"] if "dialogues" in cfg["runs"].get(a.run, {}) else cfg["dialogues"]
    if a.dialogues:
        dids = [int(x) for x in a.dialogues.split(",")]
    by = mintrec_rows(cfg)
    write_json(ctx.out / "run_config.json", {"protocol": PROTOCOL, "time": now(), "run": a.run, "mock": a.mock,
                                             "dialogues": dids, "config": cfg})
    gen_path, ver_path = ctx.out / "generated.jsonl", ctx.out / "verified.jsonl"
    done_gen = {(r["dialogue_id"], r["arm"]) for r in read_jsonl(gen_path)}
    done_ver = {r["uid"] for r in read_jsonl(ver_path)}
    lock = threading.Lock()
    ctx.snapshot(f"run_start:{a.run}")

    def work_dialogue(did):
        D = dialogue(cfg, by, did)
        rows = []
        for arm in ("baseline", "global"):                    # same order every dialogue; arms share nothing
            if (did, arm) in done_gen:
                rows.append(next(r for r in read_jsonl(gen_path) if (r["dialogue_id"], r["arm"]) == (did, arm)))
                continue
            try:
                row = generate(ctx, D, arm)
            except CallFailed as e:
                with lock:
                    append_jsonl(ctx.out / "failed.jsonl", {"time": now(), "stage": "generate", "id": f"d{did}:{arm}",
                                                            "kind": e.kind, "error": str(e)[:400]})
                print(f"FAIL gen d{did}:{arm} {e.kind}", flush=True)
                continue
            with lock:
                append_jsonl(gen_path, row)
            print(f"gen d{did}:{arm} q={len(row['output']['questions'])} skipped={len(row['output']['skipped'])}", flush=True)
            rows.append(row)
        for row in rows:
            for q in row["output"]["questions"]:
                uid = f"d{did}:{row['arm']}:{q['qid']}"
                if uid in done_ver:
                    continue
                v = verify_question(ctx, D, row["arm"], q)
                with lock:
                    append_jsonl(ver_path, {"protocol": PROTOCOL, "time": now(), "dialogue_id": did, "arm": row["arm"],
                                            "qid": q["qid"], **v, **STATUS})
                print(f"ver {uid} errors={len(v['errors'])}", flush=True)
        ctx.snapshot(f"dialogue_done:{did}")

    with ThreadPoolExecutor(int(cfg["workers"])) as ex:
        list(ex.map(work_dialogue, dids))
    ctx.snapshot(f"run_end:{a.run}")
    if ctx.budget:
        print("budget", ctx.budget.snapshot(), flush=True)
    score(cfg, ctx.out, by)


# ------------------------------------------------------------ scoring (offline, code-only decisions)
LABEL_SYN = {
    "thank": {"thank", "thanks", "grateful", "gratitude", "appreciate", "appreciation"},
    "apologise": {"apologise", "apologize", "apology", "sorry", "apologizing", "apologising"},
    "complain": {"complain", "complaining", "complaint", "annoyed", "irritated"},
    "praise": {"praise", "praising", "compliment", "admire", "admiration"},
    "taunt": {"taunt", "taunting", "mock", "mocking", "tease", "teasing", "ridicule"},
    "joke": {"joke", "joking", "kidding", "humor", "humour", "funny"},
    "flaunt": {"flaunt", "flaunting", "show", "showing", "brag", "bragging", "boast", "boasting"},
    "doubt": {"doubt", "doubting", "skeptical", "sceptical", "disbelief", "unsure"},
    "comfort": {"comfort", "comforting", "reassure", "reassuring", "console", "consoling"},
    "care": {"care", "caring", "concern", "concerned", "worried"},
    "criticize": {"criticize", "criticise", "criticizing", "criticism", "disapprove"},
    "oppose": {"oppose", "opposing", "disagree", "disagreeing", "object", "objecting"},
    "agree": {"agree", "agreeing", "agreement"},
    "refuse": {"refuse", "refusing", "refusal", "decline", "declining"},
    "warn": {"warn", "warning"}, "invite": {"invite", "inviting", "invitation"},
    "greet": {"greet", "greeting"}, "leave": {"leave", "leaving"},
    "introduce": {"introduce", "introducing", "introduction"}, "advise": {"advise", "advice", "advising", "suggest"},
}


def label_words(label):
    k = (label or "").strip().lower()
    return LABEL_SYN.get(k, set(words(k)))


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def decide(q, v, D, cfg):
    """Return (status, hard_reasons, review_reasons, metrics). Same rules for both arms."""
    vc, hard, review = cfg["verify"], [], []
    clip = {c["utt"]: c for c in D["clips"]}
    opts = [o["text"] for o in q["options"]]
    correct = opt_text(q, q["answer"])
    # format (code)
    lens = [len(t) for t in opts]
    if max(lens) > 1.4 * min(lens):
        hard.append("format:option_length_ratio")
    for i in range(4):
        for j in range(i + 1, 4):
            if jacc(content(opts[i]), content(opts[j])) >= 0.7:
                hard.append("format:paraphrase_options")
    ev_utts = sorted({e["utt"] for e in q["evidence"]})
    if len(q["evidence"]) < 2 or len(ev_utts) < 2 and len({e["modality"] for e in q["evidence"]}) < 2:
        hard.append("depth:single_evidence")
    # explicit statement / label restatement (code)
    best_line = max((jacc(content(correct), content(c["text"])) for c in D["clips"]), default=0)
    if best_line >= 0.5:
        review.append("explicit:answer_words_in_a_line")
    lab = set().union(*[label_words(clip[u]["label"]) for u in ev_utts if u in clip]) if ev_utts else set()
    cw = content(correct)
    label_share = len(cw & lab) / max(1, len(cw))
    # gaps (code + self-report)
    if q["gap_dependency"]:
        hard.append("gap:self_reported")
    near_gap = []
    for e in q["evidence"]:
        c = clip.get(e["utt"])
        if not c:
            continue
        if (c["gap_before"] or 0) >= 1.0 and e["clip_time_s"] <= vc["gap_margin_s"]:
            near_gap.append(e["id"])
        if (c["gap_after"] or 0) >= 1.0 and e["clip_time_s"] >= c["dur"] - vc["gap_margin_s"]:
            near_gap.append(e["id"])
    if near_gap:
        review.append("gap:evidence_at_clip_edge")
    # V1 text-only
    tq, tt = v.get("text_qonly"), v.get("text_transcript")
    strong = lambda r: r["correct"] and r["confidence"] in ("medium", "high")
    if tq is None or tt is None:
        review.append("verify:text_only_missing")
    else:
        if any(strong(r) for r in tq):
            hard.append("shortcut:question_options_only")
        elif any(r["correct"] for r in tq):
            review.append("shortcut:question_options_only_low_conf")
        text_suff = all(strong(r) for r in tt)
        if text_suff and q["modality_requirement"] != "text_sufficient":
            hard.append("modality:claimed_av_but_transcript_suffices")
        elif text_suff:
            review.append("modality:text_sufficient")
    # V2 blind
    b = v.get("blind")
    if b is None:
        review.append("verify:blind_missing")
    else:
        if b["answer"] != q["answer"]:
            hard.append("correctness:blind_disagrees")
        if b["other_defensible_options"]:
            hard.append("correctness:other_option_defensible")
        if not b["answerable_from_clips"]:
            hard.append("correctness:not_answerable_from_clips")
        if not {x["utt"] for x in b["relied_on"]} & set(ev_utts):
            review.append("evidence:blind_relied_on_other_lines")
    # V3-V5 audit
    au = v.get("audit")
    if au is None:
        review.append("verify:audit_missing")
    else:
        bad = [c["id"] for c in au["claims"] if c["verdict"] in ("unsupported", "contradicted")]
        if bad:
            hard.append("evidence:claim_unsupported")
        if any(c["verdict"] == "cannot_see" for c in au["claims"]):
            review.append("evidence:claim_cannot_see")
        if au["identity_consistent"] == "no":
            hard.append("format:identity_ambiguous")
        if au["answer_unique"] == "no":
            hard.append("correctness:answer_not_unique")
        if au["requires_gap_info"] == "yes":
            hard.append("gap:audit")
        if au["requires_show_knowledge"] == "yes":
            hard.append("outside_knowledge:show")
        if au["tests"] != "cross_utterance_tom":
            hard.append(f"tom:{au['tests']}")
        if au["capability_match"] == "no":
            hard.append("tom:capability_mismatch")
        if any(d["role_holds"] == "no" for d in au["distractor_checks"]):
            review.append("distractor:role_does_not_hold")
        if label_share > vc["label_overlap_max"] and au["tests"] == "label_classification":
            hard.append("label:restates_intent_label")
    if label_share > vc["label_overlap_max"]:
        review.append("label:high_overlap_with_intent_label")
    hard = sorted(set(hard))
    review = sorted(set(review))
    status = "auto_rejected" if hard else ("needs_review" if review else "auto_accepted")
    roles = Counter(o["role"] for o in q["options"] if o["role"] != "correct")
    metrics = {
        "target_category": q["target_category"], "capability": q["capability"],
        "probes_category": au["probes_category"] if au else None,
        "target_hit": (au["probes_category"] == q["target_category"]) if au and q["target_category"] != "free" else None,
        "evidence_locations": [{"utt": e["utt"], "modality": e["modality"], "clip_time_s": e["clip_time_s"]} for e in q["evidence"]],
        "evidence_modalities": sorted({e["modality"] for e in q["evidence"]}), "n_evidence_lines": len(ev_utts),
        "n_speakers": len(set(q["speakers_involved"])), "cot_steps": len(q["cot"]),
        "depth_tests": au["tests"] if au else None, "n_independent_evidence": au["n_independent_evidence"] if au else None,
        "modality_requirement": q["modality_requirement"], "distractor_roles": dict(roles),
        "blind_correct": (b["answer"] == q["answer"]) if b else None,
        "text_qonly_correct": [r["correct"] for r in tq] if tq else None,
        "text_transcript_correct": [r["correct"] for r in tt] if tt else None,
        "label_share": round(label_share, 2), "max_line_overlap": round(best_line, 2), "evidence_near_gap": near_gap,
    }
    return status, hard, review, metrics


def score(cfg, out, by=None):
    by = by or mintrec_rows(cfg)
    gens = read_jsonl(out / "generated.jsonl")
    vers = {r["uid"]: r for r in read_jsonl(out / "verified.jsonl")}
    ibt = IBText(cfg)
    rows, Ds = [], {}
    for g in gens:
        did, arm = g["dialogue_id"], g["arm"]
        D = Ds.setdefault(did, dialogue(cfg, by, did))
        for q in g["output"]["questions"]:
            uid = f"d{did}:{arm}:{q['qid']}"
            v = vers.get(uid)
            if v is None:
                continue
            status, hard, review, m = decide(q, v, D, cfg)
            leak = ibt.hits([q["question"]] + [o["text"] for o in q["options"]])
            if leak:
                review.append("leak:intentbench_ngram")
                status = "auto_rejected" if status == "auto_rejected" else "needs_review"
            rows.append({"uid": uid, "dialogue_id": did, "arm": arm, "slot": q["slot"], "question": q["question"],
                         "answer": q["answer"], "options": q["options"], "status": status, "hard_reasons": hard,
                         "review_reasons": review, "intentbench_ngram_hits": leak, **m, **STATUS})
    # duplicates (within dialogue x arm, and across the arm for question stems)
    th = cfg["verify"]["dup_jaccard_max"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dialogue_id"], r["arm"])].append(r)
    for grp in groups.values():
        for i, r in enumerate(grp):
            sig = content(r["question"]) | content(opt_text(r, r["answer"]))
            r["duplicate_of"] = next((p["uid"] for p in grp[:i]
                                      if jacc(sig, content(p["question"]) | content(opt_text(p, p["answer"]))) > th), None)
    skipped = [{"dialogue_id": g["dialogue_id"], "arm": g["arm"], **s} for g in gens for s in g["output"]["skipped"]]
    summ = summarize(rows, skipped, gens)
    with open(out / "scored_questions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(out / "skipped_slots.json", skipped)
    write_json(out / "summary.json", summ)
    print(json.dumps(summ["by_arm"], ensure_ascii=False, indent=1)[:3000])


def summarize(rows, skipped, gens):
    """Per-arm comparison table. Rates are over generated questions of that arm unless named otherwise."""
    by_arm = {}
    for arm in ("baseline", "global"):
        R = [r for r in rows if r["arm"] == arm]
        n = len(R)
        pct = lambda k: round(k / n, 3) if n else None
        acc = [r for r in R if r["status"] == "auto_accepted"]
        hits = [r for r in R if r["target_hit"] is not None]
        by_arm[arm] = {
            "dialogues": len({g["dialogue_id"] for g in gens if g["arm"] == arm}),
            "questions_generated": n,
            "slots_skipped": sum(1 for s in skipped if s["arm"] == arm),
            "status": dict(Counter(r["status"] for r in R)),
            "auto_accepted_rate": pct(len(acc)),
            "accepted_per_dialogue": round(len(acc) / max(1, len({r["dialogue_id"] for r in R})), 2),
            "blind_correct_rate": pct(sum(1 for r in R if r["blind_correct"])),
            "text_qonly_any_correct_rate": pct(sum(1 for r in R if r["text_qonly_correct"] and any(r["text_qonly_correct"]))),
            "text_transcript_all_correct_rate": pct(sum(1 for r in R if r["text_transcript_correct"] and all(r["text_transcript_correct"]))),
            "depth_tests": dict(Counter(r["depth_tests"] for r in R)),
            "cross_utterance_tom_rate": pct(sum(1 for r in R if r["depth_tests"] == "cross_utterance_tom")),
            "mean_evidence_lines": round(sum(r["n_evidence_lines"] for r in R) / n, 2) if n else None,
            "mean_cot_steps": round(sum(r["cot_steps"] for r in R) / n, 2) if n else None,
            "capability": dict(Counter(r["capability"] for r in R)),
            "probes_category": dict(Counter(r["probes_category"] for r in R)),
            "target_hit_rate": round(sum(r["target_hit"] for r in hits) / len(hits), 3) if hits else None,
            "target_hit_by_category": {c: f"{sum(r['target_hit'] for r in hits if r['target_category'] == c)}/"
                                          f"{sum(1 for r in hits if r['target_category'] == c)}"
                                       for c in sorted({r["target_category"] for r in hits})},
            "modality_requirement": dict(Counter(r["modality_requirement"] for r in R)),
            "evidence_modalities": dict(Counter(m for r in R for m in r["evidence_modalities"])),
            "distractor_roles": dict(sum((Counter(r["distractor_roles"]) for r in R), Counter())),
            "duplicate_rate": pct(sum(1 for r in R if r["duplicate_of"])),
            "hard_reasons": dict(Counter(h for r in R for h in r["hard_reasons"]).most_common()),
            "hard_reason_dimension": dict(Counter(h.split(":")[0] for r in R for h in set(x.split(":")[0] for x in r["hard_reasons"])).most_common()),
            "review_reasons": dict(Counter(h for r in R for h in r["review_reasons"]).most_common()),
            "intentbench_ngram_flags": sum(1 for r in R if r["intentbench_ngram_hits"]),
        }
    return {"protocol": PROTOCOL, "time": now(), "by_arm": by_arm,
            "note": "Teacher judgements, not human-verified. Compare arms on the same dialogues only.", **STATUS}


def cmd_score(cfg, a):
    out = ROOT / cfg["output_dir"] / ("mock_selftest" if a.mock else a.run)
    score(cfg, out)


# ------------------------------------------------------------ estimate (offline)
def cmd_estimate(cfg, a):
    by = mintrec_rows(cfg)
    p, e = cfg["pricing_unverified"], cfg["estimate"]
    n_q, n_t = int(cfg["n_questions_per_arm"]), int(cfg["verify"]["text_only_runs"])
    # measured averages (neon run 2026-11-23): blind video call ~5.2k out+thinking, text-only ~3.2k; generation assumed 12k
    out_gen, out_vid, out_txt = 12000, 6000, 3500
    res = {}
    for run in ("smoke", "pilot"):
        dids = cfg["runs"][run].get("dialogues", cfg["dialogues"])
        calls = cost = 0.0
        for did in dids:
            D = dialogue(cfg, by, did)
            vin = D["total_s"] * e["video_tokens_per_s"] + 6000
            qs = 2 * n_q
            calls += 2 + qs * (2 + 2 * n_t)
            cost += 2 * (vin * p["price_in_per_m"] + out_gen * p["price_out_per_m"]) / 1e6
            cost += qs * 2 * (vin * p["price_in_per_m"] + out_vid * p["price_out_per_m"]) / 1e6
            cost += qs * 2 * n_t * (2500 * p["price_in_per_m"] + out_txt * p["price_out_per_m"]) / 1e6
        res[run] = {"dialogues": len(dids), "max_questions": len(dids) * 2 * n_q, "api_calls_no_retry": int(calls),
                    "list_usd_est": round(cost, 2), "actual_usd_est_at_0.25": round(cost * 0.25, 2),
                    "cap_list_usd": cfg["runs"][run]["budget"]["max_cost_usd"]}
    write_json(ROOT / cfg["output_dir"] / "estimate.json", {"time": now(), "assumptions": {
        "out_tokens": {"generate": out_gen, "blind_or_audit": out_vid, "text_only": out_txt},
        "video_tokens_per_s": e["video_tokens_per_s"], "price_per_m": p, "retries": "not included"}, "runs": res})
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------ mock (selftest only)
def mock_responder(req):
    u = req.user
    if req.task == "gdqa_generate":
        utts = [int(m) for m in re.findall(r"^(\d+) \|", u, re.M)]
        n = int(re.search(r"Write (\d+) questions", u).group(1))
        glob_ = "diagnosis-guided" in req.system
        cats = ["answer_alignment", "audio_cue", "social_inference", "event_tracking"]
        qs = []
        for i in range(1, n):            # leave the last slot skipped to exercise that path
            a, b = utts[i % len(utts)], utts[(i + 1) % len(utts)]
            qs.append({"qid": f"q{i}", "slot": i, "target_category": cats[i - 1] if glob_ else "free", "capability": "belief",
                       "question": f"Mock question {i}: what does the speaker of line {a} believe about the plan?",
                       "options": [{"label": l, "text": f"mock option {l} about plan number {i}", "role": r}
                                   for l, r in zip(LABELS, ["correct", "true_but_irrelevant", "surface_echo", "surface_reading"])],
                       "answer": "A", "evidence": [{"id": "e1", "utt": a, "modality": "prosody", "clip_time_s": 1.2, "observation": "x"},
                                                   {"id": "e2", "utt": b, "modality": "face", "clip_time_s": 1.0, "observation": "y"}],
                       "cot": [{"step": 1, "text": "x", "uses": ["e1"]}, {"step": 2, "text": "A", "uses": ["e2"]}],
                       "modality_requirement": "audio_visual", "modality_reason": "mock", "speakers_involved": ["a", "b"],
                       "gap_dependency": False})
        return {"questions": qs, "skipped": [{"slot": n, "reason": "mock skip"}]}
    if req.task.startswith("gdqa_text"):
        return {"answer": random.Random(req.item_id).choice("ABCD"), "confidence": "low", "reason": "mock"}
    if req.task == "gdqa_blind":
        return {"answer": "A", "confidence": "high", "relied_on": [], "reasoning_brief": "mock", "other_defensible_options": [],
                "answerable_from_clips": True, "issues": []}
    if req.task == "gdqa_audit":
        ids = re.findall(r'"id": "(e\d+)"', u)
        return {"claims": [{"id": i, "verdict": "supported", "note": ""} for i in ids],
                "distractor_checks": [{"label": l, "claimed_role": "x", "role_holds": "yes", "note": ""} for l in "BCD"],
                "identity_consistent": "yes", "answer_unique": "yes", "requires_gap_info": "no", "requires_show_knowledge": "no",
                "tests": "cross_utterance_tom", "n_independent_evidence": 2, "capability_judged": "belief",
                "capability_match": "yes", "probes_category": "social_inference", "notes": ""}
    raise ValueError(req.task)


def cmd_selftest(cfg, a):
    a.run, a.mock, a.approved = "smoke", True, False
    a.dialogues = a.dialogues or "185,302"
    cmd_run(cfg, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "leakcheck", "estimate", "run", "score", "selftest"])
    ap.add_argument("--run", default="smoke", choices=["smoke", "pilot"])
    ap.add_argument("--dialogues")
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    {"select": cmd_select, "leakcheck": cmd_leakcheck, "estimate": cmd_estimate, "run": cmd_run, "score": cmd_score,
     "selftest": cmd_selftest}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()

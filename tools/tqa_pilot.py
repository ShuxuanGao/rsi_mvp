"""Targeted retrieval + QA pilot v1 (2026-11-29, user-approved: 60 text annotations, 30 AV cards, <=60 QA,
gemini-3.8-flash, cap $4 list). Spec: reports/targeted_retrieval_qa_spec_v1.md plus user changes of 2026-11-29:
  - text annotation never sees MIntRec intent labels (kept separately in the pool file);
  - T3 split into T3a contextual mind-reading and T3b nonverbal mind-reading; transcript-sufficiency is a hard
    reject only for T3b;
  - distractor roles separate true facts from wrong person / time / cause / mind bindings, each needs ruled_out_by;
  - fixed seed; targeted and random groups differ only in how dialogues were picked;
  - verifiers never see group or target (request item ids are blinded; target is only used by code decisions);
  - fingerprint coverage is recorded; unchecked clips are NOT treated as cleared.

Stages (each resumable, artefacts under outputs/tqa_pilot_v1/):
  python tools/tqa_pilot.py select              offline: coarse filter, stratified 60, fingerprint check
  python tools/tqa_pilot.py annotate --approved 60 transcript-only annotations (text, no labels)
  python tools/tqa_pilot.py rank                offline: T1/T2/T3 scores, groups of 6
  python tools/tqa_pilot.py cards --approved    30 AV evidence cards
  python tools/tqa_pilot.py generate --approved QA per dialogue (target by group)
  python tools/tqa_pilot.py verify --approved   unchanged gdqa verifiers, blinded
  python tools/tqa_pilot.py score               offline decisions
  python tools/tqa_pilot.py selftest            whole pipeline with a mock Teacher into outputs/tqa_pilot_v1/mock/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402
import gdqa_pilot as G  # noqa: E402
from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, write_json  # noqa: E402
from rsi_mvp.modules import fill  # noqa: E402
from rsi_mvp.schemas import schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, MockTeacher, now  # noqa: E402

PCFG = yaml.safe_load(open(ROOT / "configs" / "tqa_pilot_v1.yaml", encoding="utf-8"))
PROTO = "tqa-pilot-v1"
TARGETS = ["T1_answer_alignment", "T2_cross_turn", "T3a_contextual_mind", "T3b_nonverbal_mind"]
GROUPS = ["T1_targeted", "T1_random", "T2_targeted", "T2_random", "T3_targeted"]
LOCK = threading.Lock()


# ------------------------------------------------------------------ config / context
def cfg_base(mock=False):
    cfg = G.load_cfg()
    o = PCFG["teacher_override"]
    cfg["teacher"]["model"] = o["model"]
    cfg["teacher"]["max_output_tokens_by_task"] = {**cfg["teacher"].get("max_output_tokens_by_task", {}), **PCFG["max_output_tokens_by_task"]}
    cfg["pricing_unverified"] = {"price_in_per_m": o["price_in_per_m"], "price_out_per_m": o["price_out_per_m"]}
    cfg["output_dir"] = PCFG["output_dir"] + ("/mock" if mock else "")
    cfg["shared_cache_dir"] = PCFG["output_dir"] + ("/mock/cache" if mock else "/cache")
    cfg["runs"] = {"pilot": {"budget": PCFG["budget"]}}
    cfg["arms"]["tqa"] = {"block": None}
    cfg["n_questions_per_arm"] = PCFG["max_questions_per_dialogue"]
    cfg["workers"] = PCFG["workers"]
    return cfg


class Run:
    def __init__(self, mock=False):
        self.mock = mock
        self.cfg = cfg_base(mock)
        self.out = ROOT / self.cfg["output_dir"]
        self.out.mkdir(parents=True, exist_ok=True)
        self._ctx = None

    @property
    def ctx(self):
        if self._ctx is None:
            if self.mock:
                c = G.Ctx(self.cfg, "pilot", mock=True)
                c.teacher = MockTeacher(mock_responder)
                c.cache = self.out / "cache"
                c.out = self.out
            else:
                # Ctx.out (budget reload, cost snapshots) must be the same dir where Caller logs requests.jsonl,
                # otherwise each stage would restart the $ cap at 0.
                run = self.out.name
                c = G.Ctx({**self.cfg, "output_dir": str(self.out.parent.relative_to(ROOT)),
                           "runs": {run: {"budget": PCFG["budget"]}}}, run)
                assert c.out == self.out, (c.out, self.out)
            self._ctx = c
        return self._ctx

    def p(self, name):
        return self.out / name


def blind_id(*parts):
    """Item id seen in requests/logs by verifiers: no group or target in it."""
    return "v" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ stage: select (offline)
def mintrec_by_dialogue():
    rows = [r for r in csv.DictReader(open(Path(PCFG["mintrec_audit"]) / "merged_annotations.csv", encoding="utf-8-sig"))
            if r["split"] == "train"]
    by = defaultdict(list)
    for r in rows:
        by[int(r["Dialogue_id"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: int(r["Utterance_id"]))
    return by


def coarse_pool(by):
    sel = PCFG["select"]
    used = set(PCFG["exclude_dialogues"])
    pool = []
    for did, v in sorted(by.items()):
        if did in used or not (sel["min_lines"] <= len(v) <= sel["max_lines"]):
            continue
        if len({r["speaker_name"] for r in v}) < sel["min_speakers"]:
            continue
        s = [float(r["start_s"] or 0) for r in v]; e = [float(r["end_s"] or 0) for r in v]
        if max(s[i + 1] - e[i] for i in range(len(v) - 1)) > sel["max_gap_s"]:
            continue
        tot = sum(float(r["video_dur_s"] or 0) for r in v)
        paths = [Path(PCFG["mintrec_root"]) / r["video_dirs"] / r["video_file"] for r in v]
        if tot > sel["max_clip_total_s"] or not all(p.exists() for p in paths):
            continue
        mb = sum(p.stat().st_size for p in paths) / 1e6
        if mb > sel["max_request_mb"]:
            continue
        pool.append({"dialogue_id": did, "source": v[0]["Source"], "n_lines": len(v),
                     "n_speakers": len({r["speaker_name"] for r in v}), "clip_total_s": round(tot, 2), "mb": round(mb, 1)})
    return pool


def stratified(pool, n, rng):
    by_src = defaultdict(list)
    for x in pool:
        by_src[x["source"]].append(x)
    tot = len(pool)
    quota = {s: round(n * len(v) / tot) for s, v in by_src.items()}
    while sum(quota.values()) != n:                      # fix rounding deterministically
        s = max(by_src, key=lambda k: len(by_src[k]) / tot * n - quota[k]) if sum(quota.values()) < n else \
            min(by_src, key=lambda k: len(by_src[k]) / tot * n - quota[k])
        quota[s] += 1 if sum(quota.values()) < n else -1
    out = []
    for s in sorted(by_src):
        xs = sorted(by_src[s], key=lambda x: x["dialogue_id"])
        rng.shuffle(xs)
        out += [dict(x, draw_rank=i) for i, x in enumerate(xs)]
    return out, quota


def fingerprint(did, rows):
    import local_k5_overlap as O
    import leak_check_v1 as L
    if not hasattr(fingerprint, "ib"):
        fingerprint.ib = L.load("ib")
    ib = fingerprint.ib
    clips, hits = [], []
    for r in rows:
        p = str(Path(PCFG["mintrec_root"]) / r["video_dirs"] / r["video_file"])
        fp = L.fp_video(p)
        n = len(fp["hashes"])
        if n < O.MIN_RUN_CLIP:
            clips.append({"utt": int(r["Utterance_id"]), "frames": n, "checked": False}); continue
        a = O.to_arr(fp)
        for oid, b in ib.items():
            run, off, start, dist, motion = L.best_run(a, b) if n >= L.MIN_RUN else O._short_run(a, b)
            if run >= O.MIN_RUN_CLIP:
                hits.append({"utt": int(r["Utterance_id"]), "intentbench": oid, "run_s": run, "mean_hamming": round(dist, 1)})
        clips.append({"utt": int(r["Utterance_id"]), "frames": n, "checked": True})
    ck = sum(c["checked"] for c in clips)
    dur_ck = sum(float(r["video_dur_s"] or 0) for r, c in zip(rows, clips) if c["checked"])
    dur = sum(float(r["video_dur_s"] or 0) for r in rows)
    return {"dialogue_id": did, "intentbench_videos": len(ib), "clips": len(clips), "clips_checked": ck,
            "clip_coverage": round(ck / len(clips), 3), "duration_coverage": round(dur_ck / max(dur, 1e-6), 3),
            "unchecked_utts": [c["utt"] for c in clips if not c["checked"]], "hits": hits,
            "status": "hit_excluded" if hits else ("no_overlap_found_full" if ck == len(clips) else "no_overlap_found_partial"),
            "note": "partial = some clips < 2 s were not compared; their overlap is unknown, not cleared"}


def cmd_select(R, a):
    by = mintrec_by_dialogue()
    pool = coarse_pool(by)
    rng = random.Random(PCFG["seed"])
    order, quota = stratified(pool, PCFG["n_annotate"], rng)
    write_json(R.p("pool_coarse.json"), {"time": now(), "n": len(pool), "rules": PCFG["select"],
                                         "excluded": PCFG["exclude_dialogues"], "pool": pool})
    fp_path = R.p("fingerprint.jsonl")
    done = {r["dialogue_id"]: r for r in read_jsonl(fp_path)}
    chosen = {s: [] for s in quota}
    for x in order:                                       # walk each stratum in draw order, skip hits, refill
        s = x["source"]
        if len(chosen[s]) >= quota[s]:
            continue
        did = x["dialogue_id"]
        f = done.get(did)
        if f is None and not a.no_fp:
            f = fingerprint(did, by[did]); append_jsonl(fp_path, f); done[did] = f
        if f and f["status"] == "hit_excluded":
            continue
        chosen[s].append(dict(x, fingerprint_status=f["status"] if f else "not_run",
                              clip_coverage=f["clip_coverage"] if f else None))
    sel = [x for s in sorted(chosen) for x in chosen[s]]
    labels = {x["dialogue_id"]: [{"utt": int(r["Utterance_id"]), "speaker": r["speaker_name"], "label": r["Label"]}
                                 for r in by[x["dialogue_id"]]] for x in sel}
    cov = [x["clip_coverage"] for x in sel if x["clip_coverage"] is not None]
    write_json(R.p("selection_60.json"), {"time": now(), "seed": PCFG["seed"], "quota": quota, "selected": sel,
                                          "fingerprint_summary": {
                                              "full": sum(x["fingerprint_status"] == "no_overlap_found_full" for x in sel),
                                              "partial": sum(x["fingerprint_status"] == "no_overlap_found_partial" for x in sel),
                                              "not_run": sum(x["fingerprint_status"] == "not_run" for x in sel),
                                              "hits_excluded": sum(1 for f in done.values() if f["status"] == "hit_excluded"),
                                              "mean_clip_coverage": round(sum(cov) / len(cov), 3) if cov else None}})
    write_json(R.p("intent_labels_withheld.json"), {"note": "MIntRec intent labels, kept separately; never sent to the text annotator",
                                                    "labels": {str(k): v for k, v in labels.items()}})
    print(f"pool {len(pool)} quota {quota} selected {len(sel)}")
    print(read_json(R.p("selection_60.json"))["fingerprint_summary"])


# ------------------------------------------------------------------ stage: annotate (text only, no labels)
def transcript_no_labels(rows):
    lines, prev = [], None
    for r in rows:
        s, e = float(r["start_s"] or 0), float(r["end_s"] or 0)
        g = "" if prev is None else f"{s - prev:+.1f}s"
        lines.append(f"{int(r['Utterance_id'])} | {g} | {r['speaker_name']} | {r['Text']}")
        prev = e
    return "\n".join(lines)


def annot_check(sch, utts):
    def check(d):
        errs = schema_errors(sch, d)
        if errs:
            return errs
        got = [x["utt"] for x in d["lines"]]
        if sorted(got) != sorted(utts):
            errs.append(f"lines must cover exactly utt {sorted(utts)}")
        for x in d["dependencies"]:
            if x["from_utt"] not in utts or x["to_utt"] not in utts:
                errs.append(f"dependency cites unknown line {x}")
        for x in d["lines"]:
            if x["settled_by_later_line"] is not None and x["settled_by_later_line"] not in utts:
                errs.append(f"line {x['utt']} settled_by_later_line not in scene")
        return errs
    return check


def cmd_annotate(R, a):
    if not (a.approved or R.mock):
        raise SystemExit("API run refused without --approved")
    by = mintrec_by_dialogue()
    sel = read_json(R.p("selection_60.json"))["selected"]
    sys_t, user_t = G.prompt("text_annot_v1")
    sch = G.schema("text_annot_v1")
    outp = R.p("text_annot.jsonl")
    done = {r["dialogue_id"] for r in read_jsonl(outp)}
    R.ctx.snapshot("annotate_start")

    def work(x):
        did = x["dialogue_id"]
        if did in done:
            return
        rows = by[did]
        user = fill(user_t, dialogue_id=did, n_lines=len(rows), transcript=transcript_no_labels(rows),
                    schema=json.dumps(sch, ensure_ascii=False))
        assert not any(r["Label"] and f"| {r['Label']} |" in user for r in rows if r["Label"] not in ("UNK",)), "label leak"
        try:
            r = R.ctx.caller().call(R.ctx.req("tqa_annot", f"a{did}", sys_t, user), annot_check(sch, [int(u["Utterance_id"]) for u in rows]), "tqa-annot-v1")
        except CallFailed as e:
            with LOCK:
                append_jsonl(R.p("failed.jsonl"), {"time": now(), "stage": "annotate", "id": did, "kind": e.kind, "error": str(e)[:300]})
            print("FAIL annot", did, e.kind, flush=True); return
        with LOCK:
            append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "model": r.model, "cache_key": r.cache_key,
                                "usage": r.usage, "input_has_intent_labels": False, "output": r.data, **G.STATUS})
        print("annot", did, flush=True)
    with ThreadPoolExecutor(int(PCFG["workers"])) as ex:
        list(ex.map(work, sel))
    R.ctx.snapshot("annotate_end")


# ------------------------------------------------------------------ stage: rank (offline)
def open_moments(an):
    spelled = set(an["flags"]["sarcasm_spelled_out_at"])
    return [x for x in an["lines"] if x["state_type"] != "none" and x["confidence"] != "high" and x["alternatives"]
            and x["settled_by_later_line"] is None and x["utt"] not in spelled and not x["needs_prior_context"]]


def scores(an, meta):
    f = an["flags"]
    deps = [d for d in an["dependencies"] if d["from_utt"] != d["to_utt"]]
    ev_actors = {e["actor"] for e in an["events"]}
    W = {"reference": 2, "cause": 2, "knowledge_update": 2, "reply": 1, "reaction": 1}
    t1_ok = len(an["events"]) >= 4 and len(ev_actors) >= 2 and not f["show_knowledge_needed"]
    t1 = min(len(an["events"]), 8) + 2 * (meta["n_speakers"] >= 3) + any(d["type"] == "cause" for d in deps)
    long_deps = [d for d in deps if abs(d["from_utt"] - d["to_utt"]) >= 2 or d["type"] in ("reply", "reaction", "reference")]
    t2_ok = len(long_deps) >= 2 and not f["show_knowledge_needed"]
    t2 = sum(W[d["type"]] for d in long_deps) + (meta["n_speakers"] >= 3)
    om = open_moments(an)
    t3_ok = len(om) >= 1 and not f["show_knowledge_needed"]
    t3 = 2 * len(om) + min(4, sum(len(x["alternatives"]) for x in om)) - 2 * f["laugh_track_only_cue"]
    return {"T1": {"eligible": t1_ok, "score": t1, "n_events": len(an["events"])},
            "T2": {"eligible": t2_ok, "score": t2, "n_deps": len(long_deps)},
            "T3": {"eligible": t3_ok, "score": t3, "open_utts": [x["utt"] for x in om]}}


def cmd_rank(R, a):
    sel = {x["dialogue_id"]: x for x in read_json(R.p("selection_60.json"))["selected"]}
    ann = {r["dialogue_id"]: r["output"] for r in read_jsonl(R.p("text_annot.jsonl"))}
    rows = []
    for did, an in sorted(ann.items()):
        meta = sel[did]
        rows.append({"dialogue_id": did, "source": meta["source"], "n_lines": meta["n_lines"], "n_speakers": meta["n_speakers"],
                     "clip_total_s": meta["clip_total_s"], "fingerprint_status": meta["fingerprint_status"], **scores(an, meta)})
    n = PCFG["group_size"]
    rng = random.Random(PCFG["seed"] + 1)
    taken = set()
    groups = {}
    key = lambda t: (lambda r: (-r[t]["score"], r["n_lines"], r["dialogue_id"]))
    for t in ("T3", "T2", "T1"):                       # scarcest target first
        el = sorted([r for r in rows if r[t]["eligible"] and r["dialogue_id"] not in taken], key=key(t))
        groups[f"{t}_targeted"] = [r["dialogue_id"] for r in el[:n]]
        taken |= set(groups[f"{t}_targeted"])
    for t in ("T1", "T2"):                             # random controls: any remaining dialogue, stratified by show
        rest = sorted([r for r in rows if r["dialogue_id"] not in taken], key=lambda r: r["dialogue_id"])
        tgt_src = Counter(sel[d]["source"] for d in groups[f"{t}_targeted"])
        pick = []
        for s, k in sorted(tgt_src.items()):
            c = [r["dialogue_id"] for r in rest if r["source"] == s]
            rng.shuffle(c); pick += c[:k]
        if len(pick) < n:
            c = [r["dialogue_id"] for r in rest if r["dialogue_id"] not in pick]; rng.shuffle(c); pick += c[:n - len(pick)]
        groups[f"{t}_random"] = sorted(pick[:n])
        taken |= set(groups[f"{t}_random"])
    assign = {d: g for g, ds in groups.items() for d in ds}
    for r in rows:
        r["group"] = assign.get(r["dialogue_id"])
    write_json(R.p("ranking.json"), {"time": now(), "seed": PCFG["seed"] + 1, "groups": groups, "rows": rows,
                                     "eligible_counts": {t: sum(r[t]["eligible"] for r in rows) for t in ("T1", "T2", "T3")}})
    print("eligible", {t: sum(r[t]["eligible"] for r in rows) for t in ("T1", "T2", "T3")})
    for g, ds in groups.items():
        print(g, ds)


# ------------------------------------------------------------------ shared: dialogue + card inputs
def dialogue_obj(R, did):
    by = G.mintrec_rows(R.cfg)
    return G.dialogue(R.cfg, by, did)


def card_inputs(an, target):
    ev = "\n".join(f"- line {e['utt']}: {e['fact']}" for e in an["events"]) or "(none)"
    dp = "\n".join(f"- {d['from_utt']} -> {d['to_utt']} ({d['type']}): {d['what']}" for d in an["dependencies"]) or "(none)"
    om = open_moments(an)
    if target == "T3" and not om:
        om = []
    oms = "\n".join(f"- {x['utt']} | {x['text_reading']} | {'; '.join(x['alternatives'])}" for x in om) or "(none)"
    return ev, dp, oms, [x["utt"] for x in om]


def card_check(sch, D, open_utts, deps):
    utts = {c["utt"] for c in D["clips"]}
    dur = {c["utt"]: c["dur"] for c in D["clips"]}

    def check(d):
        errs = schema_errors(sch, d)
        if errs:
            return errs
        ids = {e["id"] for e in d["entries"]}
        for e in d["entries"]:
            if e["utt"] not in utts:
                errs.append(f"{e['id']}: line {e['utt']} not in scene")
        for f in d["in_scene_facts"]:
            if f["utt"] not in utts:
                errs.append(f"{f['id']}: line not in scene")
            elif f["clip_time_s"] > dur[f["utt"]] + 1.0:
                errs.append(f"{f['id']}: time beyond clip")
        if set(d["candidate_points"]) - ids:
            errs.append("candidate_points cite unknown ids")
        got = {x["utt"] for x in d["text_reading_check"]}
        if not set(open_utts) <= got:
            errs.append(f"text_reading_check must cover open moments {sorted(open_utts)}")
        return errs
    return check


# ------------------------------------------------------------------ stage: cards
def group_of(R):
    rk = read_json(R.p("ranking.json"))
    return {d: g for g, ds in rk["groups"].items() for d in ds}


def cmd_cards(R, a):
    if not (a.approved or R.mock):
        raise SystemExit("API run refused without --approved")
    grp = group_of(R)
    ann = {r["dialogue_id"]: r["output"] for r in read_jsonl(R.p("text_annot.jsonl"))}
    sys_t, user_t = G.prompt("tqa_card_v1")
    sch = G.schema("tqa_card_v1")
    outp = R.p("cards.jsonl")
    done = {r["dialogue_id"] for r in read_jsonl(outp)}
    R.ctx.snapshot("cards_start")

    def work(did):
        if did in done:
            return
        D = dialogue_obj(R, did)
        ev, dp, oms, open_utts = card_inputs(ann[did], "all")      # same card inputs for every group (no target leak)
        user = fill(user_t, dialogue_id=did, n_clips=len(D["clips"]), clip_total_s=D["total_s"], transcript=D["transcript"],
                    events=ev, dependencies=dp, open_moments=oms, schema=json.dumps(sch, ensure_ascii=False))
        try:
            r = R.ctx.caller().call(R.ctx.req("tqa_card", f"c{did}", sys_t, user, D["media"], D["total_s"]),
                                    card_check(sch, D, open_utts, ann[did]["dependencies"]), "tqa-card-v1")
        except CallFailed as e:
            with LOCK:
                append_jsonl(R.p("failed.jsonl"), {"time": now(), "stage": "card", "id": did, "kind": e.kind, "error": str(e)[:300]})
            print("FAIL card", did, e.kind, flush=True); return
        with LOCK:
            append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "model": r.model, "cache_key": r.cache_key,
                                "usage": r.usage, "open_utts_sent": open_utts, "output": r.data, **G.STATUS})
        o = r.data
        print(f"card {did} verdict={o['scene_verdict']} facts={sum(f['verified'] for f in o['in_scene_facts'])} "
              f"open={[(x['utt'], x['verdict'], x['kind']) for x in o['text_reading_check']]}", flush=True)
    with ThreadPoolExecutor(int(PCFG["workers"])) as ex:
        list(ex.map(work, sorted(grp)))
    R.ctx.snapshot("cards_end")


# ------------------------------------------------------------------ stage: generate
TARGET_BLOCKS = {
    "T1": """Target T1 (answer alignment). Ask WHY a person did or said something at one moment, or what they wanted by it. The correct option answers that why.
Distractors: at least two must be built from verified in_scene_facts (verified=true) and offered as the reason (role true_fact_wrong_reason or wrong_cause), e.g. "Because the other woman was hiding a box" when that really happened but is not why. The others may be wrong_mind or wrong_person. All four options must be reasons of the same kind (all motives, or all causes); none may be a bare action description.
The transcript may contain the answer; that is allowed for T1, but the correct option must not reuse the distinctive words of any line, and the question must not be answerable from the question and options alone.""",
    "T2": """Target T2 (cross-turn dialogue understanding). Ask about a link between two or more lines, preferably one from dependency_check with holds=yes: what a reply responds to, who or what a pronoun or "that" refers to, what someone has just learned or revealed, or why a reaction happens. The answer must need at least two lines spoken by different people.
Distractors: wrong_person (true of another speaker), wrong_time (true of an earlier or later line), wrong_cause (another real event of the scene offered as the cause), or true_fact_wrong_reason. Each must be a real element of the scene with fact_ids where possible. The transcript may contain the answer; that is allowed for T2, but a single line's words must not be enough.""",
    "T3": """Target T3 (social-mind reasoning). Use only moments marked confirmed_open in text_reading_check, or candidate_points whose competing interpretation is plausible from the transcript. Ask what the person feels, believes, knows or wants at that moment.
Choose the subtype honestly and set target_category:
- T3a_contextual_mind: the state is resolved by combining several lines or people (what someone knows, who they are protecting, what they assume the other knows). The transcript may support it, but no single line states it.
- T3b_nonverbal_mind: the state is resolved by tone of voice, face, gesture or timing, and the words alone point to a different reading. One distractor must be the transcript-only reading (role transcript_reading).
Other distractors: wrong_mind (a competing interpretation ruled out by named evidence), wrong_person, wrong_time. If no moment qualifies, skip with the reason.""",
}


def gen_check(sch, D, n_q, card, target):
    clip = {c["utt"]: c for c in D["clips"]}
    fact_ids = {f["id"] for f in card["in_scene_facts"]} | {e["id"] for e in card["entries"]}
    allowed = {"T1": ["T1_answer_alignment"], "T2": ["T2_cross_turn"], "T3": ["T3a_contextual_mind", "T3b_nonverbal_mind"]}[target]

    def check(d):
        errs = schema_errors(sch, d)
        if errs:
            return errs
        slots = [q["slot"] for q in d["questions"]] + [s["slot"] for s in d["skipped"]]
        if sorted(slots) != list(range(1, n_q + 1)):
            errs.append(f"slots 1..{n_q} must each appear once in questions or skipped")
        for q in d["questions"]:
            t = q["qid"]
            if [o["label"] for o in q["options"]] != list("ABCD"):
                errs.append(f"{t}: options A-D in order")
            if [o["label"] for o in q["options"] if o["role"] == "correct"] != [q["answer"]]:
                errs.append(f"{t}: exactly one correct option = answer")
            if q["target_category"] not in allowed:
                errs.append(f"{t}: target_category must be one of {allowed}")
            ids = {e["id"] for e in q["evidence"]}
            for e in q["evidence"]:
                if e["utt"] not in clip:
                    errs.append(f"{t}: evidence {e['id']} line {e['utt']} not in scene")
                elif e["clip_time_s"] > clip[e["utt"]]["dur"] + 1.0:
                    errs.append(f"{t}: evidence {e['id']} time beyond clip")
            for s in q["cot"]:
                if set(s["uses"]) - ids:
                    errs.append(f"{t}: cot cites unknown evidence")
            for o in q["options"]:
                if o["role"] != "correct" and not o["ruled_out_by"].strip():
                    errs.append(f"{t}: option {o['label']} needs ruled_out_by")
                if set(o["fact_ids"]) - fact_ids:
                    errs.append(f"{t}: option {o['label']} fact_ids unknown")
            if set(q["card_entries"]) - fact_ids:
                errs.append(f"{t}: card_entries unknown")
            if set(q["anchor_utts"]) - set(clip):
                errs.append(f"{t}: anchor_utts not in scene")
            if q["gap_dependency"]:
                errs.append(f"{t}: gap_dependency true is not allowed; skip instead")
        return errs
    return check


def target_of(group):
    return group.split("_")[0]


def cmd_generate(R, a):
    if not (a.approved or R.mock):
        raise SystemExit("API run refused without --approved")
    grp = group_of(R)
    cards = {r["dialogue_id"]: r for r in read_jsonl(R.p("cards.jsonl"))}
    sys_t, user_t = G.prompt("tqa_generate_v1")
    sch = G.schema("tqa_qa_v1")
    n_q = int(PCFG["max_questions_per_dialogue"])
    outp = R.p("generated.jsonl")
    done = {r["dialogue_id"] for r in read_jsonl(outp)}
    R.ctx.snapshot("generate_start")

    def work(did):
        if did in done or did not in cards:
            return
        card = cards[did]["output"]
        tgt = target_of(grp[did])
        if card["scene_verdict"] != "usable" and not any(f["verified"] for f in card["in_scene_facts"]):
            with LOCK:
                append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "group": grp[did], "target": tgt,
                                    "skipped_before_generation": True, "reason": card["skip_reason"],
                                    "output": {"questions": [], "skipped": [{"slot": i, "reason": "card: " + card["skip_reason"]} for i in range(1, n_q + 1)]}})
            print("gen-skip", did, flush=True); return
        D = dialogue_obj(R, did)
        tlabel = {"T1": "T1_answer_alignment", "T2": "T2_cross_turn", "T3": "T3a_contextual_mind or T3b_nonverbal_mind"}[tgt]
        system = fill(sys_t, max_q=n_q, target=tlabel, target_block=TARGET_BLOCKS[tgt])
        user = fill(user_t, dialogue_id=did, n_clips=len(D["clips"]), clip_total_s=D["total_s"], transcript=D["transcript"],
                    card=json.dumps(card, ensure_ascii=False, indent=1), schema=json.dumps(sch, ensure_ascii=False))
        try:
            r = R.ctx.caller().call(R.ctx.req("tqa_generate", f"g{did}", system, user, D["media"], D["total_s"]),
                                    gen_check(sch, D, n_q, card, tgt), "tqa-gen-v1")
        except CallFailed as e:
            with LOCK:
                append_jsonl(R.p("failed.jsonl"), {"time": now(), "stage": "generate", "id": did, "kind": e.kind, "error": str(e)[:300]})
            print("FAIL gen", did, e.kind, flush=True); return
        with LOCK:
            append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "group": grp[did], "target": tgt,
                                "skipped_before_generation": False, "model": r.model, "cache_key": r.cache_key, "usage": r.usage,
                                "output": r.data, **G.STATUS})
        print(f"gen {did} {grp[did]} q={len(r.data['questions'])}", flush=True)
    with ThreadPoolExecutor(int(PCFG["workers"])) as ex:
        list(ex.map(work, sorted(grp)))
    R.ctx.snapshot("generate_end")


# ------------------------------------------------------------------ stage: verify (blinded, unchanged verifiers)
def as_gdqa_q(q):
    """Shape a tqa question for the unchanged gdqa verifiers/decide(): audit role names are passed as written."""
    return {**q, "slot": q["slot"], "speakers_involved": q.get("speakers_involved", [])}


def cmd_verify(R, a):
    if not (a.approved or R.mock):
        raise SystemExit("API run refused without --approved")
    gens = [g for g in read_jsonl(R.p("generated.jsonl")) if g["output"]["questions"]]
    outp = R.p("verified.jsonl")
    done = {r["qid_key"] for r in read_jsonl(outp)}
    R.ctx.snapshot("verify_start")

    def work(g):
        did = g["dialogue_id"]
        D = dialogue_obj(R, did)
        for q in g["output"]["questions"]:
            key = f"{did}:{q['qid']}"
            if key in done:
                continue
            bid = blind_id(PROTO, did, q["qid"])        # verifiers see only this id, the scene and the question
            v = G.verify_question(R.ctx, D, bid, as_gdqa_q(q))
            with LOCK:
                append_jsonl(outp, {"protocol": PROTO, "time": now(), "dialogue_id": did, "qid": q["qid"], "qid_key": key,
                                    "blind_item_id": bid, **v, **G.STATUS})
            print(f"ver {key} errors={len(v['errors'])}", flush=True)
    with ThreadPoolExecutor(int(PCFG["workers"])) as ex:
        list(ex.map(work, gens))
    R.ctx.snapshot("verify_end")
    if R.ctx.budget:
        print("budget", R.ctx.budget.snapshot(), flush=True)


# ------------------------------------------------------------------ stage: score (offline)
def decide(q, v, D, tgt_cat):
    """gdqa decide() for shared checks, then per-target rules (user 2026-11-29)."""
    status, hard, review, m = G.decide(as_gdqa_q(q), v, D, R_CFG)
    hard, review = set(hard), set(review)
    tq = v.get("text_qonly") or []
    # question-only shortcut: hard only if every run is a confident hit (same as local_m2 decide_v2)
    if "shortcut:question_options_only" in hard and not (tq and all(r["correct"] and r["confidence"] in ("medium", "high") for r in tq)):
        hard.discard("shortcut:question_options_only"); review.add("shortcut:question_options_only_single_run")
    ts = "modality:claimed_av_but_transcript_suffices"
    if tgt_cat != "T3b_nonverbal_mind":                     # transcript sufficiency is a hard reject only for T3b
        hard.discard(ts); review.discard("modality:text_sufficient")     # label only (m["transcript_sufficient"])
    else:
        tt = v.get("text_transcript") or []
        if tt and all(r["correct"] and r["confidence"] in ("medium", "high") for r in tt):
            hard.add("T3b:transcript_suffices")
    su = "tom:single_utterance_inference"
    if su in hard:
        hard.discard(su)
        if tgt_cat in ("T2_cross_turn", "T3a_contextual_mind"):
            hard.add(f"{tgt_cat}:single_utterance")
        else:
            review.add(su)
    if tgt_cat == "T2_cross_turn" and len(set(q["anchor_utts"]) | {e["utt"] for e in q["evidence"]}) < 2:
        hard.add("T2:single_line_evidence")
    if "tom:action_or_event_recall" in hard and tgt_cat in ("T1_answer_alignment", "T2_cross_turn"):
        hard.discard("tom:action_or_event_recall"); review.add("tom:action_or_event_recall")
    if "tom:cross_utterance_tom" in hard:
        hard.discard("tom:cross_utterance_tom")
    tt_ = v.get("text_transcript") or []
    m["transcript_sufficient"] = bool(tt_) and all(r["correct"] and r["confidence"] in ("medium", "high") for r in tt_)
    roles = Counter(o["role"] for o in q["options"] if o["role"] != "correct")
    m["distractor_roles"] = dict(roles)
    m["n_fact_bound_distractors"] = sum(1 for o in q["options"] if o["role"] != "correct" and o["fact_ids"])
    if tgt_cat == "T1_answer_alignment" and m["n_fact_bound_distractors"] < 2:
        review.add("T1:fewer_than_2_fact_bound_distractors")
    if tgt_cat == "T3b_nonverbal_mind" and "transcript_reading" not in roles:
        review.add("T3b:no_transcript_reading_distractor")
    hard, review = sorted(hard), sorted(review)
    status = "auto_rejected" if hard else ("needs_review" if review else "auto_accepted")
    return status, hard, review, m


R_CFG = None


def cmd_score(R, a):
    global R_CFG
    R_CFG = R.cfg
    grp = group_of(R)
    gens = read_jsonl(R.p("generated.jsonl"))
    vers = {r["qid_key"]: r for r in read_jsonl(R.p("verified.jsonl"))}
    ibt = G.IBText(R.cfg)
    rows = []
    for g in gens:
        did = g["dialogue_id"]
        if not g["output"]["questions"]:
            continue
        D = dialogue_obj(R, did)
        for q in g["output"]["questions"]:
            key = f"{did}:{q['qid']}"
            v = vers.get(key)
            if v is None:
                continue
            status, hard, review, m = decide(q, v, D, q["target_category"])
            leak = ibt.hits([q["question"]] + [o["text"] for o in q["options"]])
            if leak:
                review.append("leak:intentbench_ngram")
                status = status if status == "auto_rejected" else "needs_review"
            rows.append({"uid": key, "dialogue_id": did, "group": grp[did], "target": g["target"], "target_category": q["target_category"],
                         "question": q["question"], "answer": q["answer"], "options": q["options"], "status": status,
                         "hard_reasons": hard, "review_reasons": review, "intentbench_ngram_hits": leak, **m, **G.STATUS})
    with open(R.p("scored_questions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = summarize(R, rows, gens)
    write_json(R.p("summary.json"), summ)
    print(json.dumps(summ["by_group"], ensure_ascii=False, indent=1))


def summarize(R, rows, gens):
    grp = group_of(R)
    by = {}
    for gname in GROUPS:
        dids = [d for d, x in grp.items() if x == gname]
        Rg = [r for r in rows if r["group"] == gname]
        qo = [r for r in Rg if r["text_qonly_correct"] and all(r["text_qonly_correct"])]
        tt = [r for r in Rg if r["text_transcript_correct"] and all(r["text_transcript_correct"])]
        by[gname] = {"dialogues": len(dids), "questions": len(Rg),
                     "dialogues_with_questions": len({r["dialogue_id"] for r in Rg}),
                     "status": dict(Counter(r["status"] for r in Rg)),
                     "passed_or_review": sum(r["status"] != "auto_rejected" for r in Rg),
                     "per_dialogue_pass": round(sum(r["status"] != "auto_rejected" for r in Rg) / max(1, len(dids)), 2),
                     "qonly_both_correct": len(qo), "transcript_both_correct": len(tt),
                     "hard_reasons": dict(Counter(h for r in Rg for h in r["hard_reasons"])),
                     "target_category": dict(Counter(r["target_category"] for r in Rg))}
    skipped = [{"dialogue_id": g["dialogue_id"], "group": g.get("group"), **s} for g in gens for s in g["output"]["skipped"]]
    write_json(R.p("skipped_slots.json"), skipped)
    return {"time": now(), "by_group": by, "n_questions": len(rows), "n_skipped_slots": len(skipped)}


# ------------------------------------------------------------------ mock teacher (offline self-test)
def mock_responder(req):
    u = req.user
    rng = random.Random(req.item_id)
    if req.task == "tqa_annot":
        utts = [int(x) for x in re.findall(r"^(\d+) \|", u, re.M)]
        return {"lines": [{"utt": t, "text_reading": "mock reading", "state_type": "emotion",
                           "confidence": rng.choice(["high", "medium", "low"]), "alternatives": ["alt"] if rng.random() < .5 else [],
                           "settled_by_later_line": None, "needs_prior_context": False} for t in utts],
                "dependencies": [{"from_utt": utts[i + 1], "to_utt": utts[i], "type": rng.choice(["reply", "reference", "cause"]),
                                  "what": "mock"} for i in range(min(3, len(utts) - 1))],
                "events": [{"utt": t, "fact": f"mock fact {t}", "actor": f"speaker of line {t}"} for t in utts[:rng.randint(2, 7)]],
                "flags": {"show_knowledge_needed": False, "laugh_track_only_cue": False, "sarcasm_spelled_out_at": []}}
    if req.task == "tqa_card":
        utts = [int(x) for x in re.findall(r"^(\d+) \| \d", u, re.M)]
        om = [int(x) for x in re.findall(r"^- (\d+) \| ", u.split("Open moments")[1], re.M)]
        return {"entries": [{"id": "c1", "utt": utts[0], "person": "speaker of line", "observations": [{"modality": "face", "clip_time_s": 0.5, "fact": "x"}],
                             "inferred_state": {"type": "emotion", "state": "x"}, "confidence": "high",
                             "competing_interpretations": [{"state": "y", "plausible_from_transcript": True, "ruled_out_by": "x"}],
                             "transcript_alone": "leaves_open"}],
                "candidate_points": ["c1"], "scene_verdict": "usable", "skip_reason": "",
                "in_scene_facts": [{"id": f"f{i}", "utt": t, "clip_time_s": 0.3, "fact": "mock", "source": "transcript_event", "verified": True}
                                   for i, t in enumerate(utts[:3], 1)],
                "text_reading_check": [{"utt": t, "verdict": "confirmed_open", "kind": "nonverbal", "deciding_observation": "x"} for t in om],
                "dependency_check": []}
    if req.task == "tqa_generate":
        utts = [int(x) for x in re.findall(r"^(\d+) \| \d", u, re.M)]
        cat = re.search(r"target_category: ([A-Za-z0-9_]+)", req.system).group(1)
        cat = "T3b_nonverbal_mind" if cat.startswith("T3a") else cat
        a, b = utts[0], utts[1]
        q = {"qid": "q1", "slot": 1, "target_category": cat, "capability": "belief", "question": f"Mock: what does the speaker of line {a} want?",
             "options": [{"label": l, "text": ["he wants to leave quietly now", "the cart was moved by someone", "she planned the party early", "they feel calm about the news"]["ABCD".index(l)], "role": r, "ruled_out_by": "" if r == "correct" else "e1",
                          "fact_ids": ["f1"] if r == "true_fact_wrong_reason" else []}
                         for l, r in zip("ABCD", ["correct", "true_fact_wrong_reason", "wrong_person", "transcript_reading"])],
             "answer": "A", "evidence": [{"id": "e1", "utt": a, "modality": "prosody", "clip_time_s": 0.5, "observation": "x"},
                                         {"id": "e2", "utt": b, "modality": "face", "clip_time_s": 0.5, "observation": "y"}],
             "cot": [{"step": 1, "text": "x", "uses": ["e1"]}, {"step": 2, "text": "A", "uses": ["e2"]}],
             "modality_requirement": "audio_visual", "modality_reason": "mock", "speakers_involved": ["a", "b"],
             "gap_dependency": False, "card_entries": ["c1"], "anchor_utts": [a, b]}
        return {"questions": [q], "skipped": [{"slot": 2, "reason": "mock skip"}]}
    if req.task.startswith("gdqa_") or req.task in ("gdqa_blind", "gdqa_audit"):
        return G.mock_responder(req)
    raise ValueError(req.task)


def cmd_selftest(_):
    R = Run(mock=True)
    import shutil
    if R.out.exists():
        shutil.rmtree(R.out)
    R.out.mkdir(parents=True)
    ns = argparse.Namespace(approved=False, no_fp=True)
    cmd_select(R, ns)
    cmd_annotate(R, ns)
    cmd_rank(R, ns)
    cmd_cards(R, ns)
    cmd_generate(R, ns)
    cmd_verify(R, ns)
    cmd_score(R, ns)
    # blinding check: no verifier request mentions group, target or arm names
    reqs = read_jsonl(R.p("requests.jsonl"))
    bad = [r for r in reqs if r["task"].startswith("gdqa_") and re.search(r"T[123]|targeted|random|tqa", r["item_id"])]
    lab = [r for r in R.ctx.teacher.calls if r.task == "tqa_annot"]
    leaks = [r.item_id for r in lab if any(f"| {x} |" in r.user for x in ("Joke", "Taunt", "Complain", "Praise", "Oppose"))]
    gen_tasks = {r.task for r in R.ctx.teacher.calls}
    print("SELFTEST verifier item ids with group/target:", len(bad), "| annotation label leaks:", len(leaks), "| tasks:", sorted(gen_tasks))
    assert not bad and not leaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "annotate", "rank", "cards", "generate", "verify", "score", "selftest"])
    ap.add_argument("--approved", action="store_true"); ap.add_argument("--no-fp", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return cmd_selftest(a)
    R = Run()
    {"select": cmd_select, "annotate": cmd_annotate, "rank": cmd_rank, "cards": cmd_cards, "generate": cmd_generate,
     "verify": cmd_verify, "score": lambda R, a: (globals().__setitem__("R_CFG", R.cfg), cmd_score(R, a))}[a.cmd](R, a)


if __name__ == "__main__":
    main()

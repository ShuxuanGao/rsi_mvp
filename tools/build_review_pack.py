"""Build the human-review pack for Teacher Diagnosis full_v1. Offline only: no API calls.

Inputs (read-only): outputs/intentbench_defects_v2/diagnosis_records.jsonl and outputs/teacher_diagnosis_full_v1/*.
Outputs (outputs/human_review_v1/):
  triage_table.csv / .jsonl   all 790 cases, including ones never attributed or whose blind pass failed
  typical_cases.md / .json    typical attributed cases per category
  review_sample.json          20 frozen review cases (created once; never re-drawn)
  review.html                 review page (served by tools/review_server.py)
Reviewer verdicts go to reviews.jsonl via the server (append-only); this script never touches that file.
"""
from __future__ import annotations

import csv
import html
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi_mvp.jsonio import read_json, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

RECORDS = ROOT / "outputs/intentbench_defects_v2/diagnosis_records.jsonl"
FULL = ROOT / "outputs/teacher_diagnosis_full_v1"
V1 = ROOT / "outputs/teacher_diagnosis_pilot_v1/diagnoses.jsonl"
OUT = ROOT / "outputs/human_review_v1"
SEED = 20261118
QUOTA = {"social_reasoning": 6, "option_shortcut": 4, "audio_understanding": 2, "event_tracking": 2,
         "visual_perception": 2}
GT_QUOTA = {"gt_not_supported_by_blind": 2, "gt_ambiguous": 1, "benchmark_defect_suspected": 1}
LETTERS = "ABCDEFGHIJ"


def norm(x) -> str:
    return str(x).strip().rstrip(".)").lstrip("(").upper()


def load():
    recs = {r["case_id"]: r for r in read_jsonl(RECORDS)}
    man = read_json(FULL / "manifest.json")
    blind = {r["case_id"]: r for r in read_jsonl(FULL / "blind_answers.jsonl")}
    text = {r["case_id"]: r for r in read_jsonl(FULL / "text_only.jsonl")}
    attr = {r["case_id"]: r for r in read_jsonl(FULL / "attributions.jsonl")}
    comp = {r["case_id"]: r for r in read_json(FULL / "comparison.json")["cases"]}
    fails = defaultdict(list)
    for r in read_jsonl(FULL / "progress.jsonl"):
        if r.get("event") == "failed":
            fails[r["case_id"]].append(f"{r['stage']}:{r['kind']}")
    v1 = {r["case_id"]: r for r in read_jsonl(V1)} if V1.exists() else {}
    return recs, man, blind, text, attr, comp, fails, v1


def triage_rows(recs, man, blind, text, attr, comp, fails):
    rows = []
    for c in man["cases"]:
        cid = c["case_id"]
        sr = recs[cid]["source_record"]
        b, t, a, cp = blind.get(cid), text.get(cid), attr.get(cid), comp.get(cid)
        triage = cp["triage"] if cp else "blind_failed"
        rows.append({
            "case_id": cid, "question_id": sr["question_id"], "video_id": sr["video_id"],
            "video_path": recs[cid]["video"]["path"], "source_line": recs[cid]["provenance"]["line"],
            "question_type": sr["question_type"], "gt": sr["ground_truth"], "student": sr["prediction"],
            "blind_answer": norm(b["blind"]["answer"]) if b else None,
            "blind_confidence": b["blind"]["answer_confidence"] if b else None,
            "defensible_options": "".join(sorted(norm(x) for x in b["blind"]["defensible_options"])) if b else None,
            "option_defects": ";".join(sorted({d["type"] for d in b["blind"]["option_defects"]})) if b else None,
            "text_only_answer": norm(t["text_only"]["answer"]) if t else None,
            "blind_eq_gt": (norm(b["blind"]["answer"]) == sr["ground_truth"]) if b else None,
            "blind_eq_student": (norm(b["blind"]["answer"]) == sr["prediction"]) if b else None,
            "text_eq_gt": (norm(t["text_only"]["answer"]) == sr["ground_truth"]) if t else None,
            "triage": triage, "attributed": a is not None,
            "attribution_primary": a["attribution"]["primary_category"] if a else None,
            "attribution_secondary": ";".join(a["attribution"]["secondary_categories"]) if a else None,
            "attribution_confidence": a["attribution"]["confidence"] if a else None,
            "not_attributed_reason": None if a else ("blind pass failed" if triage == "blind_failed"
                                                     else f"triage={triage} (attribution gated to student_error_candidate)"),
            "failures": ";".join(fails.get(cid, [])) or None,
            "status": "teacher_hypothesis", "confirmed": False,
        })
    return rows


def doubts(sr, b, t, a, v1row) -> list[str]:
    """Rule-based questions for the reviewer; each names what to check."""
    d = []
    gt, st = sr["ground_truth"], sr["prediction"]
    if b is None:
        return ["Blind pass failed for this case; judge the GT from the video directly."]
    bd = b["blind"]
    ba = norm(bd["answer"])
    defens = {norm(x) for x in bd["defensible_options"]}
    if ba == st:
        d.append(f"Blind Teacher chose the Student's answer {st}, not GT {gt}. Is GT {gt} actually supported, "
                 f"or is the Student right?")
    elif ba != gt:
        d.append(f"Blind Teacher chose {ba}, which is neither GT {gt} nor Student {st}.")
    if len(defens) > 1:
        d.append(f"Blind pass marked several options as defensible ({', '.join(sorted(defens))}). "
                 f"Is exactly one option correct?")
    if t and norm(t["text_only"]["answer"]) == gt:
        d.append("Text-only probe (no video) picks GT. Check whether option wording alone gives the answer away.")
    if t and norm(t["text_only"]["answer"]) == st:
        d.append("Text-only probe (no video) picks the Student's answer, so the error may come from option wording "
                 "rather than the video.")
    for od in bd["option_defects"]:
        d.append(f"Reported option defect ({od['type']}, options {','.join(od['options'])}): {od['detail']}")
    obs = Counter(e["observability"] for e in bd["evidence"])
    if obs and set(obs) == {"clear"}:
        d.append("All evidence is self-rated 'clear'. Treat that rating as unverified and check each timestamp.")
    if any(e["modality"] in ("audio", "visual+audio") for e in bd["evidence"]):
        d.append("Evidence relies on audio/speech. Listen at the cited windows; quotes may be approximate or invented.")
    if len(bd["evidence"]) == 1:
        d.append("Only one evidence item supports the blind answer.")
    if a:
        at = a["attribution"]
        cat = at["primary_category"]
        q = {"social_reasoning": "Did the Student perceive the scene correctly and fail only at inferring "
                                 "intent/emotion? Or was a cue missed?",
             "option_shortcut": "Does the Student's option match surface words or a topic summary without answering "
                                "the question? Or is it a defensible answer?",
             "audio_understanding": "Is the deciding cue really in the audio (speech/tone), and is it audible?",
             "event_tracking": "Does the question point to a specific moment/order/speaker, and did the Student use "
                               "a different one?",
             "visual_perception": "Is the deciding visual cue (expression, gaze, gesture, object) visible at the "
                                  "cited time?",
             "unknown": "Teacher could not attribute; decide whether any category applies."}.get(cat)
        if q:
            d.append(f"Attribution {cat}: {q}")
        if at["confidence"] == "high":
            d.append("Attribution is self-rated high confidence, but it was made from text evidence only, "
                     "without the video.")
    if v1row and norm(v1row["diagnosis"]["teacher_answer"]) != ba:
        d.append(f"Pilot V1 (GT-visible) Teacher answered {norm(v1row['diagnosis']['teacher_answer'])}, "
                 f"blind answered {ba}. This disagreement suggests GT anchoring.")
    return d


def case_detail(cid, recs, blind, text, attr, comp, fails, v1, reason):
    r = recs[cid]
    sr = r["source_record"]
    b, t, a = blind.get(cid), text.get(cid), attr.get(cid)
    ev = b["blind"]["evidence"] if b else []
    refs = set(a["attribution"]["evidence_refs"]) if a else set()
    return {
        "case_id": cid, "question_id": sr["question_id"], "video_id": sr["video_id"],
        "video_path": r["video"]["path"], "video_sha256": r["video"]["sha256"],
        "source_file": r["provenance"]["source_file"], "source_line": r["provenance"]["line"],
        "question_type": sr["question_type"], "question": sr["question"], "options": sr["options"],
        "gt": sr["ground_truth"], "student": sr["prediction"], "student_raw_output": sr["raw_output"],
        "blind_answer": b["blind"]["answer"] if b else None,
        "blind_confidence": b["blind"]["answer_confidence"] if b else None,
        "defensible_options": b["blind"]["defensible_options"] if b else [],
        "question_moment": b["blind"]["question_moment"] if b else None,
        "duration_s": b["duration_s"] if b else None,
        "evidence": [{**e, "index": i, "cited_by_attribution": i in refs} for i, e in enumerate(ev)],
        "option_assessment": b["blind"]["option_assessment"] if b else [],
        "option_defects": b["blind"]["option_defects"] if b else [],
        "text_only_answer": t["text_only"]["answer"] if t else None,
        "text_only_reason": t["text_only"]["reason"] if t else None,
        "triage": comp[cid]["triage"] if cid in comp else "blind_failed",
        "attribution": a["attribution"] if a else None,
        "v1_pilot": ({"teacher_answer": v1[cid]["diagnosis"]["teacher_answer"],
                      "gt_assessment": v1[cid]["diagnosis"]["gt_assessment"],
                      "primary_category": v1[cid]["diagnosis"]["primary_category"]} if cid in v1 else None),
        "doubts": doubts(sr, b, t, a, v1.get(cid)),
        "failures": fails.get(cid, []),
        "trace": {"blind_cache_key": b["cache_key"] if b else None, "text_cache_key": t["cache_key"] if t else None,
                  "attribution_cache_key": a["cache_key"] if a else None},
        "selection_reason": reason,
        "status": "teacher_hypothesis", "confirmed": False,
    }


def pick(pool: list[dict], k: int, rng: random.Random, used_videos: set) -> list[dict]:
    """Seeded pick; prefers unseen question types; one case per video across the whole sample."""
    pool = sorted(pool, key=lambda r: r["case_id"])
    rng.shuffle(pool)
    got, seen_qt = [], set()
    for pass_ in (0, 1):
        for r in pool:
            if len(got) == k:
                return got
            if r["video_id"] in used_videos or r in got:
                continue
            if pass_ == 0 and r["question_type"] in seen_qt:
                continue
            got.append(r)
            seen_qt.add(r["question_type"])
            used_videos.add(r["video_id"])
    if len(got) < k:
        raise SystemExit(f"only {len(got)}/{k} cases available")
    return got


def build_sample(rows, recs, blind, text, attr, comp, fails, v1):
    path = OUT / "review_sample.json"
    if path.exists():
        s = read_json(path)
        print(f"review_sample.json exists ({len(s['cases'])} cases); reusing the frozen sample")
        return s
    rng = random.Random(SEED)
    used = set()
    chosen = []
    for cat, k in QUOTA.items():
        pool = [r for r in rows if r["attribution_primary"] == cat]
        for r in pick(pool, k, rng, used):
            chosen.append((r["case_id"], f"attribution={cat}", cat))
    for tri, k in GT_QUOTA.items():
        pool = [r for r in rows if r["triage"] == tri]
        for r in pick(pool, k, rng, used):
            chosen.append((r["case_id"], f"triage={tri}", "gt_conflict_or_ambiguous"))
    cases = []
    for i, (cid, reason, group) in enumerate(chosen):
        d = case_detail(cid, recs, blind, text, attr, comp, fails, v1, reason)
        d["review_index"], d["review_group"] = i, group
        cases.append(d)
    s = {"schema_version": "review-sample-v1", "seed": SEED, "quota": QUOTA, "gt_quota": GT_QUOTA,
         "rule": ("per group: sort pool by case_id, random.Random(seed).shuffle (one RNG shared across groups in "
                  "the listed order), take cases preferring question types not yet taken in that group, at most "
                  "one case per video across the whole sample"),
         "inputs": {"records": str(RECORDS), "records_sha256": sha256_file(RECORDS),
                    "attributions_sha256": sha256_file(FULL / "attributions.jsonl"),
                    "blind_sha256": sha256_file(FULL / "blind_answers.jsonl")},
         "evaluation_only": True, "training_eligible": False, "cases": cases}
    write_json(path, s)
    return s


def typical(rows, recs, blind, text, attr, comp, fails, v1):
    """Up to 3 per attribution category: prefer high confidence, >=2 cited evidence, distinct question types."""
    out = {}
    for cat in sorted({r["attribution_primary"] for r in rows if r["attribution_primary"]}):
        pool = [r for r in rows if r["attribution_primary"] == cat]
        def score(r):
            a = attr[r["case_id"]]["attribution"]
            return ({"high": 0, "medium": 1, "low": 2}[a["confidence"]], -len(a["evidence_refs"]), r["case_id"])
        pool.sort(key=score)
        got, qts, vids = [], set(), set()
        for r in pool:
            if len(got) == 3:
                break
            if r["question_type"] in qts or r["video_id"] in vids:
                continue
            got.append(case_detail(r["case_id"], recs, blind, text, attr, comp, fails, v1, f"typical {cat}"))
            qts.add(r["question_type"]); vids.add(r["video_id"])
        out[cat] = {"n": len(pool), "confidence": dict(Counter(attr[r["case_id"]]["attribution"]["confidence"] for r in pool)),
                    "question_type": dict(Counter(r["question_type"] for r in pool)), "examples": got}
    write_json(OUT / "typical_cases.json", out)
    L = ["# Typical attributed cases (Teacher hypotheses, unreviewed)", "",
         "Selection: high confidence first, most cited evidence, distinct question types and videos. "
         "These are illustrations, not representative samples.", ""]
    for cat, v in out.items():
        L += [f"## {cat} (n={v['n']}; confidence {v['confidence']})", ""]
        for e in v["examples"]:
            ev = "; ".join(f"[{x['start_s']}-{x['end_s']}s {x['modality']}] {x['observation']}"
                           for x in e["evidence"] if x["cited_by_attribution"])
            L += [f"- **{e['case_id']}** ({e['question_type']}) GT {e['gt']} / Student {e['student']} / "
                  f"blind {e['blind_answer']} / text-only {e['text_only_answer']}",
                  f"  - Q: {e['question']}", f"  - Options: {' | '.join(e['options'])}",
                  f"  - Hypothesis: {e['attribution']['student_error_hypothesis']}", f"  - Evidence: {ev}", ""]
    (OUT / "typical_cases.md").write_text("\n".join(L), encoding="utf-8")
    return out


def write_html(sample):
    tpl = (ROOT / "tools" / "review_page_template.html").read_text(encoding="utf-8")
    data = json.dumps(sample["cases"], ensure_ascii=False).replace("</", "<\\/")
    page = tpl.replace("/*__CASES__*/[]", data).replace("__TITLE__", html.escape("Teacher Diagnosis human review v1"))
    (OUT / "review.html").write_text(page, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs, man, blind, text, attr, comp, fails, v1 = load()
    rows = triage_rows(recs, man, blind, text, attr, comp, fails)
    assert len(rows) == len(man["cases"]) == len({r["case_id"] for r in rows})
    write_jsonl(OUT / "triage_table.jsonl", rows)
    with open(OUT / "triage_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    typ = typical(rows, recs, blind, text, attr, comp, fails, v1)
    sample = build_sample(rows, recs, blind, text, attr, comp, fails, v1)
    write_html(sample)
    print(json.dumps({"triage_rows": len(rows), "triage": dict(Counter(r["triage"] for r in rows)),
                      "attributed": sum(r["attributed"] for r in rows),
                      "typical": {k: len(v["examples"]) for k, v in typ.items()},
                      "sample": dict(Counter(c["review_group"] for c in sample["cases"]))}, indent=1))


if __name__ == "__main__":
    main()

"""Offline summary of teacher_diagnosis_pilot outputs. Read-only on inputs; writes summary + review checklist.

Grouping (a reading aid over Teacher hypotheses, not confirmed labels):
  gt_ambiguous_or_insufficient : gt_assessment != supported, or primary == unknown, or teacher_answer == uncertain
  perception                   : primary in {visual_perception, audio_understanding, event_tracking} and GT supported
  social_reasoning             : primary == social_reasoning and GT supported
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi_mvp.jsonio import read_json, read_jsonl, write_json  # noqa: E402

PERCEPTION = {"visual_perception", "audio_understanding", "event_tracking"}


def group(r: dict) -> str:
    d = r["diagnosis"]
    ta = d["teacher_answer"].strip().rstrip(".").upper()
    if d["gt_assessment"] != "supported" or d["primary_category"] == "unknown" or ta == "UNCERTAIN":
        return "gt_ambiguous_or_insufficient"
    if ta != r["ground_truth"]:
        return "gt_ambiguous_or_insufficient"  # Teacher picked a third option while calling GT supported
    return "perception" if d["primary_category"] in PERCEPTION else "social_reasoning"


def main(out_dir: str = "outputs/teacher_diagnosis_pilot_v1") -> None:
    out = ROOT / out_dir
    man = read_json(out / "sample_manifest.json")
    rows = read_jsonl(out / "diagnoses.jsonl")
    ids = [r["case_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate case rows"
    assert all(r["teacher_status"] == "teacher_hypothesis" and r["confirmed"] is False for r in rows)
    missing = [c["case_id"] for c in man["cases"] if c["case_id"] not in set(ids)]
    for r in rows:
        r["_group"] = group(r)
    D = lambda f: Counter(f(r) for r in rows)  # noqa: E731
    summary = {
        "n_sampled": len(man["cases"]), "n_diagnosed": len(rows), "missing": missing,
        "group": D(lambda r: r["_group"]),
        "primary_category": D(lambda r: r["diagnosis"]["primary_category"]),
        "secondary_categories": Counter(c for r in rows for c in r["diagnosis"]["secondary_categories"]),
        "gt_assessment": D(lambda r: r["diagnosis"]["gt_assessment"]),
        "confidence": D(lambda r: r["diagnosis"]["confidence"]),
        "teacher_vs_gt": D(lambda r: "agrees_gt" if r["flags"]["teacher_agrees_with_gt"] else
                           "agrees_student" if r["flags"]["teacher_agrees_with_student"] else
                           "uncertain" if r["diagnosis"]["teacher_answer"].strip().upper().startswith("UNCERTAIN")
                           else "other_option"),
        "by_stratum": {s: dict(Counter(r["_group"] for r in rows if r["stratum"] == s))
                       for s in sorted({r["stratum"] for r in rows})},
        "evidence_modality": Counter(e["modality"] for r in rows for e in r["diagnosis"]["evidence"]),
        "evidence_observability": Counter(e["observability"] for r in rows for e in r["diagnosis"]["evidence"]),
        "derived_media_cases": [r["case_id"] for r in rows if r["media"]["derived"]],
        "note": "All labels are Teacher hypotheses pending human review; not capability failure rates.",
    }
    summary = json.loads(json.dumps(summary))
    cases = []
    for r in sorted(rows, key=lambda r: (r["_group"], r["diagnosis"]["primary_category"], r["case_id"])):
        d = r["diagnosis"]
        cases.append({"case_id": r["case_id"], "stratum": r["stratum"], "group": r["_group"],
                      "gt": r["ground_truth"], "student": r["student"]["prediction"],
                      "teacher_answer": d["teacher_answer"], "gt_assessment": d["gt_assessment"],
                      "primary": d["primary_category"], "secondary": d["secondary_categories"],
                      "confidence": d["confidence"], "confidence_score": d["confidence_score"],
                      "question": r["question"], "options": r["options"],
                      "moment": [d["question_moment"]["start_s"], d["question_moment"]["end_s"]],
                      "rationale": d["diagnosis_rationale"], "gt_reason": d["gt_assessment_reason"],
                      "review_items": d["human_verification_items"]})
    write_json(out / "pilot_summary.json", {"summary": summary, "cases": cases})
    # human review checklist (one row per check), status fields left blank for the reviewer
    lines = ["# Human review checklist: Teacher Diagnosis Pilot v1", "",
             "Fill `reviewer_verdict` with one of: agree / disagree / gt_wrong / cannot_tell. "
             "Nothing here is confirmed until reviewed.", ""]
    for c in cases:
        lines += [f"## {c['case_id']} ({c['stratum']}; group={c['group']})",
                  f"- Q: {c['question']}",
                  *[f"  - {o}" for o in c["options"]],
                  f"- GT {c['gt']} | Student {c['student']} | Teacher {c['teacher_answer']} | "
                  f"GT assessment {c['gt_assessment']} | primary {c['primary']} ({c['confidence']} "
                  f"{c['confidence_score']})",
                  f"- Teacher rationale: {c['rationale']}"]
        for h in c["review_items"]:
            ts = f"{h['start_s']}-{h['end_s']}s" if h["start_s"] is not None else "n/a"
            lines.append(f"- [ ] [{ts}] {h['check']}")
        lines += ["- reviewer_verdict: ", "- reviewer_category: ", "- reviewer: ", ""]
    (out / "human_review_checklist.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])

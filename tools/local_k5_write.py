"""Write the K=5 deliverables from stored results (offline, no API):
  badcase_signatures.jsonl, matched_videos.csv  (+ numbers used by the hand-written markdown files)
  python tools/local_k5_write.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi_mvp.jsonio import read_json, read_jsonl, write_json  # noqa: E402

OUT = ROOT / "outputs" / "local_k5_v1"
K5 = ["MlteErDn4to_q2_0", "uk0Ntd8lJ98_q4_0", "o7Ax6SRTGks_q1_9", "SQ8aRKG9660_q2_0", "b0yONlMjxjs_q23_0"]
R2 = {109, 117, 283, 964, 1330, 908, 909, 1070}


def main():
    sigs = list(read_jsonl(OUT / "signatures_raw.jsonl"))
    old = {r["case_id"]: r for r in read_jsonl(ROOT / "outputs/teacher_diagnosis_neon_v1/attribution_results.jsonl")}
    with open(OUT / "badcase_signatures.jsonl", "w", encoding="utf-8") as f:
        for r in sigs:
            s = r["signature"]
            dec = [e for e in s["key_evidence"] if e["role"] == "decisive"]
            o = old.get(r["badcase_id"], {})
            row = {"badcase_id": r["badcase_id"], "in_k5": r["badcase_id"] in K5,
                   "observed_error": s["observed_error"],
                   "required_reasoning": s["required_reasoning"],
                   "failed_step": s["failed_step"],
                   "hypothesized_error_mechanism": s["hypothesized_error_mechanism"],
                   "alternative_explanations": s["alternative_explanations"],
                   "evidence_modality": s["evidence_modality"],
                   "confidence": s["confidence"], "uncertain": s["uncertain"], "uncertainty_notes": s["uncertainty_notes"],
                   "evidence_reference": [{"id": e["id"], "start_s": e["start_s"], "end_s": e["end_s"], "modality": e["modality"],
                                           "role": e["role"], "perceivability": e["perceivability"]} for e in s["key_evidence"]],
                   "key_evidence": s["key_evidence"], "answer_key_check": s["answer_key_check"],
                   "transferable_structure": s["transferable_structure"],
                   "n_decisive_evidence": len(dec),
                   "prior_neon_attribution": {"primary_category": o.get("primary_category"),
                                              "secondary_categories": o.get("secondary_categories"),
                                              "status": "teacher_hypothesis (not used as input to this analysis)"},
                   "student_observed": {"prediction": r["student_prediction"], "reference": r["reference"],
                                        "reasoning_recorded": False},
                   "provenance": {"teacher_model": r["teacher_model"], "prompt_version": r["prompt_version"],
                                  "cache_key": r["cache_key"], "duration_s": r["duration_s"]},
                   "teacher_status": "teacher_hypothesis", "confirmed": False, "human_review_status": "pending",
                   "evaluation_only": True, "training_eligible": False}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    V = list(read_jsonl(OUT / "mintrec_verify.jsonl"))
    spec1, spec2 = read_json(OUT / "video_retrieval_spec_r1.json"), read_json(OUT / "video_retrieval_spec_r2.json")
    rec1 = {r["dialogue_id"]: r for r in csv.DictReader(open(OUT / "recall_candidates.csv", encoding="utf-8-sig"))
            if r["selected_for_verification"] == "True"}
    rec2 = {r["dialogue_id"]: r for r in csv.DictReader(open(OUT / "recall_candidates_r2.csv", encoding="utf-8-sig"))
            if r["selected_for_verification"] == "True"}
    rows = []
    for r in V:
        did = r["dialogue_id"]
        v = r["verification"]
        rc = rec2.get(str(did)) if did in R2 else rec1.get(str(did))
        cond = {c["id"]: c for c in v["conditions"]}
        ev = []
        for cid in sorted(cond):
            for e in cond[cid]["evidence"][:2]:
                ev.append(f"{cid}@line{e['line']}/{e['modality']}/t={e['clip_time_s']}: {e['observation'][:110]}")
        nc_ok = all(cond.get(k, {}).get("status") == "present" for k in ("nc1", "nc2", "nc3", "nc4", "nc5"))
        if v["overall_match"] == "strong" and nc_ok and v["question_feasible"] == "yes":
            decision = "candidate_match_pending_human"
        elif v["overall_match"] == "partial" and v["question_feasible"] in ("yes", "maybe"):
            decision = "weak_partial_needs_human"
        else:
            decision = "rejected_for_this_mechanism"
        rows.append({
            "dialogue_id": did, "source": r["source"], "split": r["split"], "recall_round": 2 if did in R2 else 1,
            "recall_rule": rc["rule"] if rc and "rule" in rc else ("R4_playful_label_with_reaction" if did in R2 else ""),
            "recall_line": rc["utt"] if rc else "", "recall_line_label": rc["label"] if rc else "",
            "lines_sent": f"{r['lines_sent'][0]}-{r['lines_sent'][-1]}", "n_clips": r["n_clips"], "clip_total_s": r["clip_total_s"],
            "mechanism_id": r["mechanism_id"],
            "nc1_surface_display": cond.get("nc1", {}).get("status"), "nc2_playful_nonliteral": cond.get("nc2", {}).get("status"),
            "nc3_reframing_cue": cond.get("nc3", {}).get("status"), "nc4_both_in_clips": cond.get("nc4", {}).get("status"),
            "nc5_literal_plausible": cond.get("nc5", {}).get("status"),
            "displayed_vs_actual": v["displayed_vs_actual"]["exists"],
            "displayed": v["displayed_vs_actual"]["displayed"], "actual": v["displayed_vs_actual"]["actual"],
            "evidence_complete": v["evidence_complete"]["status"],
            "knowledge_belief_distinguishable": v["knowledge_belief_distinguishable"]["status"],
            "outside_knowledge": v["outside_knowledge_needed"]["status"],
            "decisive_modalities": ";".join(v["decisive_modalities"]),
            "text_shortcut_lines": ";".join(str(x["line"]) for x in v["text_shortcut_lines"]),
            "question_feasible": v["question_feasible"], "overall_match": v["overall_match"], "verifier_confidence": v["confidence"],
            "decision": decision, "evidence_locations": " || ".join(ev), "uncertainty_and_notes": v["notes"],
            "teacher_status": "teacher_hypothesis", "human_review_status": "pending", "training_eligible": False})
    rows.sort(key=lambda x: (x["recall_round"], {"candidate_match_pending_human": 0, "weak_partial_needs_human": 1}.get(x["decision"], 2), x["dialogue_id"]))
    with open(OUT / "matched_videos.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    st = {"n_verified": len(rows), "by_round": dict(Counter(x["recall_round"] for x in rows)),
          "decision": dict(Counter(x["decision"] for x in rows)),
          "overall_match": dict(Counter(x["overall_match"] for x in rows)),
          "nc_status": {k: dict(Counter(x[k] for x in rows)) for k in
                        ("nc1_surface_display", "nc2_playful_nonliteral", "nc3_reframing_cue", "nc4_both_in_clips", "nc5_literal_plausible")},
          "nc_status_by_round": {rd: {k: dict(Counter(x[k] for x in rows if x["recall_round"] == rd)) for k in
                                      ("nc2_playful_nonliteral", "nc5_literal_plausible")} for rd in (1, 2)},
          "displayed_vs_actual": dict(Counter(x["displayed_vs_actual"] for x in rows)),
          "evidence_complete": dict(Counter(x["evidence_complete"] for x in rows)),
          "kb": dict(Counter(x["knowledge_belief_distinguishable"] for x in rows)),
          "outside": dict(Counter(x["outside_knowledge"] for x in rows)),
          "feasible": dict(Counter(x["question_feasible"] for x in rows))}
    write_json(OUT / "matched_videos_stats.json", st)
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

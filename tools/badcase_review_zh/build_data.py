"""Build outputs/badcase_review_zh_v1/review_data.json for the staged review site (offline, read-only on originals).
Stage material is split so the server can reveal it step by step. Missing translations fall back to ''.
  python -I tools/badcase_review_zh/build_data.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "badcase_review_zh_v1"
TD = ROOT / "outputs" / "teacher_diagnosis_neon_v1"
VID = Path("D:/dataset/IntentBench/videos")


def jl(p, key="case_id"):
    return {json.loads(l)[key]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def main():
    sample = [json.loads(l) for l in open(OUT / "sample_30.jsonl", encoding="utf-8")]
    ids = {s["case_id"] for s in sample}
    src = {k: v["source_record"] for k, v in jl(ROOT / "outputs/intentbench_defects_v2/diagnosis_records.jsonl").items() if k in ids}
    att, bl = jl(TD / "attribution_results.jsonl"), jl(TD / "blind_answers.jsonl")
    tr = jl(OUT / "translations.jsonl") if (OUT / "translations.jsonl").exists() else {}
    cases, n_tr = [], 0
    for i, s in enumerate(sample):
        cid = s["case_id"]; r = src[cid]; a = att[cid]; b = bl[cid]; t = tr.get(cid, {})
        n_tr += bool(t)
        asr = json.loads((OUT / "asr" / (Path(r["video_id"]).stem + ".json")).read_text(encoding="utf-8"))
        subs_zh = t.get("subtitles_zh") or [""] * len(asr["segments"])
        chk = a["human_verification_items"] or []
        ev = b["evidence"] or []
        cases.append({
            "case_id": cid, "index": i, "stratum": s["primary_category"], "video_path": str(VID / r["video_id"]),
            "duration_s": asr["duration_s"],
            "stage1": {"video_id": r["video_id"], "duration_s": asr["duration_s"], "question": r["question"],
                       "question_zh": t.get("question_zh", ""), "options": r["options"],
                       "options_zh": t.get("options_zh") or [""] * len(r["options"]),
                       "subtitles": [{"start": x["start"], "end": x["end"], "text": x["text"], "zh": subs_zh[j]}
                                     for j, x in enumerate(asr["segments"])],
                       "asr_language": f"{asr.get('language')} ({asr.get('language_probability')})", "asr_model": asr["asr_model"],
                       "asr_suspect": t.get("asr_suspect", []), "asr_note": t.get("asr_suspect_note", ""),
                       "translator_notes": t.get("translator_notes", "")},
            "stage2": {"gt": r["ground_truth"]},
            "stage3": {"student_prediction": r["prediction"], "student_raw_output": r["raw_output"]},
            "stage4": {"primary_category": a["primary_category"], "secondary_categories": a["secondary_categories"],
                       "fine_grained_capabilities": a["fine_grained_capabilities"], "confidence": a["confidence"],
                       "teacher_model": a["teacher_model"], "teacher_status": "teacher_hypothesis",
                       "hypothesis": a["student_error_hypothesis"], "hypothesis_zh": t.get("hypothesis_zh", ""),
                       "checks": [{**c, "zh": (t.get("checks_zh") or [""] * len(chk))[j]} for j, c in enumerate(chk)],
                       "evidence": [{"start_s": e.get("start_s"), "end_s": e.get("end_s"), "modality": e.get("modality"),
                                     "observation": e["observation"], "zh": (t.get("evidence_zh") or [""] * len(ev))[j]}
                                    for j, e in enumerate(ev)]},
        })
    meta = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_cases": len(cases), "n_translated": n_tr,
            "sources": {"attribution": str(TD / "attribution_results.jsonl"), "questions": "outputs/intentbench_defects_v2/diagnosis_records.jsonl",
                        "asr": str(OUT / "asr"), "translations": str(OUT / "translations.jsonl")},
            "evaluation_only": True, "training_eligible": False}
    (OUT / "review_data.json").write_text(json.dumps({"meta": meta, "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("cases", len(cases), "translated", n_tr)


if __name__ == "__main__":
    main()

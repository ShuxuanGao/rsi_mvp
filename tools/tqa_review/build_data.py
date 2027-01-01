"""Build outputs/tqa_pilot_v1/qa_review_data.json for the QA review site (offline).
All generated questions are included (passed and rejected); order is shuffled with a fixed seed so the
reviewer cannot infer group or automatic status from position. Group and target are kept under "hidden" and
only appear in the export, never in the page.
  python -I tools/tqa_review/build_data.py
"""
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import tqa_pilot as T  # noqa: E402
from rsi_mvp.jsonio import read_jsonl  # noqa: E402

OUT = ROOT / "outputs" / "tqa_pilot_v1"


def main():
    R = T.Run()
    gens = {g["dialogue_id"]: g for g in read_jsonl(OUT / "generated.jsonl")}
    cards = {c["dialogue_id"]: c["output"] for c in read_jsonl(OUT / "cards.jsonl")}
    scored = {s["uid"]: s for s in read_jsonl(OUT / "scored_questions.jsonl")}
    vers = {v["qid_key"]: v for v in read_jsonl(OUT / "verified.jsonl")}
    scenes, qs = {}, []
    for did, g in sorted(gens.items()):
        if not g["output"]["questions"]:
            continue
        D = T.dialogue_obj(R, did)
        scenes[str(did)] = {"dialogue_id": did, "total_s": D["total_s"],
                            "clips": [{"utt": c["utt"], "speaker": c["speaker"], "text": c["text"], "dur": round(c["dur"], 2),
                                       "gap_before": c["gap_before"], "path": c["path"]} for c in D["clips"]]}
        card = cards[did]
        facts = {f["id"]: f for f in card["in_scene_facts"]}
        ents = {e["id"]: e for e in card["entries"]}
        for q in g["output"]["questions"]:
            uid = f"{did}:{q['qid']}"
            s = scored.get(uid); v = vers.get(uid)
            if s is None:
                continue
            qs.append({"uid": uid, "dialogue_id": did,
                       "hidden": {"group": g["group"], "target_category": q["target_category"]},
                       "step1": {"question": q["question"], "options": [{"label": o["label"], "text": o["text"]} for o in q["options"]],
                                 "anchor_utts": q["anchor_utts"]},
                       "step2": {"answer": q["answer"], "target_category": q["target_category"], "capability": q["capability"],
                                 "options": q["options"], "evidence": q["evidence"], "cot": q["cot"],
                                 "modality_requirement": q["modality_requirement"], "modality_reason": q["modality_reason"],
                                 "card_entries": [ents.get(i) or facts.get(i) for i in q["card_entries"] if (ents.get(i) or facts.get(i))],
                                 "facts_used": {i: facts[i] for o in q["options"] for i in o["fact_ids"] if i in facts},
                                 "auto": {"status": s["status"], "hard": s["hard_reasons"], "review": s["review_reasons"],
                                          "transcript_sufficient": s.get("transcript_sufficient"),
                                          "text_qonly": [(r["answer"], r["confidence"]) for r in (v.get("text_qonly") or [])],
                                          "text_transcript": [(r["answer"], r["confidence"]) for r in (v.get("text_transcript") or [])],
                                          "blind": {k: (v.get("blind") or {}).get(k) for k in ("answer", "confidence", "other_defensible_options", "reasoning_brief")},
                                          "audit": {k: (v.get("audit") or {}).get(k) for k in ("tests", "answer_unique", "distractor_checks", "notes")}}}})
    random.Random(20261129).shuffle(qs)
    for i, x in enumerate(qs):
        x["order"] = i
    meta = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_questions": len(qs),
            "n_auto_pass": sum(x["step2"]["auto"]["status"] != "auto_rejected" for x in qs), "training_eligible": False}
    (OUT / "qa_review_data.json").write_text(json.dumps({"meta": meta, "scenes": scenes, "questions": qs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("questions", len(qs), "auto pass/review", meta["n_auto_pass"])


if __name__ == "__main__":
    main()

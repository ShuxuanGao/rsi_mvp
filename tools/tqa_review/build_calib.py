"""Build the 40-question human calibration set (offline, no API calls) -> outputs/tqa_calib_v1/.

  python -I tools/tqa_review/build_calib.py [--seed 20261130] [--out outputs/tqa_calib_v1] [--force]

Strata (user-approved 2026-11-29), T1/T2 only, one question per dialogue across the whole set:
  strict 8 (pilot 4 / batch01 4), standard 12 (6 / 6),
  shortcut-rejected 12 (4 / 8; only questions whose sole hard reason is a shortcut:* rule),
  other-rejected 8 (1 / 7; auto_rejected without any shortcut:* reason).
Dialogues already opened in the old pilot review site are excluded (the reviewer has seen them).
Within a stratum, picks greedily maximise coverage of (group, capability, target_category), seeded tie-break.

Writes calib_items.json (server-only; contains hidden fields) and sample_manifest.json (no item->stratum
mapping until review is finished, so the reviewer can open it without bias: only counts and the hash of the mapping).
Nothing in the pipeline outputs is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402
import gdqa_pilot as G  # noqa: E402  (only mintrec_rows / dialogue: offline CSV + file sizes)
from rsi_mvp.jsonio import read_jsonl  # noqa: E402

BATCHES = {
    "pilot": {"dir": ROOT / "outputs" / "tqa_pilot_v1", "tiers": "valid_qa_tiers_v1.jsonl"},
    "batch01": {"dir": ROOT / "outputs" / "tqa_scale_v1" / "batch_01", "tiers": "valid_qa_tiers_batch01.jsonl"},
}
QUOTA = {"strict": {"pilot": 4, "batch01": 4}, "standard": {"pilot": 6, "batch01": 6},
         "reject_shortcut": {"pilot": 4, "batch01": 8}, "reject_other": {"pilot": 1, "batch01": 7}}
ORDER = ["reject_other", "strict", "standard", "reject_shortcut"]  # scarcest first, so dialogue de-dup hurts least
OLD_REVIEW = ROOT / "outputs" / "tqa_pilot_v1" / "human_qa_review.jsonl"


def stratum(t):
    tier, hard = t["tier"], t.get("hard_reasons") or []
    if tier == "valid_strict":
        return "strict"
    if tier == "valid_standard":
        return "standard"
    if tier == "auto_rejected" and t.get("target_category", "").startswith(("T1", "T2")):
        sc = [h for h in hard if h.startswith("shortcut:")]
        if sc and len(sc) == len(hard):
            return "reject_shortcut"
        if not sc:
            return "reject_other"
    return None


def load_batch(name, spec):
    d = spec["dir"]
    tiers = {t["uid"]: t for t in read_jsonl(d / spec["tiers"])}
    gens = {g["dialogue_id"]: g for g in read_jsonl(d / "generated.jsonl")}
    cards = {c["dialogue_id"]: c["output"] for c in read_jsonl(d / "cards.jsonl")}
    scored = {s["uid"]: s for s in read_jsonl(d / "scored_questions.jsonl")}
    vers = {v["qid_key"]: v for v in read_jsonl(d / "verified.jsonl")}
    out = []
    for did, g in gens.items():
        for q in g["output"]["questions"]:
            uid = f"{did}:{q['qid']}"
            t = tiers.get(uid)
            if t is None or uid not in scored:
                continue
            s = stratum(t)
            if s:
                out.append({"batch": name, "uid": uid, "dialogue_id": did, "stratum": s, "tier": t, "q": q,
                            "card": cards.get(did) or {}, "scored": scored[uid], "ver": vers.get(uid) or {}})
    return out


def pick(cands, quota, used_dialogues, rng):
    picked = []
    for batch in ("pilot", "batch01"):
        pool = [c for c in cands if c["batch"] == batch]
        rng.shuffle(pool)
        for _ in range(quota[batch]):
            pool = [c for c in pool if c["dialogue_id"] not in used_dialogues[c["batch"]]]
            if not pool:
                raise SystemExit(f"not enough candidates for {cands[0]['stratum'] if cands else '?'} / {batch}")
            seen = Counter()
            for c in picked:
                seen.update([("g", c["tier"]["group"]), ("c", c["q"]["capability"]), ("t", c["q"]["target_category"])])
            best = min(pool, key=lambda c: (seen[("g", c["tier"]["group"])] + seen[("c", c["q"]["capability"])]
                                            + seen[("t", c["q"]["target_category"])]))
            picked.append(best); used_dialogues[batch].add(best["dialogue_id"])
    return picked


def item_record(c, iid, rows_cache, pcfg):
    q, card, s, v, t = c["q"], c["card"], c["scored"], c["ver"], c["tier"]
    D = G.dialogue(pcfg, rows_cache, c["dialogue_id"])
    facts = {f["id"]: f for f in card.get("in_scene_facts", [])}
    ents = {e["id"]: e for e in card.get("entries", [])}
    return {
        "id": iid,
        "hidden": {"batch": c["batch"], "uid": c["uid"], "dialogue_id": c["dialogue_id"], "stratum": c["stratum"],
                   "tier": t["tier"], "group": t["group"], "retrieval_source": t.get("retrieval_source")},
        "stage1": {"question": q["question"], "options": [{"label": o["label"], "text": o["text"]} for o in q["options"]]},
        "scene": {"total_s": D["total_s"], "anchor_utts": q.get("anchor_utts", []),
                  "clips": [{"utt": x["utt"], "speaker": x["speaker"], "text": x["text"], "dur": round(x["dur"], 2),
                             "gap_before": x["gap_before"], "path": x["path"]} for x in D["clips"]]},
        "stage3": {"answer": q["answer"], "target_category": q["target_category"], "capability": q["capability"],
                   "options": q["options"], "evidence": q["evidence"], "cot": q.get("cot"),
                   "modality_requirement": q.get("modality_requirement"), "modality_reason": q.get("modality_reason"),
                   "card_entries": [ents.get(i) or facts.get(i) for i in q.get("card_entries", []) if (ents.get(i) or facts.get(i))],
                   "facts_used": {i: facts[i] for o in q["options"] for i in o.get("fact_ids", []) if i in facts}},
        "auto": {"status": s["status"], "tier": t["tier"], "group": t["group"], "hard": s["hard_reasons"], "review": s["review_reasons"],
                 "transcript_sufficient": s.get("transcript_sufficient"),
                 "text_qonly": [(r["answer"], r["confidence"]) for r in (v.get("text_qonly") or [])],
                 "text_transcript": [(r["answer"], r["confidence"]) for r in (v.get("text_transcript") or [])],
                 "blind": {k: (v.get("blind") or {}).get(k) for k in ("answer", "confidence", "relied_on", "other_defensible_options", "reasoning_brief")},
                 "audit": {k: (v.get("audit") or {}).get(k) for k in ("tests", "answer_unique", "capability_judged", "capability_match",
                                                                     "requires_show_knowledge", "requires_gap_info", "distractor_checks", "notes")}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", default="outputs/tqa_calib_v1")
    ap.add_argument("--force", action="store_true", help="overwrite an existing calib_items.json (refused if reviews exist)")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "calib_items.json").exists() and not a.force:
        raise SystemExit(f"{out / 'calib_items.json'} exists; use --force to rebuild")
    if (out / "reviews.jsonl").exists() and (out / "reviews.jsonl").stat().st_size > 0:
        raise SystemExit("reviews.jsonl is not empty; refusing to rebuild the item set under existing reviews")

    pcfg = yaml.safe_load(open(ROOT / "configs" / "tqa_pilot_v1.yaml", encoding="utf-8"))
    rng = random.Random(a.seed)
    cands = [c for name, spec in BATCHES.items() for c in load_batch(name, spec)]
    seen_old = {json.loads(l)["uid"].split(":")[0] for l in open(OLD_REVIEW, encoding="utf-8") if l.strip()} if OLD_REVIEW.exists() else set()
    used = {"pilot": {int(x) for x in seen_old}, "batch01": set()}
    excluded_old = sorted(used["pilot"])
    picked = []
    for st in ORDER:
        picked += pick([c for c in cands if c["stratum"] == st], QUOTA[st], used, rng)
    rng.shuffle(picked)

    rows = G.mintrec_rows(pcfg)
    items = [item_record(c, f"C{i + 1:02d}", rows, pcfg) for i, c in enumerate(picked)]
    mapping = json.dumps([[x["id"], x["hidden"]["batch"], x["hidden"]["uid"], x["hidden"]["stratum"]] for x in items])
    meta = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": a.seed, "n_items": len(items),
            "quota": QUOTA, "excluded_dialogues_seen_in_old_site": excluded_old, "training_eligible": False,
            "mapping_sha256": hashlib.sha256(mapping.encode()).hexdigest()}
    (out / "calib_items.json").write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    avail = Counter((c["stratum"], c["batch"]) for c in cands)
    cover = {k: dict(Counter(f(x) for x in items)) for k, f in {
        "batch": lambda x: x["hidden"]["batch"], "group": lambda x: x["hidden"]["group"],
        "capability": lambda x: x["stage3"]["capability"], "target_category": lambda x: x["stage3"]["target_category"]}.items()}
    man = {**meta, "available_candidates": {f"{s}/{b}": n for (s, b), n in sorted(avail.items())}, "coverage": cover,
           "unique_dialogues": len({(x["hidden"]["batch"], x["hidden"]["dialogue_id"]) for x in items}),
           "note": "Item -> stratum mapping is intentionally not in this file; it is revealed by the site after all 40 items are reviewed."}
    (out / "sample_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"n": len(items), "unique_dialogues": man["unique_dialogues"], "coverage": cover}, ensure_ascii=False))


if __name__ == "__main__":
    main()

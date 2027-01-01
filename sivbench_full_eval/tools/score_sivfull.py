#!/usr/bin/env python3
"""Score SIV-Bench Full runs with the OFFICIAL parser/judge (evaluate_sivbench.py) + level fix.

Reported per run:
  official_acc         official main(): items whose parsed answer is None or contains "Error" are
                       skipped (denominator = official_scored)  <- the number the official script prints
  strict_acc           same correctness, but skipped/unanswered items count as wrong
                       (denominator = all evaluable QA in the common set)
  by level (SSU/SSR/SDP) and by the 10 categories, for both
  flag breakdown       gt_letter_not_in_options / truncated_options / duplicate_question_in_video,
                       plus accuracy with flagged items excluded (diagnostic only)
Comparing runs (--compare): everything is computed on the intersection of completed video units, and
the script refuses to compare runs built from different manifests.
"""
import argparse
import json
import os
import string
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sivfull_official_verbatim import is_correct, parse_model_answers  # noqa: E402
from sivfull_protocol import LEVEL_MAP, load_manifest, qa_src_from_manifest  # noqa: E402


def load_run(run_dir):
    """Merge shard_*/raw_predictions.jsonl; keep the last record per video unit."""
    cfg = json.load(open(os.path.join(run_dir, "run_config.json"), encoding="utf-8"))
    raw = {}
    for name in sorted(os.listdir(run_dir)):
        p = os.path.join(run_dir, name, "raw_predictions.jsonl")
        if name.startswith("shard_") and os.path.isfile(p):
            for line in open(p, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                raw[r["video_path"]] = r
    return cfg, raw


def official_items(manifest, raw_by_video, video_set):
    """Run the verbatim official parser on the units in video_set; return per-question records."""
    qa_src = [it for it in qa_src_from_manifest(manifest) if it["video_path"] in video_set]
    model_answer = {vp: raw_by_video[vp]["raw_output"] for vp in video_set}
    parsed = parse_model_answers(qa_src, model_answer)
    out = []
    for item in parsed:
        for qa_pair in item["QA_pairs"]["qa_pairs"]:
            # ---- official main() loop body, verbatim except it records instead of printing ----
            model_answer_text = qa_pair.get("model_answer")
            if model_answer_text is None or "Error" in model_answer_text:
                out.append({**qa_pair, "official_scored": False, "correct": False})
                continue
            pred = model_answer_text.rstrip(string.punctuation)
            answer = qa_pair.get("answer", "").rstrip(string.punctuation)
            answer_index = qa_pair.get("correct_answer_index", 0)
            level_value = qa_pair.get("level", "")
            if not level_value:
                out.append({**qa_pair, "official_scored": False, "correct": False})
                continue
            out.append({**qa_pair, "official_scored": True, "correct": bool(is_correct(pred, answer, answer_index))})
    return out


def corrected_items(manifest, raw_by_video, video_set):
    """CORRECTED scoring: same official split_answer_string + is_correct, but answers are mapped to
    questions by position in the video (Q1 -> 1st question of the unit) instead of by question text,
    so repeated question texts inside one video no longer overwrite each other. Uses unique question_id.
    Official rule kept: if the output has no Q/A/numbered format and the unit has exactly one question,
    the whole output is that question's answer; otherwise unparsed -> unscored (Error) like official."""
    import contextlib
    import io
    from sivfull_official_verbatim import split_answer_string
    by_id = {q["question_id"]: q for q in manifest["questions"]}
    out = []
    for u in manifest["units"]:
        vp = u["video_path"]
        if vp not in video_set:
            continue
        qs = [by_id[i] for i in u["question_ids"]]
        # unique placeholders: official function returns {question_text: answer}; with unique keys the
        # mapping is exactly position -> answer
        keys = [f"__pos_{k}__" for k in range(len(qs))]
        with contextlib.redirect_stdout(io.StringIO()):
            parsed, fallback = split_answer_string(raw_by_video[vp]["raw_output"], keys)
        for k, q in zip(keys, qs):
            ans = parsed.get(k)
            if not ans and fallback is not None:
                ans = fallback                     # official: raw fallback when parsing failed
            rec = {"question_id": q["question_id"], "question": q["question"], "level": q["level"],
                   "category": q["category"], "model_answer": ans}
            if ans is None or "Error" in ans:
                out.append({**rec, "official_scored": False, "correct": False})
                continue
            pred = ans.rstrip(string.punctuation)
            answer = q["answer"].rstrip(string.punctuation)
            out.append({**rec, "official_scored": True,
                        "correct": bool(is_correct(pred, answer, q["correct_answer_index"]))})
    return out


def acc(rows, strict):
    rows = list(rows)
    den = len(rows) if strict else sum(r["official_scored"] for r in rows)
    num = sum(r["correct"] for r in rows)
    return {"correct": num, "total": den, "acc": round(100 * num / den, 2) if den else None}


def summarize(records, qmeta):
    res = {}
    for mode in ("official", "strict"):
        strict = mode == "strict"
        block = {"overall": acc(records, strict)}
        for lv in ("SSU", "SSR", "SDP"):
            block[lv] = acc((r for r in records if r["level"] == lv), strict)
        lv_accs = [block[lv]["acc"] for lv in ("SSU", "SSR", "SDP") if block[lv]["acc"] is not None]
        block["macro_over_levels"] = round(sum(lv_accs) / len(lv_accs), 2) if lv_accs else None
        block["by_category"] = {c: acc((r for r in records if r["category"] == c), strict) for c in LEVEL_MAP}
        clean = [r for r in records if not qmeta[r["question_id"]]["flags"]]
        block["excluding_flagged_items"] = acc(clean, strict)
        res[mode] = block
    res["official_skipped"] = sum(not r["official_scored"] for r in records)
    flags = defaultdict(lambda: {"n": 0, "official_correct": 0})
    for r in records:
        for f in qmeta[r["question_id"]]["flags"]:
            flags[f]["n"] += 1
            flags[f]["official_correct"] += int(r["correct"])
    res["flagged_items_in_set"] = dict(flags)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None, help="summary JSON (refuses to overwrite)")
    ap.add_argument("--per-question", default=None, help="optional per-question JSONL (refuses to overwrite)")
    ap.add_argument("runs", nargs="+", help="run dirs (contain run_config.json and shard_*/)")
    args = ap.parse_args()
    for p in (args.out, args.per_question):
        if p and os.path.exists(p):
            raise SystemExit(f"refusing to overwrite {p}")
    manifest = load_manifest(args.manifest)
    qmeta = {q["question_id"]: q for q in manifest["questions"]}
    all_units = {u["video_path"] for u in manifest["units"]}

    loaded = {}
    for run in args.runs:
        cfg, raw = load_run(run)
        if cfg.get("manifest_sha256") != manifest["manifest_sha256"]:
            raise SystemExit(f"{run}: built from a different manifest")
        loaded[run] = (cfg, raw)
    protos = {json.dumps(c["protocol"], sort_keys=True) for c, _ in loaded.values()}
    if len(protos) > 1:
        raise SystemExit("runs use different protocol settings; Base/SFT must be identical")
    common = set(all_units)
    for _, raw in loaded.values():
        common &= set(raw)
    n_common_qa = sum(len(u["question_ids"]) for u in manifest["units"] if u["video_path"] in common)

    report = {"manifest_sha256": manifest["manifest_sha256"], "dataset": manifest["summary"],
              "denominators": {"tsv_rows": manifest["summary"]["n_rows"],
                               "missing_video_qa_excluded": manifest["summary"]["n_missing_video_qa"],
                               "evaluable_qa": manifest["summary"]["n_evaluable_qa"],
                               "common_completed_units": len(common), "common_completed_qa": n_common_qa,
                               "units_not_completed_by_all_runs": len(all_units - common)},
              "runs": {}}
    per_q = []
    for run, (cfg, raw) in loaded.items():
        recs = official_items(manifest, raw, common)
        s = summarize(recs, qmeta)
        crecs = corrected_items(manifest, raw, common)
        s["corrected"] = summarize(crecs, qmeta)
        cmap = {r["question_id"]: r for r in crecs}
        s["tag"] = cfg.get("tag")
        s["model"] = cfg.get("model")
        s["hit_max_new_tokens_units"] = sum(bool(raw[v].get("hit_max_new_tokens")) for v in common)
        s["parse_fallback_units"] = sum(
            1 for v in common if not raw[v]["raw_output"].strip())
        report["runs"][run] = s
        for r in recs:
            per_q.append({"run": cfg.get("tag"), "question_id": r["question_id"], "level": r["level"],
                          "category": r["category"], "official_scored": r["official_scored"],
                          "correct": r["correct"], "model_answer": r.get("model_answer"),
                          "corrected_scored": cmap[r["question_id"]]["official_scored"],
                          "corrected_correct": cmap[r["question_id"]]["correct"],
                          "corrected_model_answer": cmap[r["question_id"]]["model_answer"],
                          "flags": qmeta[r["question_id"]]["flags"]})
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
    if args.per_question:
        with open(args.per_question, "w", encoding="utf-8") as f:
            for r in per_q:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline accuracy for SIV-Bench-Hard results files (official model_results format).

Primary number = official evaluate_accuracy.py logic (GT = data/human_gt.json).
Also reported, clearly labelled as diagnostics only:
  - accuracy against hard_mapping.csv correct_answer_index (disagrees with human_gt on 81/200)
  - parse failures (model_answer_index is None)
Usage: score_sivhard.py --repo <sivbench-hard> results1.json [results2.json ...]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sivhard_common import build_human_gt_dict, load_release, official_accuracy  # noqa: E402


def score_file(path, human_gt, mapping_gt):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)["results"]
    off = official_accuracy(results, human_gt)
    ids = {r["question_id"] for r in results}
    diag = sum(r.get("model_answer_index") == mapping_gt[r["question_id"]] for r in results)
    return {
        "file": path,
        "official_accuracy_pct": round(off["accuracy"], 2),
        "official_correct": off["correct"],
        "official_total_evaluated": off["total_evaluated"],
        "complete_200": ids == set(range(200)),
        "missing_ids": sorted(set(range(200)) - ids)[:20],
        "parse_failures": sum(r.get("model_answer_index") is None for r in results),
        "diag_acc_vs_hard_mapping_pct": round(100 * diag / len(results), 2) if results else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=None, help="optional JSON summary path (must not exist)")
    ap.add_argument("results", nargs="+")
    args = ap.parse_args()
    _, human_data, mapping = load_release(args.repo)
    human_gt = build_human_gt_dict(human_data)
    mapping_gt = {int(r["hard_id"]): int(r["correct_answer_index"]) for r in mapping}
    rows = [score_file(p, human_gt, mapping_gt) for p in args.results]
    for r in rows:
        print(f"{os.path.basename(r['file'])}: official {r['official_correct']}/{r['official_total_evaluated']} "
              f"({r['official_accuracy_pct']:.2f}%) parse_fail={r['parse_failures']} complete={r['complete_200']} "
              f"| diag vs mapping {r['diag_acc_vs_hard_mapping_pct']}%")
    if args.out:
        if os.path.exists(args.out):
            raise SystemExit(f"refusing to overwrite {args.out}")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"gt_source": "data/human_gt.json (official evaluate_accuracy.py)", "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()

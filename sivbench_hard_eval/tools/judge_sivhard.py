#!/usr/bin/env python3
"""Wrapper around the OFFICIAL evaluate_reasoning.py (LLM judge). No API call by default.

The official script as released cannot run unmodified:
  * it reads ./questions_en.json (not shipped), and
  * it reads question['correct_answer_index'] / ['correct_answer'] (absent from data/questions.json).
This wrapper builds questions_en.json from data/questions.json (question_en, options_en) plus
data/human_gt.json (GT used by evaluate_accuracy.py), then reuses the official module's
prepare_evaluation_data / JUDGE_PROMPT_TEMPLATE / evaluate_all_parallel unchanged.
The GT fields are only stored in the record; the official prompt never shows them to the judge.

  --dry-run (default): build items, print count and one fully formatted judge prompt.
  --run: actually call the judge. Requires SIVHARD_JUDGE_API_KEY and SIVHARD_JUDGE_BASE_URL.
         Paid API: do not use without explicit approval.
"""
import argparse
import importlib.util
import json
import os
import sys


def build_questions_en(repo, out_path):
    with open(os.path.join(repo, "data", "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)
    with open(os.path.join(repo, "data", "human_gt.json"), encoding="utf-8") as f:
        gt = {a["question_id"]: a["correct_answer"] for a in json.load(f)["answers"]}
    rows = [{"id": q["id"], "video_file": q["video_file"], "question": q["question_en"],
             "options": q["options_en"], "correct_answer_index": gt[q["id"]],
             "correct_answer": q["options_en"][gt[q["id"]]]} for q in questions]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


def load_official(repo):
    spec = importlib.util.spec_from_file_location("official_evaluate_reasoning",
                                                  os.path.join(repo, "evaluate_reasoning.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # creates an OpenAI client object; no request is sent
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--work-dir", required=True, help="new dir for questions_en.json and judge outputs")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("model_files", nargs="+")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    os.makedirs(args.work_dir, exist_ok=True)
    qpath = os.path.join(args.work_dir, "questions_en.json")
    build_questions_en(repo, qpath)

    mod = load_official(repo)
    mod.HUMAN1_FILE, mod.HUMAN2_FILE, mod.HUMAN3_FILE = (
        os.path.join(repo, "human_results", f"human{k}.json") for k in (1, 2, 3))
    mod.QUESTIONS_FILE = qpath
    mod.OUTPUT_DIR = os.path.join(args.work_dir, "llm_judge_results")

    h1, h2, h3, questions, models_data = mod.load_data([os.path.abspath(p) for p in args.model_files])
    items = mod.prepare_evaluation_data(h1, h2, h3, questions, models_data)
    print(f"judge items: {len(items)} (official filter: skip if any of 3 human reasons or model reason is empty)")
    if items:
        it = items[0]
        opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(it["options"]))
        prompt = mod.JUDGE_PROMPT_TEMPLATE.format(
            question=it["question"], options=opts, human1_reason=it["human1_reason"],
            human2_reason=it["human2_reason"], human3_reason=it["human3_reason"],
            model_name=it["model_name"], model_answer=it["model_answer"], model_reason=it["model_reason"])
        print("judge model:", mod.JUDGE_MODEL, "| temperature 0.3 | max_tokens 1000")
        print("----- example judge prompt -----\n" + prompt[:1800])

    if not args.run:
        print("dry-run only: no API request sent")
        return 0
    key, base = os.environ.get("SIVHARD_JUDGE_API_KEY"), os.environ.get("SIVHARD_JUDGE_BASE_URL")
    if not key or not base:
        raise SystemExit("set SIVHARD_JUDGE_API_KEY and SIVHARD_JUDGE_BASE_URL to run the judge")
    from openai import OpenAI
    mod.client = OpenAI(api_key=key, base_url=base)
    os.makedirs(mod.OUTPUT_DIR, exist_ok=True)
    out = os.path.join(mod.OUTPUT_DIR, mod.generate_output_filename(models_data))
    mod.evaluate_all_parallel(items, out, out.replace(".json", "_temp.json"), num_workers=args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())

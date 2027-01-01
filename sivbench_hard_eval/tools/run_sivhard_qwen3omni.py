#!/usr/bin/env python3
"""SIV-Bench-Hard (official 200 Q) inference with Qwen3-Omni, native audio+video.

Inference stack copied from /store/gaoshuxuan/qwen3_omni/run_intentbench_full.py
(Qwen3OmniMoe*, qwen_omni_utils.process_mm_info, fps=2, use_audio_in_video=True,
greedy). Prompt / parser are the official sivbench-hard ones (sivhard_common).
Base and SFT must be run with the same --config; only --model and --tag differ.

Output (in --out-dir/<tag>/):
  raw_predictions.jsonl   one line per question, append + fsync (resume key: question_id)
  errors.jsonl            exceptions, never overwritten
  <tag>_results.json      official model_results format -> evaluate_accuracy.py / evaluate_reasoning.py
  run_config.json         frozen settings; a resume with different settings aborts
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sivhard_common import (  # noqa: E402
    OFFICIAL_COMMIT, build_official_prompt, load_release, official_answer_index,
    parse_model_output, question_fields,
)

# Fixed evaluation config shared by Base and SFT. Changing it requires a new tag.
CONFIGS = {
    "omni_av_fps2": {
        "fps": 2, "use_audio_in_video": True, "max_new_tokens": 256,
        "do_sample": False, "lang": "en", "system_prompt": None,
        "video_reader": "decord",
    },
}


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["question_id"]] = r
                except Exception:
                    pass
    return done


def build_messages(video_path, prompt, cfg):
    messages = []
    if cfg["system_prompt"]:
        messages.append({"role": "system", "content": [{"type": "text", "text": cfg["system_prompt"]}]})
    messages.append({"role": "user", "content": [
        {"type": "video", "video": video_path, "fps": cfg["fps"]},
        {"type": "text", "text": prompt},
    ]})
    return messages


def to_official_record(q, raw, elapsed, error=None):
    """Same keys as test_others.py::process_single_question."""
    rec = {"question_id": q["id"], "question": q["question_en"], "video_file": q["video_file"],
           "model_answer": None, "model_answer_index": None, "model_explanation": None,
           "is_correct": False, "success": False, "error": error, "processing_time": elapsed}
    if raw is not None:
        parsed = parse_model_output(raw)
        rec.update(model_answer=parsed["answer"], model_explanation=parsed["explanation"],
                   raw_response=raw, model_answer_index=official_answer_index(parsed["answer"]),
                   success=True)
    return rec


def write_official_results(out_dir, tag, model_path, cfg, questions):
    done = load_done(os.path.join(out_dir, "raw_predictions.jsonl"))
    results = [done[q["id"]]["official"] for q in questions if q["id"] in done]
    data = {"metadata": {"total_questions": len(results),
                         "success_count": sum(r["success"] for r in results),
                         "model": tag, "model_path": model_path, "config": cfg,
                         "official_repo_commit": OFFICIAL_COMMIT,
                         "last_update": time.strftime("%Y-%m-%d %H:%M:%S")},
            "results": results}
    path = os.path.join(out_dir, f"{tag}_results.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return path, len(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="official sivbench-hard checkout")
    ap.add_argument("--videos", required=True, help="dir with verified video_000..199.mp4")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="e.g. qwen3omni_base / qwen3omni_sft")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default="omni_av_fps2", choices=sorted(CONFIGS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="build prompts/messages only, no model")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]

    questions, _, _ = load_release(args.repo)
    questions = sorted(questions, key=lambda q: q["id"])
    if args.limit:
        questions = questions[:args.limit]
    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    cfg_path = os.path.join(out_dir, "run_config.json")
    frozen = {"config_name": args.config, "config": cfg, "model": args.model,
              "official_repo_commit": OFFICIAL_COMMIT, "videos": os.path.abspath(args.videos)}
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path, encoding="utf-8"))
        if {k: old.get(k) for k in frozen} != frozen:
            raise SystemExit(f"{cfg_path} differs from current settings; use a new --tag")
    elif not args.dry_run:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(frozen, f, indent=2, ensure_ascii=False)

    if args.dry_run:
        for q in questions:
            question, options = question_fields(q, cfg["lang"])
            msgs = build_messages(os.path.join(args.videos, q["video_file"]), build_official_prompt(question, options), cfg)
            assert msgs[-1]["content"][0]["type"] == "video"
        print(json.dumps({"dry_run": True, "n": len(questions), "example_prompt": msgs[-1]["content"][1]["text"]}, ensure_ascii=False, indent=1))
        return 0

    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", cfg["video_reader"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ffmpeg_bin = "/store/gaoshuxuan/qwen3_omni/tools/ffmpeg-master-latest-linux64-gpl/bin"
    os.environ["PATH"] = ffmpeg_bin + ":" + os.environ.get("PATH", "")
    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    pred_path = os.path.join(out_dir, "raw_predictions.jsonl")
    err_path = os.path.join(out_dir, "errors.jsonl")
    done = load_done(pred_path)
    todo = [q for q in questions if q["id"] not in done]
    print(f"SIV-Bench-Hard tag={args.tag} total={len(questions)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        print(write_official_results(out_dir, args.tag, args.model, cfg, questions))
        return 0

    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        args.model, dtype="auto", device_map="auto", local_files_only=True)
    model.disable_talker()
    model.eval()

    for n, q in enumerate(todo, 1):
        video_path = os.path.join(args.videos, q["video_file"])
        question, options = question_fields(q, cfg["lang"])
        prompt = build_official_prompt(question, options)
        t0 = time.time()
        try:
            if not os.path.isfile(video_path):
                raise FileNotFoundError(video_path)
            messages = build_messages(video_path, prompt, cfg)
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=cfg["use_audio_in_video"])
            inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                               padding=True, use_audio_in_video=cfg["use_audio_in_video"],
                               cap_pixels_per_frame=True)
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                output = model.generate(**inputs, return_audio=False, thinker_return_dict_in_generate=True,
                                        use_audio_in_video=cfg["use_audio_in_video"],
                                        max_new_tokens=cfg["max_new_tokens"], do_sample=cfg["do_sample"])
            seq = output.sequences if hasattr(output, "sequences") else (
                output[0].sequences if isinstance(output, tuple) and hasattr(output[0], "sequences") else output)
            raw = processor.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0].strip()
            n_new = int(seq.shape[1] - inputs["input_ids"].shape[1])
            official = to_official_record(q, raw, time.time() - t0)
            append_jsonl(pred_path, {"question_id": q["id"], "video_file": q["video_file"], "prompt": prompt,
                                     "raw_output": raw, "new_tokens": n_new,
                                     "hit_max_new_tokens": n_new >= cfg["max_new_tokens"], "official": official})
            print(f"[{len(done) + n}/{len(questions)}] id={q['id']} ans={official['model_answer']!r} "
                  f"tok={n_new} {time.time() - t0:.1f}s", flush=True)
            del inputs, output
        except Exception as exc:  # recorded, question stays un-done and is retried on resume
            append_jsonl(err_path, {"question_id": q["id"], "video_file": q["video_file"], "error": repr(exc),
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            print(f"[ERROR] id={q['id']} {exc!r}", flush=True)
            torch.cuda.empty_cache()

    print(write_official_results(out_dir, args.tag, args.model, cfg, questions), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

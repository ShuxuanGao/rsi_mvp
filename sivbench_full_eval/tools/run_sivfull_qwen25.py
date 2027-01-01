#!/usr/bin/env python3
"""SIV-Bench Full, official protocol (Figure 18, 16 frames, packed per video) on Qwen2.5-Omni.

Reuses the IntentBench Base/SFT stack unchanged: qwen25_benchmark_common.load_qwen25_model
(Thinker, bf16, sdpa + segmented-sdpa-v1 vision attention), process_video / make_inputs, and the
`index % num_shards` one-process-per-GPU sharding of run_intentbench_qwen25_parallel.py.
Only the SIV-specific parts differ: one generation per VIDEO UNIT (all its questions packed),
official prompt, no audio, per-unit max_new_tokens, explicit EOS/PAD.

Layout: <out-root>/<tag>/run_config.json, shard_<k>/raw_predictions.jsonl, shard_<k>/errors.jsonl
Resume key: video_path. A changed config or manifest aborts instead of mixing settings.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sivfull_protocol import (PROTOCOL, build_video_prompt, load_manifest, max_new_tokens_for,  # noqa: E402
                              rows_for_unit)

EOS_IDS = [151643, 151645]
PAD_ID = 151643
NFRAMES = PROTOCOL["nframes"]
MAX_PIXELS = PROTOCOL["max_pixels"]
USE_AUDIO = PROTOCOL["use_audio_in_video"]
DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def completed_units(path):
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["video_path"])
            except Exception:
                pass
    return done


def video_nframes(path):
    """Official Qwen2-VL wrapper rule: if the clip has fewer than nframe frames, use
    floor(n / FRAME_FACTOR) * FRAME_FACTOR with FRAME_FACTOR = 2."""
    import decord
    n = len(decord.VideoReader(path, num_threads=1))
    return NFRAMES if n >= NFRAMES else max(2, n // 2 * 2), n


def fix_video(source, relative, fixed_root):
    import subprocess
    target = os.path.join(fixed_root, relative)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.isfile(target) and os.path.getsize(target):
        return target
    subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-i", source,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", target], check=True)
    return target


def make_messages(video_path, nframes, prompt):
    return [
        {"role": "system", "content": [{"type": "text", "text": DEFAULT_SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(video_path), "nframes": nframes, "max_pixels": MAX_PIXELS},
            {"type": "text", "text": prompt},
        ]},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--video-root", required=True, help="<SIV-Bench>/origin")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="e.g. siv_full_official_base / siv_full_official_sft650")
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--limit-units", type=int, default=0, help="smoke test: first N units of the manifest")
    ap.add_argument("--dry-run", action="store_true", help="no model: build prompts/budgets, check videos")
    args = ap.parse_args()
    if not 0 <= args.shard_id < args.num_shards:
        ap.error("invalid shard")
    if int(os.environ.get("QWEN25_NFRAMES", NFRAMES)) != NFRAMES or \
            int(os.environ.get("QWEN25_MAX_PIXELS", MAX_PIXELS)) != MAX_PIXELS:
        raise SystemExit("QWEN25_NFRAMES/QWEN25_MAX_PIXELS env must match the protocol (16 / 200704)")

    manifest = load_manifest(args.manifest)
    units = manifest["units"][:args.limit_units] if args.limit_units else manifest["units"]
    run_dir = os.path.join(args.output_root, args.tag)
    shard_dir = os.path.join(run_dir, f"shard_{args.shard_id}")
    os.makedirs(shard_dir, exist_ok=True)
    frozen = {"tag": args.tag, "model": os.path.abspath(args.model), "protocol": PROTOCOL,
              "manifest_sha256": manifest["manifest_sha256"], "limit_units": args.limit_units,
              "num_shards": args.num_shards, "eos_token_id": EOS_IDS, "pad_token_id": PAD_ID,
              "video_root": os.path.abspath(args.video_root)}
    cfg_path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(cfg_path):
        if json.load(open(cfg_path, encoding="utf-8")) != frozen:
            raise SystemExit(f"{cfg_path} differs from this invocation; use a new --tag")
    elif not args.dry_run:
        tmp = f"{cfg_path}.{args.shard_id}.tmp"
        json.dump(frozen, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        try:
            os.link(tmp, cfg_path)          # first shard wins; others then compare against it
        except FileExistsError:
            pass
        os.remove(tmp)
        if json.load(open(cfg_path, encoding="utf-8")) != frozen:
            raise SystemExit("another shard wrote a different run_config.json")

    mine = [u for i, u in enumerate(units) if i % args.num_shards == args.shard_id]
    pred_path = os.path.join(shard_dir, "raw_predictions.jsonl")
    err_path = os.path.join(shard_dir, "errors.jsonl")
    done = completed_units(pred_path)
    todo = [u for u in mine if u["video_path"] not in done]
    print(f"SIV Full official tag={args.tag} shard={args.shard_id}/{args.num_shards} "
          f"units={len(mine)} done={len(done & {u['video_path'] for u in mine})} todo={len(todo)}", flush=True)

    if args.dry_run:
        missing = [u["video_path"] for u in mine if not os.path.isfile(os.path.join(args.video_root, u["video_path"]))]
        budgets = [max_new_tokens_for(rows_for_unit(manifest, u)) for u in mine]
        print(json.dumps({"dry_run": True, "units": len(mine), "missing_video_files": len(missing),
                          "max_new_tokens_max": max(budgets), "max_new_tokens_mean": round(sum(budgets) / len(budgets), 1),
                          "example_prompt": build_video_prompt(rows_for_unit(manifest, mine[0]))[:1500]},
                         ensure_ascii=False, indent=1))
        return 0

    import torch
    from qwen_omni_utils import process_mm_info
    from qwen25_benchmark_common import load_qwen25_model, make_inputs, process_video

    processor, model = load_qwen25_model(args.model)
    tok = processor.tokenizer
    count_tokens = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])

    for n, unit in enumerate(todo, 1):
        rows = rows_for_unit(manifest, unit)
        vp = unit["video_path"]
        video_path = os.path.join(args.video_root, vp)
        prompt = build_video_prompt(rows)
        budget = max_new_tokens_for(rows, count_tokens)
        t0 = time.time()
        try:
            used_fallback = False
            try:
                nframes, total_frames = video_nframes(video_path)
                messages = make_messages(video_path, nframes, prompt)
                mm = process_video(process_mm_info, messages, USE_AUDIO)
            except Exception:
                # same ffmpeg re-encode fallback as tools/run_siv_qwen25.py (fixed copy under run dir)
                video_path = fix_video(video_path, vp, os.path.join(run_dir, "fixed_videos"))
                nframes, total_frames = video_nframes(video_path)
                messages = make_messages(video_path, nframes, prompt)
                mm = process_video(process_mm_info, messages, USE_AUDIO)
                used_fallback = True
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            audios, images, videos, video_kwargs = mm
            inputs = make_inputs(processor, text, audios, images, videos, video_kwargs, USE_AUDIO).to("cuda:0")
            for key, value in inputs.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    inputs[key] = value.to(dtype=torch.bfloat16)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, use_audio_in_video=USE_AUDIO, return_audio=False,
                    thinker_do_sample=False, thinker_max_new_tokens=budget,
                    thinker_temperature=1.0, thinker_top_p=1.0, thinker_top_k=0,
                    thinker_eos_token_id=EOS_IDS, thinker_pad_token_id=PAD_ID)
            seq = output.sequences if hasattr(output, "sequences") else (
                output[0].sequences if isinstance(output, tuple) and hasattr(output[0], "sequences") else output)
            new = seq[:, inputs["input_ids"].shape[1]:]
            raw = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            n_new = int(new.shape[1])
            ended_with_eos = bool(n_new and int(new[0, -1]) in EOS_IDS)
            append_jsonl(pred_path, {
                "video_path": vp, "question_ids": unit["question_ids"], "n_questions": len(rows),
                "raw_output": raw, "new_tokens": n_new, "max_new_tokens": budget,
                "hit_max_new_tokens": n_new >= budget and not ended_with_eos,
                "nframes": nframes, "video_total_frames": total_frames, "used_ffmpeg_fallback": used_fallback,
                "prompt_sha1": __import__("hashlib").sha1(prompt.encode()).hexdigest(),
                "seconds": round(time.time() - t0, 2)})
            print(f"[{n}/{len(todo)}] {vp} q={len(rows)} tok={n_new}/{budget} {time.time() - t0:.1f}s", flush=True)
            del inputs, output
        except Exception as exc:
            append_jsonl(err_path, {"video_path": vp, "question_ids": unit["question_ids"], "error": repr(exc),
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            print(f"[ERROR] {vp}: {exc!r}", flush=True)
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

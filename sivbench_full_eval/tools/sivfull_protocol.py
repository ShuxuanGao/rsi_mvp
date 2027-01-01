"""SIV-Bench FULL (8,728-QA public TSV, HF commit 79dda11c) official-protocol helpers.

Provenance of each piece:
  OFFICIAL-CODE  Fancy0423/SIV-Bench @3432cff3 (vlmeval/dataset/siv_bench.py, evaluate/evaluate_sivbench.py,
                 config.json: nframe=16, fps=-1, pack=True, subtitle_version=origin)
  OFFICIAL-PAPER arXiv 2506.05425 Figure 18 "PROMPT for videos input"
  ADAPTED        choices we had to make for Qwen2.5-Omni; each one is listed in PROTOCOL below.
Hard (200 Q) is a different protocol and is NOT handled here.
"""
import csv
import hashlib
import json
import math
import os
import re
from collections import OrderedDict

LETTERS = "ABCDEFGHIJKLMN"
LEVEL_MAP = {
    "Environment Perception": "SSU", "Human Attribute Identification": "SSU",
    "Facial Expression Recognition": "SSU", "Action Recognition": "SSU",
    "Intent Inference": "SSR", "Emotion Inference": "SSR",
    "Attitude Inference": "SSR", "Relation Inference": "SSR",
    "Factual Prediction": "SDP", "Counterfactual Prediction": "SDP",
}
OPTION_LETTER_RE = re.compile(r"(?:^|, )([A-N])\. ")

PROTOCOL = {
    "benchmark": "SIV-Bench Full, public TSV 8,728 QA (arXiv v1 data; NOT the ACL 5,455 version)",
    "video_variant": "origin",                                   # OFFICIAL-CODE subtitle_version default
    "nframes": 16,                                               # OFFICIAL-CODE config.json nframe=16
    "frame_sampling": "qwen_omni_utils uniform nframes; if video has <16 frames use floor(n/2)*2 "
                      "(OFFICIAL-CODE Qwen2-VL wrapper rule)",
    "pack_questions_per_video": True,                            # OFFICIAL-CODE pack=True
    "prompt": "Figure 18 video-input header (OFFICIAL-PAPER) + '--- QUESTIONS ---' block (OFFICIAL-CODE)",
    "output_format": "'1. [Exact text of the chosen option]' per question (OFFICIAL-PAPER)",
    "scoring": "verbatim split_answer_string/parse_model_answers/is_correct + main() loop (OFFICIAL-CODE); "
               "only fix: qa_pair['level'] filled from category (official main skips items without level)",
    "use_audio_in_video": False,                                 # ADAPTED: same as previous SIV-Bench run
    "max_pixels": 200704,                                        # ADAPTED: same as IntentBench Base/SFT
    "system_prompt": "Qwen2.5-Omni default (same as IntentBench)",  # ADAPTED
    "decoding": "greedy; EOS [151643,151645]; PAD 151643",       # ADAPTED: IntentBench Base/SFT setting
    "max_new_tokens": "per video: 48 + sum_q(max option tokens + 8), cap 4096",  # ADAPTED
}

# Figure 18 (bottom). The paper renders the template as list items joined by ", "; we join the
# same sentences with newlines. Wording is unchanged.
FIG18_VIDEO_HEADER = (
    "You are evaluating a video based on the multiple-choice questions provided below.\n"
    "For each numbered question, select the best answer from the options listed.\n"
    "Your response MUST strictly follow this format:\n"
    "1. [Exact text of the chosen option for question 1]\n"
    "2. [Exact text of the chosen option for question 2]\n"
    "... and so on for all questions.\n"
    "Do NOT add any explanations, introductions, or concluding remarks.\n"
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_tsv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def option_texts(options):
    """Split the TSV options string ('A. x, B. y, ...') into texts; used only for flags/budget."""
    parts = re.split(r"(?:^|, )(?=[A-N]\. )", options)
    return [p[3:] for p in parts if re.match(r"[A-N]\. ", p)]


def question_block(rows):
    """OFFICIAL-CODE siv_bench.py::build_prompt (pack mode). The trailing prompt.format(json.dumps(qs))
    is a no-op because no question/option contains '{' or '}' (checked in build_manifest)."""
    prompt = "--- QUESTIONS ---\n"
    for i, r in enumerate(rows):
        prompt += 'Q{}: {}\n'.format(i + 1, r['question'])
        prompt += f'    {r["options"]}\n'
    return prompt


def build_video_prompt(rows):
    return FIG18_VIDEO_HEADER + question_block(rows)


def estimate_tokens_chars(text):
    """Offline fallback only (no tokenizer): conservative 1 token per 3 UTF-8 bytes."""
    return math.ceil(len(text.encode("utf-8")) / 3)


def max_new_tokens_for(rows, count_tokens=estimate_tokens_chars, base=48, per_q=8, cap=4096):
    need = base
    for r in rows:
        texts = option_texts(r["options"]) or [r["options"]]
        need += per_q + max(count_tokens(t) for t in texts)
    return min(cap, need)


def build_manifest(tsv_path, available_videos):
    """available_videos: set of TSV video_path values whose origin/<video_path> file exists."""
    rows = load_tsv(tsv_path)
    tsv_sha = sha256_bytes(open(tsv_path, "rb").read())
    for r in rows:
        if "{" in r["question"] + r["options"] or "}" in r["question"] + r["options"]:
            raise ValueError(f"brace in {r['question_id']}: official prompt.format() would not be a no-op")
    videos = OrderedDict()
    for r in rows:
        videos.setdefault(r["video_path"], []).append(r)
    dup_keys = {}
    for vp, vrows in videos.items():
        seen = {}
        for r in vrows:
            seen[r["question"]] = seen.get(r["question"], 0) + 1
        dup_keys[vp] = {q for q, c in seen.items() if c > 1}
    questions, units = [], []
    for vp, vrows in videos.items():
        has_video = vp in available_videos
        for pos, r in enumerate(vrows):
            letters = OPTION_LETTER_RE.findall(r["options"])
            gt = r["correct_answer_index"].strip().upper()
            flags = []
            if not has_video:
                flags.append("missing_video")
            if gt not in letters:
                flags.append("gt_letter_not_in_options")
            if len(letters) not in (5, 14):
                flags.append("truncated_options")
            if r["question"] in dup_keys[vp]:
                flags.append("duplicate_question_in_video")
            questions.append({
                "question_id": r["question_id"], "video_path": vp, "pos_in_video": pos,
                "question": r["question"], "options": r["options"], "answer": r["answer"],
                "gt_letter": gt, "correct_answer_index": LETTERS.index(gt) if gt in LETTERS else -1,
                "category": r["category"], "level": LEVEL_MAP[r["category"]],
                "n_options": len(letters), "flags": flags, "evaluable": has_video,
            })
        if has_video:
            units.append({"video_path": vp, "question_ids": [r["question_id"] for r in vrows]})
    count = lambda f: sum(f in q["flags"] for q in questions)
    ev = [q for q in questions if q["evaluable"]]
    summary = {
        "tsv_sha256": tsv_sha, "n_rows": len(questions), "n_videos_referenced": len(videos),
        "n_missing_video_videos": len(videos) - len(units), "n_missing_video_qa": count("missing_video"),
        "n_evaluable_videos": len(units), "n_evaluable_qa": len(ev),
        "flags_all": {f: count(f) for f in ("gt_letter_not_in_options", "truncated_options",
                                            "duplicate_question_in_video")},
        "flags_evaluable": {f: sum(f in q["flags"] for q in ev) for f in
                            ("gt_letter_not_in_options", "truncated_options", "duplicate_question_in_video")},
        "max_questions_per_video": max(len(u["question_ids"]) for u in units),
    }
    manifest = {"protocol": PROTOCOL, "summary": summary, "units": units, "questions": questions}
    body = json.dumps({"units": units, "questions": questions}, sort_keys=True, ensure_ascii=False)
    manifest["manifest_sha256"] = sha256_bytes(body.encode("utf-8"))
    return manifest


def load_manifest(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    body = json.dumps({"units": m["units"], "questions": m["questions"]}, sort_keys=True, ensure_ascii=False)
    if sha256_bytes(body.encode("utf-8")) != m["manifest_sha256"]:
        raise ValueError("manifest content does not match manifest_sha256")
    return m


def rows_for_unit(manifest, unit):
    by_id = {q["question_id"]: q for q in manifest["questions"]}
    return [by_id[i] for i in unit["question_ids"]]


def qa_src_from_manifest(manifest):
    """QA_src-shaped data for the official parser, in the SAME question order as the prompt (TSV order).
    The released evaluate/QA_src.json cannot be used as is: it has 698 repeated video_path entries
    (later ones overwrite earlier ones in parse_model_answers) and its order matches the TSV for
    only 409/1,144 videos, which would mis-assign 'Qn' answers. Only change vs official structure:
    'level' is filled (official main() skips every item without it)."""
    out = []
    for u in manifest["units"]:
        out.append({"video_path": u["video_path"], "QA_pairs": {"qa_pairs": [
            {"question": q["question"], "answer": q["answer"], "correct_answer_index": q["correct_answer_index"],
             "level": q["level"], "question_id": q["question_id"], "category": q["category"]}
            for q in rows_for_unit(manifest, u)]}})
    return out

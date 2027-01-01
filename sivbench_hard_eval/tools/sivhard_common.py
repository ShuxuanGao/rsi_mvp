"""SIV-Bench-Hard (official 200-question release) shared helpers.

Everything marked OFFICIAL is copied verbatim from kfq20/sivbench-hard @ 97d2a4fc
(test_others.py / test_gemini.py / evaluate_accuracy.py). Do not edit those parts:
the point is to keep prompt, parsing and scoring identical to the release.
This module is for the 200-question Hard set only. Never mix it with the Full
benchmark TSV (SIV-Bench-QA.tsv): the README forbids mapping Hard via video_path.
"""
import csv
import hashlib
import json
import os

OFFICIAL_COMMIT = "97d2a4fc7c8d34c15e965ccb4f4f64e21a632be8"
OFFICIAL_ZIP_SHA256 = "1a0ae93caea7f8896ee835e42d3c4bf3d0de03cb83e58690d9a9b6c09648f32e"
N_QUESTIONS = 200


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_release(repo_dir):
    """Load questions.json, human_gt.json, hard_mapping.csv and cross-check ids."""
    with open(os.path.join(repo_dir, "data", "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)
    with open(os.path.join(repo_dir, "data", "human_gt.json"), encoding="utf-8") as f:
        human_gt = json.load(f)
    with open(os.path.join(repo_dir, "data", "hard_mapping.csv"), encoding="utf-8-sig") as f:
        mapping = list(csv.DictReader(f))
    ids_q = [q["id"] for q in questions]
    ids_g = [a["question_id"] for a in human_gt["answers"]]
    ids_m = [int(r["hard_id"]) for r in mapping]
    expected = list(range(N_QUESTIONS))
    if sorted(ids_q) != expected or sorted(ids_g) != expected or sorted(ids_m) != expected:
        raise ValueError("Hard release ids are not exactly 0..199 in all three files")
    for q in questions:
        if q["video_file"] != f"video_{q['id']:03d}.mp4" or len(q["options_en"]) != 5:
            raise ValueError(f"Unexpected question record {q['id']}")
    return questions, human_gt, mapping


# ---------------------------------------------------------------- OFFICIAL prompt
def build_official_prompt(question, options):
    """Verbatim from test_others.py / test_gemini.py (paper Figure 22)."""
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
    prompt = f"""Please watch the video and answer the following multiple-choice question.

Question: {question}

Options:
{options_text}

Please provide your answer strictly in the following format:

Answer: [Your chosen option letter, e.g., A/B/C/D/E]
Explanation: [Brief explanation in less than 50 words]

Important:
1. You must choose one option from the given choices
2. Keep your explanation concise and clear
3. Strictly follow the format above"""
    return prompt


def question_fields(q, lang):
    """lang='en' matches the released model_results (question_en/options_en);
    lang='zh' matches the scripts' literal default fields (question/options)."""
    if lang == "en":
        return q["question_en"], q["options_en"]
    if lang == "zh":
        return q["question"], q["options"]
    raise ValueError(lang)


# ---------------------------------------------------------------- OFFICIAL parser
def parse_model_output(response_text):
    """Verbatim from test_others.py::parse_model_output."""
    lines = response_text.strip().split('\n')
    answer = None
    explanation = None

    for line in lines:
        line = line.strip()
        # Support both English and Chinese formats
        if line.startswith('Answer:') or line.startswith('Answer:'):
            answer = line.split(':', 1)[-1].strip()
            # Extract letter (A/B/C/D/E)
            if answer and len(answer) > 0:
                answer = answer[0].upper()
        elif line.startswith('Explanation:'):
            explanation = line.split(':', 1)[-1].strip()

    return {
        "answer": answer,
        "explanation": explanation
    }


def official_answer_index(answer):
    """Verbatim rule from test_others.py::process_single_question step 4."""
    if answer and answer in "ABCDE":
        return ord(answer) - ord('A')
    return None


# ---------------------------------------------------------------- OFFICIAL scorer
def build_human_gt_dict(human_data):
    """Verbatim from evaluate_accuracy.py::build_human_gt_dict."""
    human_gt = {}
    for answer in human_data["answers"]:
        question_id = answer["question_id"]
        if "selected" in answer:
            selected_index = answer["selected"]
        else:
            selected_index = answer["correct_answer"]
        human_gt[question_id] = selected_index
    return human_gt


def official_accuracy(model_results, human_gt):
    """Same arithmetic as evaluate_accuracy.py::evaluate_model_with_human_gt."""
    correct = total = 0
    for result in model_results:
        qid = result["question_id"]
        if qid not in human_gt:
            continue
        total += 1
        correct += int(result.get("model_answer_index") == human_gt[qid])
    return {"correct": correct, "total_evaluated": total,
            "accuracy": (correct / total * 100) if total > 0 else 0}

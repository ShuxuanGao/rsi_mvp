"""Translate the 30-case review sample into Chinese with gemini-3.8-flash (text only). 2026-11-28, user-approved, cap $1 list.
One call per case: full ASR transcript (as context), question, options, Teacher attribution, blind-answer evidence.
Originals are never modified; output is outputs/badcase_review_zh_v1/translations.jsonl (resumable).
  python tools/badcase_zh_translate.py dry
  python tools/badcase_zh_translate.py run --approved
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import gdqa_pilot as G
from rsi_mvp.jsonio import append_jsonl, read_jsonl
from rsi_mvp.schemas import schema_errors
from rsi_mvp.teacher import CallFailed, now

OUT = ROOT / "outputs" / "badcase_review_zh_v1"
TD = ROOT / "outputs" / "teacher_diagnosis_neon_v1"
BUDGET = {"max_api_calls": 60, "max_total_tokens": 600000, "max_cost_usd": 1.0}

SYSTEM = """You translate review materials for a Chinese human reviewer of an English video-QA benchmark (Social-IQ style). Translate English into natural, faithful Simplified Chinese.

Rules:
- Preserve meaning, tone, sarcasm, irony, hedging and ambiguity exactly. If an English line is ambiguous, keep it ambiguous in Chinese; do not resolve it.
- Do not add, infer or explain anyone's mental state, motive or emotion that is not in the source text. Do not add stage directions.
- Keep proper names, on-screen text and quoted speech recognisable; quoted speech inside Teacher notes stays in quotes, followed by the Chinese in brackets, e.g. 'not bad'（"还不错"）.
- Keep timestamps, option letters and numbers unchanged.
- Subtitles are raw ASR output and may contain errors. Translate what is written; if a line looks garbled or mis-recognised, translate it literally and list its index in asr_suspect. Non-English subtitle lines: translate them too and note the language in asr_suspect_note.
- Use this glossary: option shortcut=选项捷径; surface reading=字面读法; social reasoning=社会推理; event tracking=事件追踪; audio understanding=音频理解; visual perception=视觉感知; ground truth=标准答案; Student=Student（被测模型）; Teacher=Teacher（诊断模型）.
- The subtitle list is the full dialogue context: use it so that each line is translated consistently with the conversation.

Output one JSON object conforming exactly to the schema. Every list must have the same length and order as its source list. No prose, no code fences."""

USER = """Case: {case_id}

Subtitles (index | start-end s | text):
{subs}

Question: {question}
Options:
{options}

Teacher attribution (a hypothesis written by a diagnosis model; translate, do not judge):
student_error_hypothesis: {hypothesis}
human_verification_items (index | time | check):
{checks}

Teacher blind-answer evidence (index | time | observation):
{evidence}

JSON schema:
{schema}"""


def schema(n_sub, n_opt, n_chk, n_ev):
    arr = lambda n: {"type": "array", "minItems": n, "maxItems": n, "items": {"type": "string"}}
    return {"type": "object", "additionalProperties": False,
            "required": ["subtitles_zh", "question_zh", "options_zh", "hypothesis_zh", "checks_zh", "evidence_zh",
                         "asr_suspect", "asr_suspect_note", "translator_notes"],
            "properties": {"subtitles_zh": arr(n_sub), "question_zh": {"type": "string"}, "options_zh": arr(n_opt),
                           "hypothesis_zh": {"type": "string"}, "checks_zh": arr(n_chk), "evidence_zh": arr(n_ev),
                           "asr_suspect": {"type": "array", "items": {"type": "integer"}},
                           "asr_suspect_note": {"type": "string"},
                           "translator_notes": {"type": "string", "description": "ambiguities kept, idioms, untranslatable wordplay; '' if none"}}}


def load_case(cid):
    src = next(json.loads(l) for l in open(ROOT / "outputs/intentbench_defects_v2/diagnosis_records.jsonl", encoding="utf-8")
               if json.loads(l)["case_id"] == cid)["source_record"]
    att = next(json.loads(l) for l in open(TD / "attribution_results.jsonl", encoding="utf-8") if json.loads(l)["case_id"] == cid)
    bl = next(json.loads(l) for l in open(TD / "blind_answers.jsonl", encoding="utf-8") if json.loads(l)["case_id"] == cid)
    asr = json.loads((OUT / "asr" / (Path(src["video_id"]).stem + ".json")).read_text(encoding="utf-8"))
    return src, att, bl, asr


def build(cid):
    src, att, bl, asr = load_case(cid)
    subs = asr["segments"]
    chk = att["human_verification_items"] or []
    ev = bl["evidence"] or []
    sch = schema(len(subs), len(src["options"]), len(chk), len(ev))
    user = G.fill(USER, case_id=cid,
                  subs="\n".join(f"{s['i']} | {s['start']:.1f}-{s['end']:.1f} | {s['text']}" for s in subs) or "(no speech detected)",
                  question=src["question"], options="\n".join(src["options"]), hypothesis=att["student_error_hypothesis"],
                  checks="\n".join(f"{i} | {c.get('start_s')}-{c.get('end_s')} | {c['check']}" for i, c in enumerate(chk)) or "(none)",
                  evidence="\n".join(f"{i} | {e.get('start_s')}-{e.get('end_s')} | {e['observation']}" for i, e in enumerate(ev)) or "(none)",
                  schema=json.dumps(sch, ensure_ascii=False))
    return sch, user


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dry", "run"]); ap.add_argument("--approved", action="store_true")
    a = ap.parse_args()
    cases = [json.loads(l)["case_id"] for l in open(OUT / "sample_30.jsonl", encoding="utf-8")]
    if a.cmd == "dry":
        tot = 0
        for c in cases:
            _, u = build(c); tot += len(u) + len(SYSTEM)
        print("cases", len(cases), "prompt chars", tot, "est input tokens", tot // 4); return
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    cfg = G.load_cfg()
    cfg["teacher"]["model"] = "gemini-3.8-flash"
    cfg["teacher"]["max_output_tokens_by_task"] = {"zh_translate": 16384}
    cfg["pricing_unverified"] = {"price_in_per_m": 0.75, "price_out_per_m": 3.75}
    cfg["output_dir"], cfg["shared_cache_dir"] = "outputs/badcase_review_zh_v1", "outputs/badcase_review_zh_v1/cache"
    cfg["runs"] = {"translate": {"budget": BUDGET}}
    ctx = G.Ctx(cfg, "translate")
    outp = OUT / "translations.jsonl"
    done = {r["case_id"] for r in read_jsonl(outp)}
    ctx.snapshot("run_start:zh_translate")
    for c in cases:
        if c in done:
            continue
        sch, user = build(c)
        try:
            r = ctx.caller().call(ctx.req("zh_translate", c, SYSTEM, user), lambda d: schema_errors(sch, d), "zh-translate-v1")
        except CallFailed as e:
            append_jsonl(OUT / "translate_failed.jsonl", {"time": now(), "case_id": c, "kind": e.kind, "error": str(e)[:300]})
            print("FAIL", c, e.kind, flush=True); continue
        append_jsonl(outp, {"case_id": c, "time": now(), "model": r.model, "cache_key": r.cache_key, "usage": r.usage,
                            "status": "machine_translated_unreviewed", **r.data})
        print("ok", c, flush=True)
    ctx.snapshot("run_end:zh_translate")
    print("budget", ctx.budget.snapshot(), flush=True)


if __name__ == "__main__":
    main()

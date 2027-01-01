"""Build badcase_analysis_report.md from the frozen outputs of tools/teacher_diagnosis_neon.py (offline, no API).

  python tools/neon_badcase_report.py [--out outputs/teacher_diagnosis_neon_v1]

Every number is computed from the result files; every share states its denominator.
If <out>/report_interpretation.md exists it is inserted as the hand-written interpretation section.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi_mvp.jsonio import read_json, read_jsonl  # noqa: E402

CATS = ["visual_perception", "audio_understanding", "event_tracking", "social_reasoning", "option_shortcut", "unknown"]
TOM = ["belief", "knowledge", "intention", "emotion", "social_goal"]


def pct(a, b):
    return f"{a}/{b} ({a / b:.1%})" if b else f"{a}/0"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def latest(rows):
    d = {}
    for r in rows:
        d[r["case_id"]] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/teacher_diagnosis_neon_v1")
    out = ROOT / ap.parse_args().out
    S = read_json(out / "summary_statistics.json")
    rc = read_json(out / "run_config.json")
    man = read_json(out / "manifest.json")
    recs = {r["case_id"]: r["source_record"] for r in read_jsonl(ROOT / rc["input_records"])}
    tri = {r["case_id"]: r for r in read_jsonl(out / "triage_results.jsonl")}
    comp = {r["case_id"]: r for r in read_jsonl(out / "teacher_comparison.jsonl")}
    blind = latest(read_jsonl(out / "blind_answers.jsonl"))
    attr = latest(read_jsonl(out / "attribution_results.jsonl"))
    text = latest(read_jsonl(out / "text_only_answers.jsonl"))
    failed = read_jsonl(out / "failed_samples.jsonl")
    snaps = [s for s in read_jsonl(out / "cost" / "gateway_snapshots.jsonl") if "model_stats" in s]
    N = len(tri)
    cand = [r for r in tri.values() if r["triage"] == "student_error_candidate"]
    A = list(attr.values())
    L = []
    w = L.append

    # ---------------------------------------------------------------- 1 model / config
    t = rc["teacher"]
    w(f"# Student Bad Case diagnosis with gemini-4-neon ({S['time'][:10]})")
    w("")
    w("All Teacher labels in this report are `teacher_hypothesis` with `confirmed=false`. Shares are over Student bad "
      "cases, or the subset named next to them. They are not Student capability error rates.")
    w("")
    w("## 1. Model and configuration")
    w("")
    w(f"- Teacher: `{t['model']}` via the tokenkey gateway (Gemini-native `generateContent`, `{t['api_root']}`). "
      f"Returned `modelVersion` counts: {S['model_versions_returned']}.")
    w(f"- Generation: temperature {t['temperature']}, max_output_tokens {t['max_output_tokens']}, timeout "
      f"{t['timeout_s']} s, {t['max_attempts']} attempts with exponential backoff from {t['backoff_s']} s, "
      f"{rc['run']['workers']} workers, JSON response mode, model-default thinking.")
    w(f"- Video: {rc['video_strategy']}.")
    w("- Prompts (sha256 prefix): " + "; ".join(f"{s}=`{v['name']}` {v['version']} ({v['sha256_16']})"
                                               for s, v in rc["prompts"].items()))
    w(f"- Input: `{rc['input_records']}` (sha256 {rc['input_sha256'][:16]}). Budget caps: {rc['run']['budget']}; "
      f"quota floor ${rc['run'].get('min_quota_remaining_usd')}.")
    w(f"- Invocations: " + ", ".join(f"{i['time']} `{i['cmd']}`" for i in rc["invocations"]) + ".")
    U = S["usage"]
    rows = []
    for task in ("blind_answer", "attribution", "text_only"):
        rows.append([task, U.get(f"{task}.calls", 0), f"{U.get(f'{task}.input_tokens', 0):,}",
                     f"{U.get(f'{task}.output_tokens', 0):,}", f"{U.get(f'{task}.thinking_tokens', 0):,}"])
    w("")
    L += table(["task", "API attempts with usage", "input tokens", "output tokens", "thinking tokens"], rows)
    raw = read_jsonl(out / "raw_responses.jsonl")
    trunc = [r for r in raw if r.get("finish_reason") == "MAX_TOKENS"]
    errs = read_jsonl(out / "errors.jsonl")
    n_trunc_err = sum(e["kind"] == "max_tokens" for e in errs)
    w("")
    w(f"- Truncated (MAX_TOKENS) attempts: {n_trunc_err}. They are billed but not in `requests.jsonl`. "
      f"{len(trunc)} of them were logged with real usage after the counter fix; the earlier "
      f"{n_trunc_err - len(trunc)} are estimated at prompt + 16,384 output tokens.")
    smoke = ROOT / "outputs/teacher_diagnosis_neon_smoke/cost/gateway_snapshots.jsonl"
    ss = [x for x in read_jsonl(smoke) if "model_stats" in x] if smoke.exists() else []
    if len(ss) >= 2:
        pk = lambda x: next((m for m in x["model_stats"] if m["model"] == t["model"]), {})  # noqa: E731
        w(f"- Smoke test (5 cases, `outputs/teacher_diagnosis_neon_smoke/`): gateway list ${pk(ss[-1])['cost'] - pk(ss[0])['cost']:.2f}, "
          f"actual ${pk(ss[-1])['actual_cost'] - pk(ss[0])['actual_cost']:.2f}.")
    if len(snaps) >= 2:
        pick = lambda s: next((m for m in s["model_stats"] if m["model"] == t["model"]), {})  # noqa: E731
        a, b = pick(snaps[0]), pick(snaps[-1])
        w("")
        w(f"- Gateway billing for `{t['model']}` from {snaps[0]['time']} to {snaps[-1]['time']} (includes all users of "
          f"the shared key on this model): list cost ${b['cost'] - a['cost']:.2f}, billed actual_cost "
          f"${b['actual_cost'] - a['actual_cost']:.2f}, {b['requests'] - a['requests']} requests. Quota remaining "
          f"${snaps[0]['quota']['remaining']:.2f} -> ${snaps[-1]['quota']['remaining']:.2f}. The 5-case smoke test "
          f"(separate directory) is not included.")
    w("")

    # ---------------------------------------------------------------- 2 totals
    w("## 2. Processing totals")
    w("")
    w(f"- Input records: {man['n_input']}; valid: {man['n_valid']}; invalid: {len(man['invalid'])}. "
      f"All {man['n_input']} records are SocialIQ-sourced IntentBench items the Student answered wrong.")
    w(f"- Student predictions that are not a single letter: {len(man['multi_letter_predictions'])} "
      f"({', '.join(man['multi_letter_predictions'])}). These go to `needs_human_review`.")
    sc = S["stage_completion"]
    rows = [[s, sc[s]["completed"], sc[s]["denominator"],
             f"{sc[s]['completed'] / sc[s]['denominator']:.1%}" if sc[s]["denominator"] else "n/a",
             sc[s]["denominator"] - sc[s]["completed"]] for s in ("blind", "attribute", "textonly")]
    w("")
    L += table(["stage", "completed", "denominator", "success rate", "not completed"], rows)
    w("")
    w(f"- Final failures by stage/kind (`failed_samples.jsonl`): {S['failed_samples_by_stage'] or 'none'}.")
    w(f"- Retried attempt errors (most later succeeded): {S['attempt_errors_logged (retried, not necessarily final)'] or 'none'}.")
    w(f"- Blind answers whose option labels needed text-to-letter mapping: {S['option_labels_normalised_cases']}.")
    w("")

    # ---------------------------------------------------------------- 3 triage
    w("## 3. Triage (Stage C)")
    w("")
    tv = S["triage_v3"]
    reason_ex = defaultdict(list)
    for r in tri.values():
        reason_ex[r["triage"]].append(r["triage_reason"])
    meaning = {
        "student_error_candidate": "blind Teacher supports only the GT option and not the Student's option",
        "teacher_gt_disagree": "GT is not among the options the blind Teacher finds defensible",
        "gt_ambiguous": "GT is defensible, but so is the Student's option or several options",
        "benchmark_defect_suspected": "blind Teacher flagged the GT option as duplicate, non-answer or wrong entity",
        "evidence_insufficient": "blind Teacher answered `none` or with low confidence",
        "needs_human_review": "Student prediction is not a single letter",
        "api_or_parse_failure": "blind stage has no valid output",
    }
    rows = [[k, v, f"{v / tv['denominator']:.1%}", meaning.get(k, "")] for k, v in tv["counts"].items()]
    L += table(["triage", f"cases (of {tv['denominator']})", "share", "rule"], rows)
    w("")
    w("Only `student_error_candidate` cases are attributed to the Student. The other routes are not evidence of a "
      "benchmark error: `teacher_gt_disagree` can be a Teacher miss, and `benchmark_defect_suspected` is the "
      "Teacher's flag, not a verified defect.")
    lg = S["legacy_v2_rule_triage_on_new_blind"]
    w("")
    w(f"Old v2 triage rule applied to the same new blind answers (for comparability, n={lg['denominator']}): {lg['counts']}.")
    w("")
    w(f"- Blind answer equals GT: {pct(S['blind_vs_gt']['numerator'], S['blind_vs_gt']['denominator'])}. "
      f"GT among defensible options: {pct(S['gt_defensible']['numerator'], S['gt_defensible']['denominator'])}. "
      f"Student option among defensible options: {pct(S['student_defensible']['numerator'], S['student_defensible']['denominator'])}.")
    w(f"- Blind confidence: {S['blind_confidence']['counts']} (n={S['blind_confidence']['denominator']}).")
    to = S["text_only_vs_gt"]
    lr = S["language_shortcut_risk (text-only==GT with medium/high conf)"]
    lrc = S["language_shortcut_risk_among_candidates"]
    w(f"- Text-only (no video) equals GT: {pct(to['numerator'], to['denominator'])}; chance is 25% (4 options). "
      f"Language-shortcut risk flag (text-only = GT with medium/high confidence): {pct(lr['numerator'], N)} of all "
      f"cases; among candidates {pct(lrc['numerator'], lrc['denominator'])}. "
      f"This is a risk signal, not proof of leakage.")
    w("")

    # ---------------------------------------------------------------- 4 distributions
    w("## 4. Three populations (question type)")
    w("")
    D = S["distributions"]
    keys = list(D)
    qts = sorted({q for k in keys for q in D[k]["counts"]})
    rows = [[q] + [f"{D[k]['counts'].get(q, 0)} ({D[k]['share'].get(q, 0):.0%})" for k in keys] for q in qts]
    L += table(["question type"] + [f"{k.split(' ')[0]} n={D[k]['denominator']}" for k in keys], rows)
    w("")
    w("A = all original Student bad cases; B = cases with a completed blind diagnosis; C = Student-error candidates.")
    w("")

    # ---------------------------------------------------------------- 5 attribution
    w("## 5. Error attribution of Student-error candidates (Stage D)")
    w("")
    ap_ = S["attribution_primary (over attributed candidates)"]
    conf = defaultdict(Counter)
    for a in A:
        conf[a["primary_category"]][a["confidence"]] += 1
    lrisk = Counter(a["primary_category"] for a in A if tri[a["case_id"]]["language_shortcut_risk"])
    rows = [[c, ap_["counts"].get(c, 0), f"{ap_['share'].get(c, 0):.1%}", conf[c].get("high", 0),
             conf[c].get("medium", 0), conf[c].get("low", 0), lrisk.get(c, 0)] for c in CATS]
    L += table([f"primary category (n={ap_['denominator']})", "cases", "share", "high conf", "medium", "low",
                "with text-only shortcut risk"], rows)
    sec = Counter(x for a in A for x in a["secondary_categories"])
    w("")
    w(f"Secondary categories (a case may have several, n={len(A)}): {dict(sec.most_common())}.")
    fg = S["fine_grained_tags (cases may carry several)"]
    w("")
    w(f"Fine-grained ToM tags (optional; {fg['cases_with_any_tag']}/{fg['denominator_cases']} attributed cases carry "
      f"at least one): {fg['counts']}.")
    cross = defaultdict(Counter)
    for a in A:
        for tg in a["fine_grained_capabilities"] or ["(none)"]:
            cross[a["primary_category"]][tg] += 1
    w("")
    L += table(["primary \\ tag"] + TOM + ["(none)"],
               [[c] + [cross[c].get(tg, 0) for tg in TOM + ["(none)"]] for c in CATS])
    w("")
    bq = S["attribution_primary_by_question_type"]
    L += table(["question type", "n"] + CATS, [[q, sum(bq[q].values())] + [bq[q].get(c, 0) for c in CATS] for q in bq])
    w("")

    # ---------------------------------------------------------------- 6 old vs new
    w("## 6. Old Teacher (gemini-3.8-flash, 2026-11-17) vs new Teacher (gemini-4-neon)")
    w("")
    o = S["old_vs_new"]
    ba = o["blind_answer_agreement (both teachers answered)"]
    w(f"- Blind answer agreement where both answered: {pct(ba['numerator'], ba['denominator'])}. "
      f"New blind answers for cases the old Teacher failed on: {o['new_blind_cases_missing_in_old']}.")
    w(f"- GT defensible: old {pct(o['old_gt_defensible']['numerator'], o['old_gt_defensible']['denominator'])}, "
      f"new {pct(o['new_gt_defensible']['numerator'], o['new_gt_defensible']['denominator'])} (same case set). "
      f"Transitions old->new: {o['gt_support_transitions old->new']}.")
    w(f"- Student-error candidates: old {o['old_candidates']} (old rule, old blind), new {o['new_candidates_v3']} "
      f"(v3 rule, new blind), in both {o['candidates_in_both']}.")
    tt = o["triage_v2rule_transitions old->new"]
    w("- Triage transitions using the same v2 rule on both Teachers' blind answers (isolates the Teacher change from "
      "the rule change):")
    w("")
    L += table(["old -> new", "cases"], [[k, v] for k, v in tt.items()])
    w("")
    aa = o["attribution_primary_agreement (both attributed)"]
    w(f"- Primary attribution agreement where both Teachers attributed: {pct(aa['numerator'], aa['denominator'])}.")
    mat = defaultdict(Counter)
    for r in comp.values():
        if r["old_primary"] and r["new_primary"]:
            mat[r["old_primary"]][r["new_primary"]] += 1
    w("")
    L += table(["old \\ new"] + CATS, [[c] + [mat[c].get(d, 0) for d in CATS] for c in CATS])
    w("")
    od = o["old_attr_category_dist (old candidates)"]
    w("- Primary category share, old vs new (each over its own candidate set): " + "; ".join(
        f"{c} {od['share'].get(c, 0):.0%} (of {od['denominator']}) vs {ap_['share'].get(c, 0):.0%} (of {ap_['denominator']})"
        for c in CATS))
    w(f"- Divergent cases (blind answer, v2-rule triage or primary category differ): {o['divergent_cases']}/{N}; "
      f"listed in `teacher_comparison.jsonl` with `divergent=true`.")
    w("")

    # ---------------------------------------------------------------- 7 typical ToM cases
    w("## 7. Typical social-mind bad cases (Teacher hypotheses, unverified)")
    w("")
    pref = {"high": 0, "medium": 1, "low": 2}

    def case_block(a):
        cid = a["case_id"]
        sr, b = recs[cid], blind[cid]
        ev = b["blind"]["evidence"]
        w(f"**{cid}** ({sr['question_type']}; primary `{a['primary_category']}`, tags {a['fine_grained_capabilities']}, "
          f"confidence {a['confidence']}; old Teacher: {comp[cid]['old_primary'] or 'not attributed'})")
        w("")
        w(f"- Q: {sr['question']}")
        for op in sr["options"]:
            mark = " <- GT" if op.startswith(sr["ground_truth"]) else ""
            mark += " <- Student" if op.startswith(sr["prediction"]) else ""
            w(f"  - {op}{mark}")
        for i in a["evidence_refs"][:3]:
            if i < len(ev):
                e = ev[i]
                w(f"- ev{i} [{e['start_s']}-{e['end_s']} s, {e['modality']}]: {e['observation']}")
        w(f"- Hypothesis: {a['student_error_hypothesis']}")
        w(f"- Blind Teacher answer: {b['teacher_answer']} (defensible {sorted(b['blind']['defensible_options'])}, "
          f"confidence {b['confidence']}). Text-only answer: {tri[cid]['text_only_answer']}")
        w("")

    w("### 7a. One case per primary category")
    w("")
    picked = set()
    for cat in CATS:
        pool = sorted([a for a in A if a["primary_category"] == cat],
                      key=lambda a: (pref[a["confidence"]], tri[a["case_id"]]["text_only_eq_gt"] is True, a["case_id"]))  # prefer video-necessary
        for a in pool[:1]:
            picked.add(a["case_id"])
            case_block(a)
    w("### 7b. Social-mind (ToM) tagged cases")
    w("")
    for tag in TOM:
        pool = sorted([a for a in A if tag in a["fine_grained_capabilities"] and a["case_id"] not in picked
                       and a["primary_category"] in ("social_reasoning", "audio_understanding", "visual_perception")],
                      key=lambda a: (pref[a["confidence"]], a["case_id"]))
        for a in pool[:1 if tag in ("knowledge", "social_goal") else 2]:
            picked.add(a["case_id"])
            case_block(a)
    w("")

    # ---------------------------------------------------------------- 8 undecidable
    w("## 8. Cases the current evidence cannot decide")
    w("")
    und = [r for r in tri.values() if r["triage"] in ("evidence_insufficient", "gt_ambiguous", "needs_human_review",
                                                      "api_or_parse_failure")]
    unk = [a for a in A if a["primary_category"] == "unknown" or a["confidence"] == "low"]
    w(f"- Triage routes without a decision: {dict(Counter(r['triage'] for r in und))} (total {len(und)}/{N}).")
    w(f"- Attributed candidates with primary `unknown` or low confidence: {len(unk)}/{len(A)}.")
    w(f"- `teacher_gt_disagree` ({tv['counts'].get('teacher_gt_disagree', 0)}) and `benchmark_defect_suspected` "
      f"({tv['counts'].get('benchmark_defect_suspected', 0)}) also need human review before any GT is changed.")
    w("")
    rows = [[r["case_id"], r["triage"], r["triage_reason"][:110].replace("|", "/")]
            for r in sorted(und, key=lambda r: (r["triage"], r["case_id"]))[:25]]
    L += table(["case_id", "triage", "reason (first 25; full list in triage_results.jsonl)"], rows)
    w("")

    # ---------------------------------------------------------------- 9 interpretation
    interp = out / "report_interpretation.md"
    if interp.exists():
        w(interp.read_text(encoding="utf-8").strip())
        w("")

    chg = out / "report_changes.md"
    if chg.exists():
        w(chg.read_text(encoding="utf-8").strip())
        w("")

    # ---------------------------------------------------------------- 10 files
    w("## Files")
    w("")
    for f, d in [("blind_answers.jsonl", "Stage A raw + parsed"), ("text_only_answers.jsonl", "Stage B raw + parsed"),
                 ("triage_results.jsonl", f"Stage C, all {N} cases with reason"),
                 ("attribution_results.jsonl", "Stage D, candidates only"),
                 ("teacher_comparison.jsonl", "old vs new per case"), ("summary_statistics.json", "all counts"),
                 ("failed_samples.jsonl", "cases without a result per stage"),
                 ("raw_responses.jsonl / requests.jsonl / errors.jsonl", "every response, usage, attempt error"),
                 ("progress.jsonl", "failures, stops, heartbeats with memory"), ("cost/gateway_snapshots.jsonl", "billing"),
                 ("run_config.json / manifest.json", "model, prompts, input hash, case list")]:
        w(f"- `{f}`: {d}")
    (out / "badcase_analysis_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / 'badcase_analysis_report.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()

"""Phase 0B (D5): Cascaded Verification (S0->S4), Unified `decide_v3`, and Targeted Single-Attempt Rewrite.

Key V3 Fixes over V2:
1. Strict Low-to-High Cascade: S0 Deterministic Precheck -> S1 Q-only (2x) -> S2 Selective Transcript
   Ablation (2x) -> S3 Student-Condition Blind Video (1x) -> S4 Aligned Evidence Audit (1x).
   Q-only 2/2 hard fail short-circuits IMMEDIATELY before any video API call!
2. Aligned Distractor Role Vocabulary: exact V3 roles shared across generator, auditor, and decide_v3.
3. ATOMS v1 Multi-Label + `unmapped` support: no false `capability_mismatch` on cross-turn T2 questions.
4. Independent QA vs Demonstration Admission: `qa_verified` / `eligible_for_rl` is completely decoupled
   from `demonstration_verified` / `eligible_for_sft` so a flawed demo never discards a valid RLVR QA!
5. Strict `max_repairs = 1` ONLY on repairable failure codes, re-entering full cascade from S0.
6. Explicit `incomplete_call` isolation: network/API failures never pollute valid rate or repair rate.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable

from . import ALLOWED_PRIMARY_SKILLS, ALL_OPTION_ROLES, ATOMS_V1_SKILLS, DISTRACTOR_ROLES

INTERNAL_REFS = [
    (r"\b(?:lines?|utterances?|utts?|clips?)\s*#?\s*\d+", "line_number"),
    (r"\bspeaker of\b", "speaker_of_line"),
    (r"\b[ef]\d{1,2}\b", "evidence_id"),
    (r"\b\d+(?:\.\d+)?\s?(?:s|sec|secs|seconds)\b", "timestamp"),
    (r"\b\d{1,2}:\d{2}\b", "timestamp"),
]

DEMO_FORBIDDEN_PATTERNS = [
    (r"\boption\s+[A-D]\b", "demo_option_letter"),
    (r"\bchoice\s+[A-D]\b", "demo_option_letter"),
    (r"\banswer\s*:\s*[A-D]\b", "demo_inline_answer_tag"),
    (r"\bstep\s*[1-9]\b", "demo_cot_boilerplate"),
    (r"\bin conclusion\b", "demo_cot_boilerplate"),
]

STOP = set(
    """a an the of to in on at for and or but is are was were be been being he she his her him they them their it its
    this that these those what why which who whom how when while after before during as by with from into about than
    then there here does do did has have had not no just so very only one two all any some each other another again
    ever never also can could would should will herself himself themselves our we you your i me my scene man woman
    person people""".split()
)


def content_words(text: str) -> set[str]:
    return {
        w[:-1] if w.endswith("s") and len(w) > 4 else w
        for w in re.findall(r"[a-z]+", (text or "").lower().replace("'s", ""))
        if w not in STOP and len(w) > 2
    }


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def find_internal_refs(text: str) -> list[str]:
    return sorted({why for pat, why in INTERNAL_REFS if re.search(pat, text or "", re.I)})


def opt_text(q: dict[str, Any], label: str) -> str:
    return next(o["text"] for o in q["options"] if o["label"] == label)


def precheck_s0(
    q: dict[str, Any],
    speaker_names: set[str],
    existing_same_dialogue_sigs: list[set[str]] | None = None,
    *,
    length_ratio_max: float = 1.4,
    paraphrase_jaccard_max: float = 0.70,
    intra_dedup_max: float = 0.45,
    demo_max_words: int = 80,
) -> dict[str, Any]:
    """Stage S0: Zero-cost deterministic QA + Demo precheck."""
    qa_hard: list[str] = []
    qa_review: list[str] = []
    demo_hard: list[str] = []

    texts = [q["question"]] + [o["text"] for o in q["options"]]
    joined = " ".join(texts)

    # 1. Internal references & character names
    refs = find_internal_refs(joined)
    if refs:
        qa_hard.append("locate:internal_reference")
    names = sorted({n for n in speaker_names if len(n) >= 3 and re.search(rf"\b{re.escape(n)}\b", joined, re.I)})
    if names:
        qa_hard.append("format:character_name")

    # 2. Option structure, roles, length ratio, paraphrase check
    opts = q.get("options") or []
    if [o["label"] for o in opts] != list("ABCD"):
        qa_hard.append("format:invalid_option_labels")
    else:
        lens = [len(o["text"].strip()) for o in opts]
        if min(lens) == 0 or max(lens) > length_ratio_max * min(lens):
            qa_hard.append("format:option_length_ratio")
        for i in range(4):
            if opts[i].get("role") not in ALL_OPTION_ROLES:
                qa_hard.append("format:invalid_distractor_role")
            for j in range(i + 1, 4):
                if jaccard(content_words(opts[i]["text"]), content_words(opts[j]["text"])) >= paraphrase_jaccard_max:
                    qa_hard.append("format:paraphrase_options")

    # 3. Skill vocabulary check
    if q.get("primary_skill") not in ALLOWED_PRIMARY_SKILLS:
        qa_hard.append("format:invalid_primary_skill")
    if any(s not in ATOMS_V1_SKILLS for s in (q.get("skills") or [])):
        qa_hard.append("format:invalid_atoms_skill")

    # 4. Evidence depth & gap self-report
    ev = q.get("evidence") or []
    ev_utts = {e["utt"] for e in ev}
    ev_mods = {e["modality"] for e in ev}
    if len(ev) < 2 or (len(ev_utts) < 2 and len(ev_mods) < 2):
        qa_hard.append("depth:single_evidence")
    if q.get("gap_dependency"):
        qa_hard.append("gap:self_reported")

    # 5. Intra-dialogue dedup
    cor_text = opt_text(q, q["answer"]) if [o["label"] for o in opts] == list("ABCD") else ""
    sig = content_words(q["question"] + " " + cor_text)
    if existing_same_dialogue_sigs:
        if any(jaccard(sig, prev) > intra_dedup_max for prev in existing_same_dialogue_sigs):
            qa_hard.append("dedup:intra_dialogue_duplicate")

    # 6. Stem-word-only-in-correct lexical clue (review flag)
    if [o["label"] for o in opts] == list("ABCD"):
        dis_words = set().union(*(content_words(o["text"]) for o in opts if o["label"] != q["answer"]))
        only_cor = (content_words(q["question"]) & content_words(cor_text)) - dis_words
        if only_cor:
            qa_review.append("lexical:stem_word_only_in_correct")
    else:
        only_cor = set()

    # 7. Independent evidence_demo deterministic checks (NEVER fail QA!)
    demo = (q.get("evidence_demo") or "").strip()
    if not demo:
        demo_hard.append("demo:missing")
    else:
        if len(demo.split()) > demo_max_words:
            demo_hard.append("demo:too_long")
        if find_internal_refs(demo):
            demo_hard.append("demo:internal_reference")
        if any(len(n) >= 3 and re.search(rf"\b{re.escape(n)}\b", demo, re.I) for n in speaker_names):
            demo_hard.append("demo:character_name")
        for pat, code in DEMO_FORBIDDEN_PATTERNS:
            if re.search(pat, demo, re.I):
                demo_hard.append(code)

    return {
        "qa_hard": sorted(set(qa_hard)),
        "qa_review": sorted(set(qa_review)),
        "demo_hard": sorted(set(demo_hard)),
        "internal_refs": refs,
        "names": names,
        "stem_words_only_in_correct": sorted(only_cor),
    }


def _is_confident_hit(run: dict[str, Any]) -> bool:
    return bool(run.get("correct")) and run.get("confidence") in ("medium", "high")


def decide_v3(
    q: dict[str, Any],
    pre: dict[str, Any],
    ver: dict[str, Any],
    *,
    incomplete_error: bool = False,
    transcript_ablation_required: bool = False,
    rl_allow_tiers: tuple[str, ...] = ("valid_strict", "valid_standard"),
    sft_allow_tiers: tuple[str, ...] = ("valid_strict",),
) -> dict[str, Any]:
    """Unified V3 decision logic decoupling QA/RLVR admission from Demonstration/SFT admission."""
    qa_hard = set(pre.get("qa_hard") or [])
    qa_review = set(pre.get("qa_review") or [])
    demo_hard = set(pre.get("demo_hard") or [])

    if incomplete_error:
        return {
            "tier": "incomplete_call",
            "qa_verified": False,
            "demonstration_verified": False,
            "eligible_for_rl": False,
            "eligible_for_sft": False,
            "qa_hard": sorted(qa_hard | {"verify:incomplete"}),
            "qa_review": sorted(qa_review),
            "demo_hard": sorted(demo_hard),
            "short_circuited_at": ver.get("short_circuited_at"),
            "modality_verified": "unknown",
            "reassigned_from_t3b": False,
        }

    # S1: Q-only shortcut check
    tq = ver.get("text_qonly") or []
    n_qonly_conf = sum(1 for r in tq if _is_confident_hit(r))
    if len(tq) == 2:
        if n_qonly_conf == 2:
            qa_hard.add("shortcut:question_options_only")
        elif n_qonly_conf == 1:
            qa_review.add("shortcut:question_options_only_single_run")
        elif any(r.get("correct") for r in tq):
            qa_review.add("shortcut:question_options_only_low_conf")

    # S2: Selective Transcript Ablation (note: tests transcript sufficiency only, NOT visual vs audio!)
    tt = ver.get("text_transcript") or []
    reassigned_from_t3b = False
    modality_verified = "not_tested"
    if len(tt) == 2:
        t_suff = all(_is_confident_hit(r) for r in tt)
        modality_verified = "transcript_sufficient" if t_suff else "transcript_insufficient"
        if q.get("is_t3b_probe") and t_suff:
            # T3b requires transcript NOT to suffice. Check if multi-turn -> reassign to T3a, else hard reject.
            ev_utts = {e["utt"] for e in q.get("evidence", [])}
            if len(ev_utts) >= 2:
                reassigned_from_t3b = True
                qa_review.add("t3b:reassigned_to_t3a_contextual")
            else:
                qa_hard.add("t3b:transcript_suffices_single_turn")
    elif transcript_ablation_required and not qa_hard:
        qa_hard.add("verify:transcript_ablation_missing")

    # S3: Student-condition blind video check
    sb = ver.get("student_blind")
    if sb is not None:
        if sb.get("anchor") != "unique":
            qa_hard.add(f"locate:anchor_{sb.get('anchor')}")
        if sb.get("answer") != q["answer"]:
            qa_hard.add("correctness:blind_disagrees")
        if sb.get("other_defensible_options"):
            qa_hard.add("correctness:other_option_defensible")
        if not sb.get("answerable_from_video", False):
            qa_hard.add("correctness:not_answerable_from_video")

    # S4: Aligned Evidence Audit + Independent Demo Audit
    au = ver.get("audit")
    if au is not None:
        if any(c.get("verdict") in ("unsupported", "contradicted") for c in au.get("claims", [])):
            qa_hard.add("evidence:claim_unsupported")
        if any(c.get("verdict") == "cannot_see" for c in au.get("claims", [])):
            qa_review.add("evidence:claim_cannot_see")
        if au.get("identity_consistent") == "no":
            qa_hard.add("format:identity_ambiguous")
        if au.get("answer_unique") == "no":
            qa_hard.add("correctness:answer_not_unique")
        if au.get("requires_gap_info") == "yes":
            qa_hard.add("gap:audit")
        if au.get("requires_show_knowledge") == "yes":
            qa_hard.add("outside_knowledge:show")

        tests = au.get("tests")
        if tests in ("label_classification", "explicit_statement", "other"):
            qa_hard.add(f"tom:{tests}")
        elif tests == "action_or_event_recall" and q.get("primary_skill") != "unmapped":
            qa_review.add("tom:action_or_event_recall")
        elif tests == "single_utterance_inference" and q.get("question_mechanism") == "partial_evidence":
            qa_hard.add("mechanism:partial_evidence_single_utterance")

        # ATOMS v1 multi-label + unmapped skill agreement
        decl = q.get("primary_skill")
        judged_primary = au.get("atoms_primary_judged")
        judged_set = set(au.get("atoms_skills_judged") or [])
        atoms_ok = (
            au.get("skill_match") == "yes"
            or decl == judged_primary
            or (decl in judged_set)
            or (decl == "unmapped" and judged_primary == "unmapped")
        )
        if not atoms_ok:
            qa_hard.add("atoms:skill_mismatch")

        # Distractor role checks (exact V3 role vocabulary!)
        bad_roles = [d for d in au.get("distractor_checks", []) if d.get("role_holds") == "no"]
        if bad_roles:
            qa_review.add("distractor:role_does_not_hold")

        # Independent Demonstration Audit — affects ONLY demo_hard / eligible_for_sft!
        da = au.get("demo_audit") or {}
        if da.get("faithful_to_video") != "yes":
            demo_hard.add("demo:unfaithful_to_video")
        if da.get("supports_answer") != "yes":
            demo_hard.add("demo:does_not_support_answer")
        if da.get("no_hallucinated_cue") != "yes":
            demo_hard.add("demo:hallucinated_cue")
        if da.get("concise_and_clean") != "yes":
            demo_hard.add("demo:not_concise_or_clean")

    # Completeness verification when not short-circuited
    complete = (
        len(tq) == 2
        and (not transcript_ablation_required or len(tt) == 2)
        and sb is not None
        and au is not None
    )
    if not qa_hard and not complete:
        qa_hard.add("verify:incomplete")

    qa_hard_list = sorted(qa_hard)
    qa_review_list = sorted(qa_review)
    demo_hard_list = sorted(demo_hard)

    qa_verified = complete and not qa_hard_list
    if qa_verified and n_qonly_conf == 0:
        tier = "valid_strict"
    elif qa_verified:
        tier = "valid_standard"
    else:
        tier = "rejected"

    # Independent SFT & RLVR eligibility!
    demo_verified = qa_verified and (not demo_hard_list)
    eligible_for_rl = qa_verified and (tier in rl_allow_tiers)
    eligible_for_sft = demo_verified and (tier in sft_allow_tiers)

    return {
        "tier": tier,
        "qa_verified": qa_verified,
        "demonstration_verified": demo_verified,
        "eligible_for_rl": eligible_for_rl,
        "eligible_for_sft": eligible_for_sft,
        "qa_hard": qa_hard_list,
        "qa_review": qa_review_list,
        "demo_hard": demo_hard_list,
        "short_circuited_at": ver.get("short_circuited_at"),
        "modality_verified": modality_verified,
        "transcript_ablation_scope_note": (
            "Transcript ablation measures transcript sufficiency only; it does not isolate visual vs audio contribution."
            if len(tt) == 2
            else None
        ),
        "reassigned_from_t3b": reassigned_from_t3b,
    }


def is_repairable(decision: dict[str, Any], repairable_prefixes: tuple[str, ...]) -> bool:
    hard = decision.get("qa_hard") or []
    if not hard or decision.get("tier") == "incomplete_call":
        return False
    if "verify:incomplete" in hard:
        return False
    return all(h.startswith(repairable_prefixes) for h in hard)


def build_rewrite_feedback(decision: dict[str, Any], ver: dict[str, Any], pre: dict[str, Any]) -> tuple[str, str]:
    """Return (mode, feedback_text) for targeted single-attempt rewrite."""
    hard = decision.get("qa_hard") or []
    mode = "stem_only" if all(h.startswith("locate:") for h in hard) else "stem_and_options"
    lines = []
    for h in hard:
        if h.startswith("shortcut:"):
            hits = [r for r in (ver.get("text_qonly") or []) if r.get("correct")]
            reasons = " | ".join((r.get("reason") or "")[:240] for r in hits)
            lines.append(
                f"- Q-only shortcut failed ({len(hits)}/2 runs without video picked the gold option). "
                f"Reasons: {reasons}. Equalize distractor depth, length, specificity, and pre-video plausibility."
            )
        elif h == "locate:internal_reference":
            lines.append(f"- Remove internal references {pre.get('internal_refs')}; describe the moment naturally.")
        elif h == "format:character_name":
            lines.append(f"- Remove character names {pre.get('names')}; use visible appearance descriptors.")
        elif h.startswith("locate:anchor_"):
            sb = ver.get("student_blind") or {}
            lines.append(
                f"- Video blind viewer got anchor={sb.get('anchor')}; issues={sb.get('issues')}. "
                "Make the stem uniquely pick out one moment."
            )
        elif h.startswith("format:"):
            lines.append(f"- Fix format issue {h}: keep 4 distinct options with max length <= 1.4x min length.")
    return mode, "\n".join(lines)


def run_cascaded_verification(
    q: dict[str, Any],
    *,
    speaker_names: set[str],
    existing_same_dialogue_sigs: list[set[str]] | None,
    call_qonly: Callable[[dict[str, Any], int], dict[str, Any]],
    call_transcript_ablation: Callable[[dict[str, Any], int], dict[str, Any]],
    call_student_blind: Callable[[dict[str, Any]], dict[str, Any]],
    call_audit: Callable[[dict[str, Any]], dict[str, Any]],
    run_transcript_ablation: bool = False,
    cfg_verify: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Execute S0 -> S1 -> S2 -> S3 -> S4 with strict early short-circuiting.

    Returns (precheck, verification_payload, decision, errors).
    """
    vc = cfg_verify or {}
    pre = precheck_s0(
        q,
        speaker_names,
        existing_same_dialogue_sigs,
        length_ratio_max=float(vc.get("option_length_ratio_max", 1.4)),
        paraphrase_jaccard_max=float(vc.get("paraphrase_jaccard_max", 0.70)),
        intra_dedup_max=float(vc.get("intra_dialogue_dedup_jaccard_max", 0.45)),
        demo_max_words=int(vc.get("demo_max_words", 80)),
    )
    ver: dict[str, Any] = {"short_circuited_at": None}
    errs: list[dict[str, Any]] = []

    # S0 short-circuit: do NOT call ANY API if deterministic QA hard rules fail!
    if pre["qa_hard"]:
        ver["short_circuited_at"] = "S0_precheck"
        dec = decide_v3(q, pre, ver, transcript_ablation_required=run_transcript_ablation)
        return pre, ver, dec, errs

    # S1: Q-only 2x
    try:
        tq = [call_qonly(q, i) for i in range(int(vc.get("qonly_runs", 2)))]
        ver["text_qonly"] = tq
    except Exception as e:
        errs.append({"stage": "S1_qonly", "kind": getattr(e, "kind", type(e).__name__), "error": str(e)[:300]})
        dec = decide_v3(q, pre, ver, incomplete_error=True, transcript_ablation_required=run_transcript_ablation)
        return pre, ver, dec, errs

    if len(tq) == 2 and all(_is_confident_hit(r) for r in tq):
        # CRITICAL COST GUARD: Stop immediately before ANY video call (S3/S4)!
        ver["short_circuited_at"] = "S1_qonly"
        dec = decide_v3(q, pre, ver, transcript_ablation_required=run_transcript_ablation)
        return pre, ver, dec, errs

    # S2: Selective Transcript Ablation 2x (ONLY if T3b probe OR sampled claimed-AV item)
    if run_transcript_ablation:
        try:
            tt = [call_transcript_ablation(q, i) for i in range(int(vc.get("transcript_ablation_runs", 2)))]
            ver["text_transcript"] = tt
        except Exception as e:
            errs.append({"stage": "S2_transcript", "kind": getattr(e, "kind", type(e).__name__), "error": str(e)[:300]})
            dec = decide_v3(q, pre, ver, incomplete_error=True, transcript_ablation_required=True)
            return pre, ver, dec, errs
        # Short-circuit single-turn T3b that failed transcript ablation before video calls
        if q.get("is_t3b_probe") and all(_is_confident_hit(r) for r in tt) and len({e["utt"] for e in q.get("evidence", [])}) < 2:
            ver["short_circuited_at"] = "S2_transcript_ablation"
            dec = decide_v3(q, pre, ver, transcript_ablation_required=True)
            return pre, ver, dec, errs

    # S3: Student-condition blind video (1x)
    try:
        sb = call_student_blind(q)
        ver["student_blind"] = sb
    except Exception as e:
        errs.append({"stage": "S3_student_blind", "kind": getattr(e, "kind", type(e).__name__), "error": str(e)[:300]})
        dec = decide_v3(q, pre, ver, incomplete_error=True, transcript_ablation_required=run_transcript_ablation)
        return pre, ver, dec, errs

    if (
        sb.get("anchor") != "unique"
        or sb.get("answer") != q["answer"]
        or bool(sb.get("other_defensible_options"))
        or not sb.get("answerable_from_video", False)
    ):
        # Short-circuit before S4 Audit (saves $0.0120/item)!
        ver["short_circuited_at"] = "S3_student_blind"
        dec = decide_v3(q, pre, ver, transcript_ablation_required=run_transcript_ablation)
        return pre, ver, dec, errs

    # S4: Aligned Evidence Audit + Demo Audit (1x)
    try:
        au = call_audit(q)
        ver["audit"] = au
    except Exception as e:
        errs.append({"stage": "S4_audit", "kind": getattr(e, "kind", type(e).__name__), "error": str(e)[:300]})
        dec = decide_v3(q, pre, ver, incomplete_error=True, transcript_ablation_required=run_transcript_ablation)
        return pre, ver, dec, errs

    dec = decide_v3(q, pre, ver, transcript_ablation_required=run_transcript_ablation)
    return pre, ver, dec, errs


def process_item_with_single_rewrite(
    q_initial: dict[str, Any],
    *,
    speaker_names: set[str],
    existing_same_dialogue_sigs: list[set[str]] | None,
    call_qonly: Callable[[dict[str, Any], int], dict[str, Any]],
    call_transcript_ablation: Callable[[dict[str, Any], int], dict[str, Any]],
    call_student_blind: Callable[[dict[str, Any]], dict[str, Any]],
    call_audit: Callable[[dict[str, Any]], dict[str, Any]],
    call_rewrite: Callable[[dict[str, Any], str, str], dict[str, Any]],
    run_transcript_ablation: bool = False,
    cfg_verify: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run attempt 0 through cascade; if repairable, execute AT MOST `max_repairs` (1) rewrite
    and re-enter FULL cascade from S0. Returns list of attempt records."""
    vc = cfg_verify or {}
    max_repairs = int(vc.get("max_repairs", 1))
    prefixes = tuple(vc.get("repairable_prefixes", ("shortcut:", "locate:", "format:")))
    attempts: list[dict[str, Any]] = []
    cur_q = q_initial

    for attempt_idx in range(max_repairs + 1):
        how = "generated" if attempt_idx == 0 else "rewrite"
        pre, ver, dec, errs = run_cascaded_verification(
            cur_q,
            speaker_names=speaker_names,
            existing_same_dialogue_sigs=existing_same_dialogue_sigs,
            call_qonly=call_qonly,
            call_transcript_ablation=call_transcript_ablation,
            call_student_blind=call_student_blind,
            call_audit=call_audit,
            run_transcript_ablation=run_transcript_ablation,
            cfg_verify=vc,
        )
        rec = {
            "attempt": attempt_idx,
            "how": how,
            "q": cur_q,
            "precheck": pre,
            "verification": ver,
            "decision": dec,
            "errors": errs,
        }
        attempts.append(rec)

        # Stop if passed, incomplete_call, non-repairable, or rewrite budget exhausted
        if dec["tier"] != "rejected" or not is_repairable(dec, prefixes) or attempt_idx >= max_repairs:
            break

        mode, feedback = build_rewrite_feedback(dec, ver, pre)
        try:
            cur_q = call_rewrite(cur_q, mode, feedback)
        except Exception as e:
            attempts.append({
                "attempt": attempt_idx + 1,
                "how": "rewrite_failed",
                "q": cur_q,
                "precheck": {},
                "verification": {},
                "decision": {
                    "tier": "incomplete_call",
                    "qa_verified": False,
                    "demonstration_verified": False,
                    "eligible_for_rl": False,
                    "eligible_for_sft": False,
                    "qa_hard": ["verify:incomplete"],
                    "qa_review": [],
                    "demo_hard": [],
                },
                "errors": [{"stage": "rewrite", "kind": getattr(e, "kind", type(e).__name__), "error": str(e)[:300]}],
            })
            break

    return attempts


def summarize_attempts_stats(all_item_attempts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute accurate V3 statistics EXCLUDING `incomplete_call` from valid yield & repair rates."""
    final_tiers = Counter()
    decided_first_valid = 0
    decided_total = 0
    incomplete_items = 0
    repaired_decided = 0
    repair_succeeded = 0
    rl_eligible = 0
    sft_eligible = 0
    short_circuits = Counter()
    final_qa_hard = Counter()

    for iid, atts in all_item_attempts.items():
        if not atts:
            continue
        atts_sorted = sorted(atts, key=lambda x: x["attempt"])
        last = atts_sorted[-1]
        final_tiers[last["decision"]["tier"]] += 1

        if last["decision"]["tier"] == "incomplete_call":
            incomplete_items += 1
            continue

        # Decided attempts ONLY (excludes any prior transient incomplete_call rows)
        decided = [a for a in atts_sorted if a["decision"]["tier"] != "incomplete_call"]
        if not decided:
            incomplete_items += 1
            continue
        decided_total += 1
        if decided[0]["decision"]["qa_verified"]:
            decided_first_valid += 1
        if len(decided) > 1:
            repaired_decided += 1
            if decided[-1]["decision"]["qa_verified"]:
                repair_succeeded += 1
        if decided[-1]["decision"]["eligible_for_rl"]:
            rl_eligible += 1
        if decided[-1]["decision"]["eligible_for_sft"]:
            sft_eligible += 1
        for a in decided:
            sc = a["decision"].get("short_circuited_at")
            if sc:
                short_circuits[sc] += 1
        for h in decided[-1]["decision"].get("qa_hard") or []:
            final_qa_hard[h] += 1

    valid_total = final_tiers["valid_strict"] + final_tiers["valid_standard"]
    return {
        "total_items": len(all_item_attempts),
        "decided_items": decided_total,
        "incomplete_items": incomplete_items,
        "final_tiers": dict(final_tiers),
        "valid_total": valid_total,
        "valid_rate_over_decided": round(valid_total / max(1, decided_total), 4),
        "first_attempt_valid": decided_first_valid,
        "first_attempt_valid_rate": round(decided_first_valid / max(1, decided_total), 4),
        "repaired_decided_items": repaired_decided,
        "repair_succeeded": repair_succeeded,
        "repair_success_rate": round(repair_succeeded / max(1, repaired_decided), 4) if repaired_decided else 0.0,
        "eligible_for_rl": rl_eligible,
        "eligible_for_sft": sft_eligible,
        "short_circuits": dict(short_circuits),
        "final_qa_hard": dict(final_qa_hard),
    }

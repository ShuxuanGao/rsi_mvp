"""Production Candidate V3.1 Verification & On-Demand Evidence Repair Pipeline.

Integrates the mechanisms validated in Task 01-06 behind an explicit `gate_version: "v3.1"`
configuration switch while keeping V3 (`verify.py`) default behavior 100% unchanged:
1. S1 V3.1: Deterministic derangement option permutation + 4-class answerability + frozen 3-state gate.
2. Merged S3 + Video-Dependency Diagnosis (`student_blind_v31` with backward compatibility for `student_blind_v2`).
3. On-demand single-attempt Evidence Repair (modifies ONLY `evidence` & `evidence_demo` with strict
   frozen-field guard + field-level diff + mandatory independent S4/Demo re-verification).
4. Six-state final status machine (`REJECT`, `PENDING`, `MACHINE_ELIGIBLE`, `FINAL_ELIGIBLE`,
   `INCOMPLETE_CALL`, `PARSE_ERROR`) with strict human-review gate before production export.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from ..teacher import CallFailed, now
from .s1_v31 import (
    EXEC_ERROR_STATES,
    PermutationIntegrityError,
    apply_option_permutation,
    classify_call_failure,
    decide_s1_v31,
    generate_deranged_permutations,
    map_prediction_to_orig,
)
from .verify import _is_confident_hit, precheck_s0

V31_FINAL_STATUSES: frozenset[str] = frozenset({
    "REJECT",
    "PENDING",
    "MACHINE_ELIGIBLE",
    "FINAL_ELIGIBLE",
    "INCOMPLETE_CALL",
    "PARSE_ERROR",
})

FROZEN_REPAIR_FIELDS: tuple[str, ...] = (
    "question",
    "options",
    "answer",
    "primary_skill",
    "skills",
    "question_mechanism",
)


class FrozenFieldMutationError(RuntimeError):
    """Raised if Evidence Repair attempts to mutate any frozen QA field."""


def normalize_student_blind_v31(sb: dict[str, Any] | None) -> dict[str, Any] | None:
    """Adapt both `student_blind_v31` and legacy `student_blind_v2` payloads cleanly."""
    if sb is None:
        return None
    if "v31_fields_present" in sb:
        has_v31 = bool(sb["v31_fields_present"])
    else:
        has_v31 = (
            "missing_in_text_qo" in sb
            and "video_distinction_vs_strongest_distractor" in sb
            and "template_shortcut_risk" in sb
        )
    out = dict(sb)
    out["v31_fields_present"] = has_v31
    out.setdefault("missing_in_text_qo", [])
    out.setdefault("strongest_distractor", None)
    out.setdefault("video_distinction_vs_strongest_distractor", "")
    out.setdefault("template_shortcut_risk", "unknown")
    out.setdefault("template_shortcut_reason", "")
    return out


def diagnose_video_dependency_v31(
    s1_runs: list[dict[str, Any]],
    s1_decision: dict[str, Any],
    student_blind: dict[str, Any] | None,
    gold: str,
) -> dict[str, Any]:
    """Jointly diagnose video dependency from S1 Q-only results AND S3 blind video results.

    Never relies solely on full-video accuracy or video-model self-reported shortcut risk.
    """
    s1_state = s1_decision.get("s1_state")
    if s1_state == "REJECT":
        return {"status": "NOT_TESTED", "reason": "short_circuited_at_s1_reject", "v31_fields_present": False}
    if s1_state in EXEC_ERROR_STATES:
        return {"status": "INCOMPLETE", "reason": f"s1_exec_error:{s1_state}", "v31_fields_present": False}

    sb = normalize_student_blind_v31(student_blind)
    if sb is None or sb.get("exec_error") in EXEC_ERROR_STATES:
        return {"status": "INCOMPLETE", "reason": "student_blind_missing_or_failed", "v31_fields_present": False}

    v31_present = bool(sb["v31_fields_present"])

    # Standard S3 video-answerability & uniqueness check
    s3_ok = (
        sb.get("anchor") == "unique"
        and sb.get("answer") == gold
        and not sb.get("other_defensible_options")
        and bool(sb.get("answerable_from_video", False))
    )
    if not s3_ok:
        return {
            "status": "AMBIGUOUS",
            "reason": f"s3_failed(anchor={sb.get('anchor')},ans={sb.get('answer')},gold={gold},other={sb.get('other_defensible_options')})",
            "v31_fields_present": v31_present,
        }

    # Combine with S1 Q-only cross-permutation hits!
    # 2/2 Gold hits even under strict derangement OR high template risk -> SHORTCUT_RISK.
    s1_hits = sum(1 for r in s1_runs if not r.get("exec_error") and bool(r.get("correct")))
    tpl_risk = str(sb.get("template_shortcut_risk") or "unknown").lower()

    if s1_hits == 2 or tpl_risk == "high":
        return {
            "status": "SHORTCUT_RISK",
            "reason": f"s1_deranged_hits={s1_hits}/2;video_template_risk={tpl_risk}",
            "v31_fields_present": v31_present,
        }

    # UNCERTAIN from S1 CANNOT clear video dependency using legacy S3 lacking V3.1 diagnostic fields
    if s1_state == "UNCERTAIN" and not v31_present:
        return {
            "status": "INCOMPLETE",
            "reason": "s1_uncertain_requires_v31_video_dependency_fields",
            "v31_fields_present": False,
        }

    return {
        "status": "VIDEO_SUPPORTED",
        "reason": f"s3_unique_match;s1_deranged_hits={s1_hits}/2;video_template_risk={tpl_risk}",
        "v31_fields_present": v31_present,
    }


def is_evidence_repair_eligible_v31(
    s1_decision: dict[str, Any],
    vd_diagnosis: dict[str, Any],
    s4_audit: dict[str, Any] | None,
    s0_precheck: dict[str, Any],
    q: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether an item satisfies ALL strict preconditions for 1x on-demand Evidence Repair."""
    if s0_precheck.get("qa_hard"):
        return False, "s0_qa_hard_requires_question_or_option_change"
    if s1_decision.get("s1_state") not in ("CLEAR", "UNCERTAIN"):
        return False, f"s1_not_eligible:{s1_decision.get('s1_state')}"
    if vd_diagnosis.get("status") != "VIDEO_SUPPORTED":
        return False, f"video_dep_not_supported:{vd_diagnosis.get('status')}"
    if s4_audit is None:
        return False, "s4_audit_missing"

    # Core QA must already be sound (no question/option/gold change needed)
    if s4_audit.get("answer_unique") != "yes":
        return False, "answer_not_unique"
    if s4_audit.get("identity_consistent") != "yes":
        return False, "identity_ambiguous"
    if s4_audit.get("requires_gap_info") == "yes":
        return False, "requires_gap_info"
    if s4_audit.get("requires_show_knowledge") == "yes":
        return False, "requires_show_knowledge"
    if s4_audit.get("tests") in ("label_classification", "explicit_statement", "other"):
        return False, f"non_repairable_tom_type:{s4_audit.get('tests')}"
    if s4_audit.get("tests") == "single_utterance_inference" and q.get("question_mechanism") == "partial_evidence":
        return False, "partial_evidence_single_utterance"

    decl = q.get("primary_skill")
    judged_primary = s4_audit.get("atoms_primary_judged")
    judged_set = set(s4_audit.get("atoms_skills_judged") or [])
    atoms_ok = (
        s4_audit.get("skill_match") == "yes"
        or decl == judged_primary
        or (decl in judged_set)
        or (decl == "unmapped" and judged_primary == "unmapped")
    )
    if not atoms_ok:
        return False, "atoms_skill_mismatch"

    has_bad_claim = any(c.get("verdict") in ("unsupported", "contradicted") for c in s4_audit.get("claims", []))
    da = s4_audit.get("demo_audit") or {}
    has_bad_demo = bool(s0_precheck.get("demo_hard")) or any(
        da.get(k) != "yes" for k in ("faithful_to_video", "supports_answer", "no_hallucinated_cue", "concise_and_clean")
    )
    if not has_bad_claim and not has_bad_demo:
        return False, "already_clean_no_repair_needed"

    return True, "eligible_evidence_or_demo_defect_only"


def apply_evidence_repair_v31(
    q_orig: dict[str, Any],
    repair_payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply repair strictly to `evidence` and `evidence_demo`, asserting frozen fields are untouched."""
    forbidden_keys = set(repair_payload.keys()) & set(FROZEN_REPAIR_FIELDS)
    if forbidden_keys:
        raise FrozenFieldMutationError(f"Repair payload attempted to touch frozen fields: {sorted(forbidden_keys)}")

    repaired = copy.deepcopy(q_orig)
    repaired["evidence"] = copy.deepcopy(repair_payload["evidence"])
    repaired["evidence_demo"] = str(repair_payload["evidence_demo"])

    # Post-condition assertion on every frozen field
    for f in FROZEN_REPAIR_FIELDS:
        if repaired.get(f) != q_orig.get(f):
            raise FrozenFieldMutationError(f"Frozen field {f!r} mutated during Evidence Repair")

    # Compute field-level diff
    orig_map = {e["id"]: e for e in q_orig.get("evidence", [])}
    rep_map = {e["id"]: e for e in repaired.get("evidence", [])}
    claim_diffs: list[dict[str, Any]] = []
    for cid in sorted(set(orig_map) | set(rep_map)):
        o = orig_map.get(cid)
        n = rep_map.get(cid)
        if o == n:
            claim_diffs.append({"claim_id": cid, "action": "unchanged"})
        elif o is None:
            claim_diffs.append({"claim_id": cid, "action": "added", "after": n})
        elif n is None:
            claim_diffs.append({"claim_id": cid, "action": "removed", "before": o})
        else:
            changed = {k: {"before": o.get(k), "after": n.get(k)} for k in sorted(set(o) | set(n)) if o.get(k) != n.get(k)}
            claim_diffs.append({"claim_id": cid, "action": "modified", "fields": changed})

    demo_changed = q_orig.get("evidence_demo") != repaired.get("evidence_demo")
    diff = {
        "frozen_fields_verified_identical": list(FROZEN_REPAIR_FIELDS),
        "evidence_diffs": claim_diffs,
        "evidence_demo_changed": demo_changed,
        "evidence_demo_diff": (
            {"before": q_orig.get("evidence_demo"), "after": repaired.get("evidence_demo")} if demo_changed else None
        ),
        "repair_rationale": repair_payload.get("repair_rationale", ""),
    }
    return repaired, diff


def build_s4_repair_feedback(s4_audit: dict[str, Any], s0_precheck: dict[str, Any]) -> str:
    lines: list[str] = []
    for c in s4_audit.get("claims", []):
        if c.get("verdict") in ("unsupported", "contradicted"):
            lines.append(f"- Claim {c['id']} ({c['verdict']}): {c.get('note', '')}")
    da = s4_audit.get("demo_audit") or {}
    for issue in da.get("issues") or []:
        lines.append(f"- Demo issue: {issue}")
    for dh in s0_precheck.get("demo_hard") or []:
        lines.append(f"- Deterministic demo check failed: {dh}")
    return "\n".join(lines) or "- Repair flagged evidence/demo issues strictly against clip frames."


def _extract_s4_hard_and_review(q: dict[str, Any], au: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    qa_hard: list[str] = []
    qa_review: list[str] = []
    demo_hard: list[str] = []

    if any(c.get("verdict") in ("unsupported", "contradicted") for c in au.get("claims", [])):
        qa_hard.append("evidence:claim_unsupported")
    if any(c.get("verdict") == "cannot_see" for c in au.get("claims", [])):
        qa_review.append("evidence:claim_cannot_see")
    if au.get("identity_consistent") == "no":
        qa_hard.append("format:identity_ambiguous")
    if au.get("answer_unique") == "no":
        qa_hard.append("correctness:answer_not_unique")
    if au.get("requires_gap_info") == "yes":
        qa_hard.append("gap:audit")
    if au.get("requires_show_knowledge") == "yes":
        qa_hard.append("outside_knowledge:show")

    tests = au.get("tests")
    if tests in ("label_classification", "explicit_statement", "other"):
        qa_hard.append(f"tom:{tests}")
    elif tests == "action_or_event_recall" and q.get("primary_skill") != "unmapped":
        qa_review.append("tom:action_or_event_recall")
    elif tests == "single_utterance_inference" and q.get("question_mechanism") == "partial_evidence":
        qa_hard.append("mechanism:partial_evidence_single_utterance")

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
        qa_hard.append("atoms:skill_mismatch")

    bad_roles = [d for d in au.get("distractor_checks", []) if d.get("role_holds") != "yes"]
    if bad_roles:
        qa_review.append("distractor:role_does_not_hold")

    da = au.get("demo_audit") or {}
    if da.get("faithful_to_video") != "yes":
        demo_hard.append("demo:unfaithful_to_video")
    if da.get("supports_answer") != "yes":
        demo_hard.append("demo:does_not_support_answer")
    if da.get("no_hallucinated_cue") != "yes":
        demo_hard.append("demo:hallucinated_cue")
    if da.get("concise_and_clean") != "yes":
        demo_hard.append("demo:not_concise_or_clean")

    return sorted(set(qa_hard)), sorted(set(qa_review)), sorted(set(demo_hard))


def decide_v31(
    q: dict[str, Any],
    pre: dict[str, Any],
    ver: dict[str, Any],
    *,
    exec_error: str | None = None,
    transcript_ablation_required: bool = False,
    human_review_status: str = "pending",
    block_on_distractor_role_conflict: bool = True,
) -> dict[str, Any]:
    """Six-state V3.1 admission decision: REJECT / PENDING / MACHINE_ELIGIBLE / FINAL_ELIGIBLE / INCOMPLETE_CALL / PARSE_ERROR."""
    qa_hard = set(pre.get("qa_hard") or [])
    qa_review = set(pre.get("qa_review") or [])
    demo_hard = set(pre.get("demo_hard") or [])
    pending_reasons: list[str] = []

    if exec_error in ("INCOMPLETE_CALL", "PARSE_ERROR", "INTERNAL_ERROR"):
        status = "PARSE_ERROR" if exec_error == "PARSE_ERROR" else "INCOMPLETE_CALL"
        return {
            "gate_version": "v3.1",
            "final_status": status,
            "s1_state": ver.get("s1_decision", {}).get("s1_state", status),
            "video_dependency_status": ver.get("video_dependency", {}).get("status", "INCOMPLETE"),
            "qa_verified": False,
            "demonstration_verified": False,
            "eligible_for_rl": False,
            "eligible_for_sft": False,
            "eligible_for_final_export": False,
            "human_review_status": human_review_status,
            "qa_hard": sorted(qa_hard | {"verify:incomplete"}),
            "qa_review": sorted(qa_review),
            "demo_hard": sorted(demo_hard),
            "pending_reasons": [],
            "short_circuited_at": ver.get("short_circuited_at"),
            "modality_verified": "unknown",
            "reassigned_from_t3b": False,
        }

    # S0 hard fail -> REJECT
    if qa_hard:
        return {
            "gate_version": "v3.1",
            "final_status": "REJECT",
            "s1_state": "NOT_TESTED",
            "video_dependency_status": "NOT_TESTED",
            "qa_verified": False,
            "demonstration_verified": False,
            "eligible_for_rl": False,
            "eligible_for_sft": False,
            "eligible_for_final_export": False,
            "human_review_status": human_review_status,
            "qa_hard": sorted(qa_hard),
            "qa_review": sorted(qa_review),
            "demo_hard": sorted(demo_hard),
            "pending_reasons": [],
            "short_circuited_at": ver.get("short_circuited_at") or "S0_precheck",
            "modality_verified": "not_tested",
            "reassigned_from_t3b": False,
        }

    # S1 V3.1
    s1_runs = ver.get("text_qonly_v31") or []
    s1_dec = ver.get("s1_decision") or decide_s1_v31(s1_runs)
    s1_state = s1_dec["s1_state"]
    qa_hard.update(s1_dec.get("qa_hard") or [])
    qa_review.update(s1_dec.get("qa_review") or [])

    if s1_state in ("INCOMPLETE_CALL", "PARSE_ERROR", "INTERNAL_ERROR"):
        status = "PARSE_ERROR" if s1_state == "PARSE_ERROR" else "INCOMPLETE_CALL"
        return {
            "gate_version": "v3.1",
            "final_status": status,
            "s1_state": s1_state,
            "video_dependency_status": "INCOMPLETE",
            "qa_verified": False,
            "demonstration_verified": False,
            "eligible_for_rl": False,
            "eligible_for_sft": False,
            "eligible_for_final_export": False,
            "human_review_status": human_review_status,
            "qa_hard": sorted(qa_hard),
            "qa_review": sorted(qa_review),
            "demo_hard": sorted(demo_hard),
            "pending_reasons": [],
            "short_circuited_at": "S1_qonly_v31",
            "modality_verified": "unknown",
            "reassigned_from_t3b": False,
        }

    if s1_state == "REJECT":
        return {
            "gate_version": "v3.1",
            "final_status": "REJECT",
            "s1_state": s1_state,
            "video_dependency_status": "NOT_TESTED",
            "qa_verified": False,
            "demonstration_verified": False,
            "eligible_for_rl": False,
            "eligible_for_sft": False,
            "eligible_for_final_export": False,
            "human_review_status": human_review_status,
            "qa_hard": sorted(qa_hard),
            "qa_review": sorted(qa_review),
            "demo_hard": sorted(demo_hard),
            "pending_reasons": [],
            "short_circuited_at": "S1_qonly_v31",
            "modality_verified": "not_tested",
            "reassigned_from_t3b": False,
        }

    # S2 Selective Transcript Ablation (unchanged from V3)
    tt = ver.get("text_transcript") or []
    reassigned_from_t3b = False
    modality_verified = "not_tested"
    if len(tt) == 2:
        t_suff = all(_is_confident_hit(r) for r in tt)
        modality_verified = "transcript_sufficient" if t_suff else "transcript_insufficient"
        if q.get("is_t3b_probe") and t_suff:
            ev_utts = {e["utt"] for e in q.get("evidence", [])}
            if len(ev_utts) >= 2:
                reassigned_from_t3b = True
                qa_review.add("t3b:reassigned_to_t3a_contextual")
            else:
                qa_hard.add("t3b:transcript_suffices_single_turn")
    elif transcript_ablation_required:
        pending_reasons.append("verify:transcript_ablation_missing")

    # S3 + Merged Video Dependency Diagnosis
    sb = ver.get("student_blind")
    vd = ver.get("video_dependency") or diagnose_video_dependency_v31(s1_runs, s1_dec, sb, q["answer"])
    vd_status = vd["status"]

    if vd_status == "AMBIGUOUS":
        qa_hard.add("correctness:video_dependency_ambiguous")
    elif vd_status == "SHORTCUT_RISK":
        pending_reasons.append(f"video_dep:shortcut_risk({vd.get('reason', '')})")
    elif vd_status == "INCOMPLETE":
        pending_reasons.append(f"video_dep:incomplete({vd.get('reason', '')})")

    # S4 Audit (uses post-repair audit if repair ran, otherwise initial audit)
    au = ver.get("audit_reverified") if ver.get("audit_reverified") is not None else ver.get("audit")
    if au is not None:
        s4_hard, s4_rev, s4_demo = _extract_s4_hard_and_review(q, au)
        qa_hard.update(s4_hard)
        qa_review.update(s4_rev)
        demo_hard.update(s4_demo)
        if block_on_distractor_role_conflict and "distractor:role_does_not_hold" in s4_rev:
            pending_reasons.append("conflict:distractor_role_does_not_hold")
    elif not qa_hard and vd_status == "VIDEO_SUPPORTED":
        pending_reasons.append("verify:s4_audit_missing")

    # Final 6-state resolution
    if qa_hard:
        final_status = "REJECT"
    elif pending_reasons:
        final_status = "PENDING"
    elif demo_hard:
        # Demo failure without QA hard failure stays REJECT/PENDING for SFT; keep RL/SFT decoupled cleanly
        # In V3.1 strict candidate audit, unfixed demo failure blocks SFT while QA remains valid only if no qa_hard
        final_status = "MACHINE_ELIGIBLE" if human_review_status != "approved" else "FINAL_ELIGIBLE"
    else:
        final_status = "FINAL_ELIGIBLE" if human_review_status == "approved" else "MACHINE_ELIGIBLE"

    qa_verified = final_status in ("MACHINE_ELIGIBLE", "FINAL_ELIGIBLE")
    demo_verified = qa_verified and (not demo_hard)
    # CRITICAL: Unreviewed MACHINE_ELIGIBLE MUST NEVER auto-enter final production export!
    eligible_for_final_export = final_status == "FINAL_ELIGIBLE"

    return {
        "gate_version": "v3.1",
        "final_status": final_status,
        "s1_state": s1_state,
        "video_dependency_status": vd_status,
        "qa_verified": qa_verified,
        "demonstration_verified": demo_verified,
        "eligible_for_rl": qa_verified,
        "eligible_for_sft": demo_verified,
        "eligible_for_final_export": eligible_for_final_export,
        "human_review_status": human_review_status,
        "qa_hard": sorted(qa_hard),
        "qa_review": sorted(qa_review),
        "demo_hard": sorted(demo_hard),
        "pending_reasons": sorted(set(pending_reasons)),
        "short_circuited_at": ver.get("short_circuited_at"),
        "modality_verified": modality_verified,
        "reassigned_from_t3b": reassigned_from_t3b,
    }


def run_v31_verification(
    q_initial: dict[str, Any],
    *,
    qa_id: str,
    speaker_names: set[str],
    existing_same_dialogue_sigs: list[set[str]] | None,
    call_qonly_v31: Callable[[dict[str, Any], dict[str, Any], int], dict[str, Any]],
    call_transcript_ablation: Callable[[dict[str, Any], int], dict[str, Any]],
    call_student_blind_v31: Callable[[dict[str, Any]], dict[str, Any]],
    call_audit: Callable[[dict[str, Any]], dict[str, Any]],
    call_evidence_repair: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    run_transcript_ablation: bool = False,
    cfg_verify: dict[str, Any] | None = None,
    base_seed: int = 20261208,
    human_review_status: str = "pending",
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full V3.1 cascade with deranged S1, merged S3+VD, and on-demand 1x Evidence Repair.

    Supports stage-level checkpoint/resume via `checkpoint_path`.
    """
    vc = cfg_verify or {}
    ckpt: dict[str, Any] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    def _flush_ckpt(payload: dict[str, Any]) -> None:
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cur_q = copy.deepcopy(ckpt.get("q_current") or q_initial)
    ver: dict[str, Any] = copy.deepcopy(ckpt.get("verification") or {"short_circuited_at": None})
    errs: list[dict[str, Any]] = list(ckpt.get("errors") or [])

    pre = precheck_s0(
        cur_q,
        speaker_names,
        existing_same_dialogue_sigs,
        length_ratio_max=float(vc.get("option_length_ratio_max", 1.4)),
        paraphrase_jaccard_max=float(vc.get("paraphrase_jaccard_max", 0.70)),
        intra_dedup_max=float(vc.get("intra_dialogue_dedup_jaccard_max", 0.45)),
        demo_max_words=int(vc.get("demo_max_words", 80)),
    )
    if pre["qa_hard"]:
        ver["short_circuited_at"] = "S0_precheck"
        dec = decide_v31(cur_q, pre, ver, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
        out = {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs, "decision": dec})
        return out

    # S1 V3.1: 2x deterministic derangement permutation
    if "text_qonly_v31" not in ver:
        try:
            item_seed, perms = generate_deranged_permutations(base_seed, qa_id, n_runs=2, attempt_idx=0)
            s1_runs: list[dict[str, Any]] = []
            for r_idx in range(2):
                bundle = apply_option_permutation(cur_q, perms[r_idx])
                raw = call_qonly_v31(cur_q, bundle, r_idx)
                mapped_orig, corr = map_prediction_to_orig(cur_q, bundle, raw["best_guess"])
                raw_elim = raw.get("eliminated_options") or []
                mapped_elim = [bundle["shown_to_orig"][x] for x in raw_elim]
                s1_runs.append({
                    "run_idx": r_idx,
                    "item_seed": item_seed,
                    "shown_to_orig": bundle["shown_to_orig"],
                    "gold_orig": bundle["gold_orig"],
                    "gold_shown": bundle["gold_shown"],
                    "raw_answer_shown": raw["best_guess"],
                    "mapped_answer_orig": mapped_orig,
                    "correct": corr,
                    "answerability": raw["answerability"],
                    "mapped_eliminated_orig": mapped_elim,
                    "reason": raw.get("reason", ""),
                    "exec_error": None,
                })
            ver["text_qonly_v31"] = s1_runs
            ver["s1_decision"] = decide_s1_v31(s1_runs)
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs})
        except PermutationIntegrityError as e:
            errs.append({"stage": "S1_qonly_v31", "kind": "INTERNAL_ERROR", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INTERNAL_ERROR", human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except CallFailed as e:
            ek = classify_call_failure(e)
            errs.append({"stage": "S1_qonly_v31", "kind": ek, "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error=ek, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except Exception as e:
            errs.append({"stage": "S1_qonly_v31", "kind": "INCOMPLETE_CALL", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INCOMPLETE_CALL", human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    s1_dec = ver["s1_decision"]
    if s1_dec["short_circuit"]:
        ver["short_circuited_at"] = "S1_qonly_v31"
        dec = decide_v31(cur_q, pre, ver, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
        _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs, "decision": dec})
        return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    # S2 Selective Transcript Ablation
    if run_transcript_ablation and "text_transcript" not in ver:
        try:
            ver["text_transcript"] = [call_transcript_ablation(cur_q, i) for i in range(int(vc.get("transcript_ablation_runs", 2)))]
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs})
        except CallFailed as e:
            ek = classify_call_failure(e)
            errs.append({"stage": "S2_transcript", "kind": ek, "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error=ek, transcript_ablation_required=True, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except Exception as e:
            errs.append({"stage": "S2_transcript", "kind": "INCOMPLETE_CALL", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INCOMPLETE_CALL", transcript_ablation_required=True, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

        tt = ver["text_transcript"]
        if cur_q.get("is_t3b_probe") and all(_is_confident_hit(r) for r in tt) and len({e["utt"] for e in cur_q.get("evidence", [])}) < 2:
            ver["short_circuited_at"] = "S2_transcript_ablation"
            dec = decide_v31(cur_q, pre, ver, transcript_ablation_required=True, human_review_status=human_review_status)
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs, "decision": dec})
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    # S3 + Merged Video Dependency Diagnosis
    if "student_blind" not in ver:
        try:
            ver["student_blind"] = normalize_student_blind_v31(call_student_blind_v31(cur_q))
            ver["video_dependency"] = diagnose_video_dependency_v31(ver["text_qonly_v31"], s1_dec, ver["student_blind"], cur_q["answer"])
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs})
        except CallFailed as e:
            ek = classify_call_failure(e)
            errs.append({"stage": "S3_student_blind_v31", "kind": ek, "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error=ek, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except Exception as e:
            errs.append({"stage": "S3_student_blind_v31", "kind": "INCOMPLETE_CALL", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INCOMPLETE_CALL", transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    vd = ver["video_dependency"]
    # Short-circuit before S4 & Evidence Repair if AMBIGUOUS, SHORTCUT_RISK, or INCOMPLETE!
    if vd["status"] != "VIDEO_SUPPORTED":
        ver["short_circuited_at"] = f"S3_video_dependency:{vd['status']}"
        dec = decide_v31(cur_q, pre, ver, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
        _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs, "decision": dec})
        return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    # S4 Aligned Evidence & Demo Audit
    if "audit" not in ver:
        try:
            ver["audit"] = call_audit(cur_q)
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs})
        except CallFailed as e:
            ek = classify_call_failure(e)
            errs.append({"stage": "S4_audit", "kind": ek, "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error=ek, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except Exception as e:
            errs.append({"stage": "S4_audit", "kind": "INCOMPLETE_CALL", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INCOMPLETE_CALL", transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    # On-demand 1x Evidence Repair (ONLY if VIDEO_SUPPORTED + repairable S4/Demo defect + caller provided)
    enable_repair = bool(vc.get("enable_evidence_repair", True))
    can_repair, repair_reason = is_evidence_repair_eligible_v31(s1_dec, vd, ver["audit"], pre, cur_q)
    ver["evidence_repair_eligibility"] = {"eligible": can_repair, "reason": repair_reason}

    if enable_repair and can_repair and call_evidence_repair is not None and "evidence_repair" not in ver:
        feedback = build_s4_repair_feedback(ver["audit"], pre)
        try:
            repair_resp = call_evidence_repair(cur_q, feedback)
            repaired_q, diff = apply_evidence_repair_v31(cur_q, repair_resp)
            ver["evidence_repair"] = {
                "executed": True,
                "timestamp": now(),
                "original_evidence": copy.deepcopy(cur_q.get("evidence")),
                "original_evidence_demo": cur_q.get("evidence_demo"),
                "repaired_evidence": copy.deepcopy(repaired_q.get("evidence")),
                "repaired_evidence_demo": repaired_q.get("evidence_demo"),
                "raw_response": repair_resp,
                "diff": diff,
            }
            cur_q = repaired_q
            # Re-run S0 on repaired evidence/demo
            pre = precheck_s0(
                cur_q,
                speaker_names,
                existing_same_dialogue_sigs,
                length_ratio_max=float(vc.get("option_length_ratio_max", 1.4)),
                paraphrase_jaccard_max=float(vc.get("paraphrase_jaccard_max", 0.70)),
                intra_dedup_max=float(vc.get("intra_dialogue_dedup_jaccard_max", 0.45)),
                demo_max_words=int(vc.get("demo_max_words", 80)),
            )
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs})
        except FrozenFieldMutationError as e:
            errs.append({"stage": "S4_evidence_repair", "kind": "INTERNAL_ERROR", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INTERNAL_ERROR", transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except CallFailed as e:
            ek = classify_call_failure(e)
            errs.append({"stage": "S4_evidence_repair", "kind": ek, "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error=ek, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except Exception as e:
            errs.append({"stage": "S4_evidence_repair", "kind": "INCOMPLETE_CALL", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INCOMPLETE_CALL", transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    # Mandatory independent S4/Demo re-verification after Evidence Repair (at most 1x, no loop)
    if ver.get("evidence_repair", {}).get("executed") and "audit_reverified" not in ver:
        try:
            ver["audit_reverified"] = call_audit(cur_q)
            _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs})
        except CallFailed as e:
            ek = classify_call_failure(e)
            errs.append({"stage": "S4_reverify", "kind": ek, "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error=ek, transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}
        except Exception as e:
            errs.append({"stage": "S4_reverify", "kind": "INCOMPLETE_CALL", "error": str(e)[:300]})
            dec = decide_v31(cur_q, pre, ver, exec_error="INCOMPLETE_CALL", transcript_ablation_required=run_transcript_ablation, human_review_status=human_review_status)
            return {"qa_id": qa_id, "q_original": q_initial, "q_final": cur_q, "precheck": pre, "verification": ver, "decision": dec, "errors": errs}

    dec = decide_v31(
        cur_q,
        pre,
        ver,
        transcript_ablation_required=run_transcript_ablation,
        human_review_status=human_review_status,
        block_on_distractor_role_conflict=bool(vc.get("block_on_distractor_role_conflict", True)),
    )
    _flush_ckpt({"q_current": cur_q, "verification": ver, "errors": errs, "decision": dec})
    return {
        "qa_id": qa_id,
        "q_original": q_initial,
        "q_final": cur_q,
        "precheck": pre,
        "verification": ver,
        "decision": dec,
        "errors": errs,
    }


def filter_final_production_exports_v31(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strictly allow ONLY `FINAL_ELIGIBLE` (human-approved) items into final production export pools."""
    return [
        it for it in items
        if it.get("decision", {}).get("final_status") == "FINAL_ELIGIBLE"
        and it.get("decision", {}).get("eligible_for_final_export") is True
        and it.get("decision", {}).get("human_review_status") == "approved"
    ]

"""Phase 0B (D3): Structured Evidence Gate — Scene Card -> QuestionOpportunity[].

IMPORTANT SCOPE BOUNDARY:
D3 Evidence Gate performs STRUCTURAL evidence-opportunity admission ONLY (checking card verdict,
verified fact counts, anchor disjointness, competing-interpretation exclusion, and gap safety).
It does NOT claim to deterministically prove semantic correctness — semantic verification is
performed downstream by D5 Cascaded Verification (S1-S4) and human spot-checks.
"""
from __future__ import annotations

from typing import Any

from . import ALLOWED_PRIMARY_SKILLS, QUESTION_MECHANISMS

# Map legacy Evidence Card inferred_state.type -> ATOMS v1 skill
LEGACY_TO_ATOMS: dict[str, str] = {
    "emotion": "emotion",
    "belief": "belief",
    "knowledge": "knowledge",
    "intention": "intention",
    "social_goal": "intention",
}

MECHANISM_GUIDES: dict[str, str] = {
    "answer_alignment": (
        "Ask WHY a character speaks/acts or what motive drives them; include >=2 `true_fact_wrong_reason` "
        "distractors built from verified `in_scene_facts` that happen in the scene but do NOT answer the question."
    ),
    "entity_swap": (
        "Ask about a specific character's state/action/knowledge; include >=1 `wrong_person` distractor "
        "that is genuinely true of a DIFFERENT character in the same scene."
    ),
    "temporal_swap": (
        "Ask about a character's state at a specific moment; include >=1 `wrong_time` distractor "
        "that is genuinely true at an EARLIER or LATER moment in the same scene."
    ),
    "causal_swap": (
        "Ask what caused or triggered a remark/reaction; include >=1 `wrong_cause` distractor "
        "citing a real verified scene event that did NOT cause it."
    ),
    "mental_state_swap": (
        "Ask about an underlying emotion, belief, desire, or nonliteral intent; all 4 options MUST be "
        "mental states of identical depth and specificity (`wrong_mind` / `transcript_reading`), ruled out by observations."
    ),
    "partial_evidence": (
        "Require combining >=2 distinct turns; include >=1 `partial_evidence_trap` distractor that "
        "is plausible from one isolated turn alone but refuted when combined with the second turn."
    ),
    "minimal_contrastive_pair": (
        "Write a linked pair of questions (`pair_id` shared) on two contrasting moments/speakers in the "
        "same scene with parallel stem frames and symmetrically overlapping option sets so text-only guessing fails."
    ),
}


def _anchor_overlap(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def _choose_mechanism(skill: str, *, is_t3b: bool, n_speakers: int, n_dep_holds: int, n_verified_facts: int) -> str:
    if is_t3b or skill == "nonliteral_communication":
        return "mental_state_swap"
    if skill == "emotion":
        return "mental_state_swap" if n_verified_facts < 4 else "causal_swap"
    if skill in ("belief", "knowledge", "percept"):
        if n_speakers >= 3:
            return "entity_swap"
        return "partial_evidence" if n_dep_holds >= 2 else "mental_state_swap"
    if skill == "desire":
        return "mental_state_swap"
    if skill == "unmapped":
        return "partial_evidence" if n_dep_holds >= 2 else "temporal_swap"
    # intention
    return "answer_alignment" if n_verified_facts >= 3 else "temporal_swap"


def _is_generic_person(person: str) -> bool:
    p = (person or "").strip().lower()
    return not p or p in ("person", "someone", "speaker", "unknown")


def card_is_admissible(card: dict[str, Any], text_annot: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    """Fixes V2 tqa_v2.py:639 `and` bypass bug: BOTH usable verdict AND >=2 verified facts required."""
    reasons: list[str] = []
    if card.get("scene_verdict") != "usable":
        reasons.append(f"card:verdict_{card.get('scene_verdict')}")
    verified_facts = [f for f in card.get("in_scene_facts", []) if f.get("verified")]
    if len(verified_facts) < 2:
        reasons.append("card:fewer_than_2_verified_facts")
    if text_annot and text_annot.get("flags", {}).get("show_knowledge_needed"):
        reasons.append("annot:show_knowledge_needed")
    return (len(reasons) == 0), reasons


def extract_opportunities(
    unit: dict[str, Any],
    card: dict[str, Any],
    text_annot: dict[str, Any] | None = None,
    *,
    target_skills: list[str] | None = None,
    allow_t3b_probe: bool = False,
    max_opportunities: int = 2,
) -> dict[str, Any]:
    """Convert a Scene-level Evidence Card into structurally admitted QuestionOpportunity objects."""
    ok, card_reasons = card_is_admissible(card, text_annot)
    if not ok:
        return {"admitted": [], "rejected_card_reasons": card_reasons, "rejected_opportunities": []}

    used_anchors: list[list[int]] = unit.get("used_anchor_utts") or []
    verified_facts = [f for f in card.get("in_scene_facts", []) if f.get("verified")]
    verified_fact_ids = [f["id"] for f in verified_facts]
    dep_holds = [d for d in card.get("dependency_check", []) if d.get("holds") == "yes"]
    entries_by_id = {e["id"]: e for e in card.get("entries", [])}
    cand_ids = set(card.get("candidate_points", []))
    open_by_utt = {
        x["utt"]: x for x in card.get("text_reading_check", []) if x.get("verdict") == "confirmed_open"
    }
    line_prior_ctx = {}
    laugh_only = False
    sarcasm_spelled: set[int] = set()
    if text_annot:
        for ln in text_annot.get("lines", []):
            line_prior_ctx[ln["utt"]] = bool(ln.get("needs_prior_context"))
        laugh_only = bool(text_annot.get("flags", {}).get("laugh_track_only_cue"))
        sarcasm_spelled = set(text_annot.get("flags", {}).get("sarcasm_spelled_out_at") or [])

    desired = [s for s in (target_skills or []) if s in ALLOWED_PRIMARY_SKILLS]
    candidates: list[dict[str, Any]] = []
    rejected_opps: list[dict[str, Any]] = []

    # 1. Extract from card entries (especially candidate_points)
    for e in card.get("entries", []):
        eid = e["id"]
        utt = int(e["utt"])
        fails: list[str] = []

        if e.get("confidence") not in ("high", "medium"):
            fails.append("opp:low_confidence")
        obs = e.get("observations") or []
        if len(obs) < 1:
            fails.append("opp:no_observations")
        if _is_generic_person(e.get("person", "")):
            fails.append("opp:ambiguous_person_anchor")
        if line_prior_ctx.get(utt, False):
            fails.append("opp:needs_prior_context")

        # Require plausible competing interpretation OR >=3 verified scene facts for grounded distractors
        comp = e.get("competing_interpretations") or []
        excluded_comp = [c for c in comp if (c.get("ruled_out_by") or "").strip().lower() not in ("", "not excluded")]
        if len(verified_facts) + len(excluded_comp) < 3:
            fails.append("opp:insufficient_distractor_material")

        # Link supporting turns from dependency_check
        linked_utts = {utt}
        for d in dep_holds:
            if d.get("from_utt") == utt or d.get("to_utt") == utt:
                linked_utts.add(int(d["from_utt"]))
                linked_utts.add(int(d["to_utt"]))
        anchor_utts = sorted(linked_utts)[:4]
        modalities = sorted({o.get("modality", "speech_content") for o in obs})
        if len(anchor_utts) < 2 and len(modalities) < 2:
            fails.append("opp:single_turn_single_modality")

        # Check disjointness against existing valid QAs on this dialogue
        if any(_anchor_overlap(anchor_utts, prev) >= 0.5 for prev in used_anchors):
            fails.append("opp:overlaps_existing_qa_anchor")

        if fails:
            rejected_opps.append({"source_id": eid, "utt": utt, "reasons": fails})
            continue

        # Determine ATOMS skill & whether eligible for T3b nonverbal probe
        open_info = open_by_utt.get(utt)
        is_t3b = bool(
            allow_t3b_probe
            and open_info is not None
            and open_info.get("kind") in ("nonverbal", "both")
            and not laugh_only
            and utt not in sarcasm_spelled
        )
        raw_state = (e.get("inferred_state") or {}).get("type", "intention")
        mapped_skill = "nonliteral_communication" if is_t3b else LEGACY_TO_ATOMS.get(raw_state, "intention")
        if desired and raw_state == "social_goal" and "desire" in desired:
            mapped_skill = "desire"
        if desired and desired[0] == "percept" and any(m in ("face", "gesture_body", "scene_context") for m in modalities):
            mapped_skill = "percept"

        mech = _choose_mechanism(
            mapped_skill,
            is_t3b=is_t3b,
            n_speakers=int(unit.get("n_speakers", 2)),
            n_dep_holds=len(dep_holds),
            n_verified_facts=len(verified_facts),
        )
        expected_mod = "audio_visual" if is_t3b else (
            "visual_needed" if any(m in ("face", "gesture_body") for m in modalities) else "dialogue_contextual"
        )
        priority = (
            (3.0 if is_t3b else 0.0)
            + (2.0 if eid in cand_ids else 0.0)
            + (2.0 if mapped_skill in desired else 0.0)
            + (1.0 if e.get("confidence") == "high" else 0.0)
            + 0.2 * min(len(anchor_utts), 3)
        )
        candidates.append({
            "opportunity_id": f"d{unit['dialogue_id']}:{eid}",
            "source_card_entry": eid,
            "anchor_utts": anchor_utts,
            "person_anchor": e["person"],
            "primary_skill": mapped_skill,
            "question_mechanism": mech,
            "is_t3b_probe": is_t3b,
            "expected_modality": expected_mod,
            "available_fact_ids": verified_fact_ids[:10],
            "n_excluded_competing": len(excluded_comp),
            "priority": round(priority, 2),
        })

    # 2. Optional fallback for `unmapped` cross-turn grounding when explicitly targeted
    if "unmapped" in desired and len(candidates) < max_opportunities:
        for idx, d in enumerate(dep_holds):
            utts = sorted({int(d["from_utt"]), int(d["to_utt"])})
            if len(utts) < 2 or any(_anchor_overlap(utts, prev) >= 0.5 for prev in used_anchors):
                continue
            if any(line_prior_ctx.get(u, False) for u in utts):
                continue
            candidates.append({
                "opportunity_id": f"d{unit['dialogue_id']}:dep{idx+1}",
                "source_card_entry": next(iter(entries_by_id), "f1"),
                "anchor_utts": utts,
                "person_anchor": "speakers across linked turns",
                "primary_skill": "unmapped",
                "question_mechanism": "partial_evidence",
                "is_t3b_probe": False,
                "expected_modality": "dialogue_contextual",
                "available_fact_ids": verified_fact_ids[:10],
                "n_excluded_competing": 0,
                "priority": 1.5,
            })
            break

    # Greedy disjoint selection up to max_opportunities (cap T3b probes to <=1 per dialogue)
    candidates.sort(key=lambda x: (-x["priority"], x["opportunity_id"]))
    admitted: list[dict[str, Any]] = []
    t3b_count = 0
    for c in candidates:
        if len(admitted) >= max_opportunities:
            break
        if any(_anchor_overlap(c["anchor_utts"], a["anchor_utts"]) >= 0.5 for a in admitted):
            rejected_opps.append({"source_id": c["opportunity_id"], "reasons": ["opp:duplicate_anchor_in_batch"]})
            continue
        if c["is_t3b_probe"] and t3b_count >= 1:
            c = {**c, "is_t3b_probe": False, "expected_modality": "dialogue_contextual"}
        if c["is_t3b_probe"]:
            t3b_count += 1
        slot_num = len(admitted) + 1
        assert c["question_mechanism"] in QUESTION_MECHANISMS
        admitted.append({"slot": slot_num, **c})

    return {
        "admitted": admitted,
        "rejected_card_reasons": [],
        "rejected_opportunities": rejected_opps,
    }

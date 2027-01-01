"""Phase 0B (D2): Fixed-Quota ATOMS v1 Capability-Aware Candidate Retrieval.

Batch 1 uses fixed soft ATOMS capability targets (independent of Track A autonomous RSI).
MIntRec2.0 native intent labels are used ONLY as offline candidate-video retrieval priors
and are NEVER copied as ATOMS Gold labels or exposed to Text Annotation / Generation prompts.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any

from . import ALLOWED_PRIMARY_SKILLS
from .registry import VideoRegistry

# Offline retrieval priors: MIntRec native intent -> candidate ATOMS signal affinity (NOT Gold!)
MINTREC_TO_ATOMS_PRIOR: dict[str, tuple[str, ...]] = {
    "Complain": ("emotion", "intention"),
    "Praise": ("emotion", "desire"),
    "Comfort": ("emotion", "intention"),
    "Care": ("emotion", "desire"),
    "Apologise": ("emotion", "intention"),
    "Taunt": ("nonliteral_communication", "emotion"),
    "Joke": ("nonliteral_communication",),
    "Flaunt": ("nonliteral_communication", "desire"),
    "Doubt": ("belief", "knowledge"),
    "Confirm": ("belief", "knowledge"),
    "Oppose": ("belief", "desire"),
    "Inform": ("knowledge", "belief"),
    "Explain": ("knowledge", "intention"),
    "Plan": ("intention", "desire"),
    "Arrange": ("intention",),
    "Prevent": ("intention", "desire"),
    "Advise": ("intention", "belief"),
    "Refuse": ("desire", "intention"),
    "Invite": ("desire", "intention"),
    "Ask for help": ("desire", "intention"),
    "Asking for opinions": ("belief", "desire"),
    "Warn": ("belief", "percept"),
    "Emphasize": ("intention", "emotion"),
    "Agree": ("belief",),
    "Acknowledge": ("knowledge", "percept"),
    "Criticize": ("emotion", "belief"),
}

# Mapping legacy card entry state_type -> ATOMS v1 candidate affinity
CARD_STATE_TO_ATOMS: dict[str, tuple[str, ...]] = {
    "emotion": ("emotion",),
    "belief": ("belief",),
    "knowledge": ("knowledge", "percept"),
    "intention": ("intention",),
    "social_goal": ("intention", "desire"),
}

# Retrieval partition priority (reuse existing paid assets first, then fresh coarse, then R1/R2 trial)
PARTITION_PRIORITY: dict[str, int] = {
    "P2_cached_card_zero_valid": 1,
    "P3a_annot_eligible": 2,
    "P4_batch03_recovered": 3,
    "P5_fresh_coarse": 4,
    "P1_round1_rl": 5,         # Train-only multi-QA headroom on existing cards
    "P7a_tier_r1": 6,
    "P7b_tier_r2_trial": 7,
}


def compute_skill_quotas(total_candidates: int, weights: dict[str, float]) -> dict[str, int]:
    """Convert soft ATOMS capability weights into deterministic integer targets."""
    if not weights:
        raise ValueError("capability_quotas.weights must not be empty")
    unknown = set(weights) - set(ALLOWED_PRIMARY_SKILLS)
    if unknown:
        raise ValueError(f"Unknown ATOMS skills in quota config: {sorted(unknown)}")
    total_w = sum(weights.values())
    norm = {k: v / total_w for k, v in weights.items()}
    quotas = {k: int(round(total_candidates * norm[k])) for k in ALLOWED_PRIMARY_SKILLS}
    while sum(quotas.values()) < total_candidates:
        best = max(ALLOWED_PRIMARY_SKILLS, key=lambda k: total_candidates * norm[k] - quotas[k])
        quotas[best] += 1
    while sum(quotas.values()) > total_candidates:
        worst = min(ALLOWED_PRIMARY_SKILLS, key=lambda k: total_candidates * norm[k] - quotas[k])
        if quotas[worst] > 0:
            quotas[worst] -= 1
    return quotas


def _unit_skill_affinity(unit: dict[str, Any], skill: str) -> float:
    """Deterministic score estimating whether a video unit has evidence potential for `skill`."""
    score = 0.0
    # 1. Existing card signals (highest precision, zero leakage)
    st = unit.get("card_state_types") or {}
    for legacy_t, cnt in st.items():
        if skill in CARD_STATE_TO_ATOMS.get(legacy_t, ()):
            score += 2.0 * min(cnt, 3)
    if skill == "nonliteral_communication" and unit.get("n_confirmed_open", 0) > 0:
        score += 4.0 * min(unit["n_confirmed_open"], 2)
    if skill == "percept" and unit.get("n_verified_facts", 0) >= 6:
        score += 2.0
    if skill == "unmapped" and unit.get("n_dep_holds", 0) >= 3:
        score += 3.0
    # 2. Offline MIntRec retrieval prior (strictly retrieval-only, never exposed downstream!)
    priors = unit.get("mintrec_intent_priors") or {}
    for intent, cnt in priors.items():
        if skill in MINTREC_TO_ATOMS_PRIOR.get(intent, ()):
            score += 0.75 * min(cnt, 3)
    # 3. Structural richness bonus (multi-speaker & multi-turn help belief/knowledge/entity_swap)
    if unit.get("n_speakers", 0) >= 3 and skill in ("belief", "knowledge", "percept", "unmapped"):
        score += 1.0
    return round(score, 3)


def plan_batch_retrieval(
    registry: VideoRegistry,
    cfg: dict[str, Any],
    *,
    max_dialogues: int,
    target_candidates: int,
    allowed_partitions: list[str] | None = None,
    allowed_splits: list[str] | None = None,
    t3b_probe_target: int = 0,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Select an ordered list of candidate units with target ATOMS skills and optional T3b probes."""
    splits = allowed_splits or ["train"]
    units = registry.query_units("reservation_status = 'available'")
    units = [
        u
        for u in units
        if u["split_lock"] in splits
        and (allowed_partitions is None or u["pool_partition"] in allowed_partitions)
        and u["n_existing_valid_qa"] < u["max_qa_capacity"]
    ]

    weights = cfg["capability_quotas"]["weights"]
    quotas = compute_skill_quotas(target_candidates, weights)
    remaining_quota = Counter(quotas)
    rng = random.Random(seed)

    # Sort by partition priority first, then tie-break deterministically
    units.sort(key=lambda u: (PARTITION_PRIORITY.get(u["pool_partition"], 99), u["dialogue_id"], u["unit_id"]))

    selected_plan: list[dict[str, Any]] = []
    used_units: set[str] = set()
    t3b_assigned = 0

    # Step 1: Reserve T3b probes from units with confirmed_open >= 1 (if requested, e.g., Pilot 15-20)
    if t3b_probe_target > 0:
        open_units = [u for u in units if u.get("n_confirmed_open", 0) >= 1]
        open_units.sort(
            key=lambda u: (
                PARTITION_PRIORITY.get(u["pool_partition"], 99),
                -u.get("n_confirmed_open", 0),
                u["dialogue_id"],
            )
        )
        for u in open_units:
            if t3b_assigned >= t3b_probe_target or len(selected_plan) >= max_dialogues:
                break
            primary = "nonliteral_communication" if remaining_quota["nonliteral_communication"] > 0 else "emotion"
            selected_plan.append({
                "unit_id": u["unit_id"],
                "dialogue_id": u["dialogue_id"],
                "pool_partition": u["pool_partition"],
                "split_lock": u["split_lock"],
                "target_skills": [primary, "emotion" if primary != "emotion" else "belief"],
                "is_t3b_probe": True,
                "max_q": min(2, u["max_qa_capacity"] - u["n_existing_valid_qa"]),
                "has_cached_annot": bool(u["text_annot_ref"]),
                "has_cached_card": bool(u["evidence_card_ref"]),
            })
            used_units.add(u["unit_id"])
            remaining_quota[primary] = max(0, remaining_quota[primary] - 1)
            t3b_assigned += 1

    # Step 2: Fill remaining slots greedily by highest-deficit ATOMS skill × unit affinity
    pool = [u for u in units if u["unit_id"] not in used_units]
    while len(selected_plan) < max_dialogues and pool:
        # Pick skill with largest remaining soft quota
        active_skills = [s for s in ALLOWED_PRIMARY_SKILLS if remaining_quota[s] > 0]
        if not active_skills:
            active_skills = list(ALLOWED_PRIMARY_SKILLS)
        top_skill = max(active_skills, key=lambda s: (remaining_quota[s], weights[s]))
        # Choose best available unit respecting partition priority tiers (tier penalty keeps cached cards first)
        best_idx = max(
            range(len(pool)),
            key=lambda i: (
                -PARTITION_PRIORITY.get(pool[i]["pool_partition"], 99) * 3.0
                + _unit_skill_affinity(pool[i], top_skill)
                + rng.uniform(0.0, 0.05)
            ),
        )
        u = pool.pop(best_idx)
        cap_left = min(2, u["max_qa_capacity"] - u["n_existing_valid_qa"])
        # Secondary skill for slot 2
        other_skills = [s for s in active_skills if s != top_skill] or [top_skill]
        second_skill = max(other_skills, key=lambda s: (_unit_skill_affinity(u, s), remaining_quota[s]))
        chosen_skills = [top_skill] if cap_left == 1 else [top_skill, second_skill]
        for s in chosen_skills:
            remaining_quota[s] = max(0, remaining_quota[s] - 1)
        selected_plan.append({
            "unit_id": u["unit_id"],
            "dialogue_id": u["dialogue_id"],
            "pool_partition": u["pool_partition"],
            "split_lock": u["split_lock"],
            "target_skills": chosen_skills,
            "is_t3b_probe": False,
            "max_q": cap_left,
            "has_cached_annot": bool(u["text_annot_ref"]),
            "has_cached_card": bool(u["evidence_card_ref"]),
        })

    return {
        "target_candidates": target_candidates,
        "soft_skill_quotas": quotas,
        "planned_dialogues": len(selected_plan),
        "planned_candidate_slots": sum(x["max_q"] for x in selected_plan),
        "planned_t3b_probes": t3b_assigned,
        "partition_breakdown": dict(Counter(x["pool_partition"] for x in selected_plan)),
        "planned_skill_slots": dict(Counter(s for x in selected_plan for s in x["target_skills"])),
        "cache_hits_expected": {
            "text_annot": sum(1 for x in selected_plan if x["has_cached_annot"]),
            "evidence_card": sum(1 for x in selected_plan if x["has_cached_card"]),
        },
        "items": selected_plan,
    }

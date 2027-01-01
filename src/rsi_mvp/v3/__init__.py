"""Track B (External Teacher-Driven Multimodal Post-Training) Pipeline V3 package.

Strictly isolated from Track A (D:\\omni_rsi autonomous RSI). Reuses frozen ATOMS v1
ontology read-only without modifying any Track A or V1/V2 files.
"""
from __future__ import annotations

import json
from pathlib import Path

TRACK_ID = "track_b_external_teacher"
V3_PROTOCOL = "tqa-v3"
EVIDENCE_CARD_VERSION = "tqa_card_v1"

# Official frozen ATOMS v1 categories (loaded read-only when available, with exact fallback)
ATOMS_V1_SKILLS = (
    "intention",
    "emotion",
    "desire",
    "belief",
    "knowledge",
    "percept",
    "nonliteral_communication",
)
ALLOWED_PRIMARY_SKILLS = ATOMS_V1_SKILLS + ("unmapped",)

# Unified V3 distractor role vocabulary (strictly shared by tqa_generate_v3, tqa_audit_v3, verify.py)
DISTRACTOR_ROLES = (
    "true_fact_wrong_reason",
    "wrong_person",
    "wrong_time",
    "wrong_cause",
    "wrong_mind",
    "transcript_reading",
    "partial_evidence_trap",
)
ALL_OPTION_ROLES = ("correct",) + DISTRACTOR_ROLES

# Seven V3 question construction mechanisms
QUESTION_MECHANISMS = (
    "answer_alignment",
    "entity_swap",
    "temporal_swap",
    "causal_swap",
    "mental_state_swap",
    "partial_evidence",
    "minimal_contrastive_pair",
)

# Mandatory protocol & lineage fields on every V3 exported record
REQUIRED_LINEAGE_FIELDS = (
    "track_id",
    "data_origin",
    "generator_model",
    "verifier_model",
    "checkpoint_lineage",
    "source_dataset",
    "source_split",
    "dialogue_id",
    "video_unit_id",
    "evidence_card_version",
    "qa_verified",
    "demonstration_verified",
    "eligible_for_sft",
    "eligible_for_rl",
    "leakage_check_status",
)


def load_atoms_ontology(path: str | Path) -> dict:
    """Read-only loader for the frozen ATOMS v1 ontology."""
    p = Path(path)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        ids = tuple(c["id"] for c in data.get("categories", []))
        if ids != ATOMS_V1_SKILLS:
            raise ValueError(f"Frozen ATOMS ontology mismatch: got {ids}, expected {ATOMS_V1_SKILLS}")
        return data
    return {
        "ontology_id": "atoms_v1",
        "categories": [{"id": s} for s in ATOMS_V1_SKILLS],
        "non_category_statuses": {"unmapped": "outside ATOMS seven categories"},
    }

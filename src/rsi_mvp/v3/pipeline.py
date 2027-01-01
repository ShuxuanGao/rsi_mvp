"""Phase 0B: Track B V3 Export Schema, Lineage Builder, Deduplication, and Student Pilot Interface.

Enforces:
- Mandatory 15 lineage & protocol fields (§4.1) on every exported record
- Independent `eligible_for_rl` and `eligible_for_sft` routing
- Balanced option shuffling (A/B/C/D) with deterministic seed
- Q-only rejected audit sampling export (for human false-reject inspection)
- Dual-mode (`direct` vs `evidence`) Student Pilot metric contract (NEVER mixes mode accuracy
  for a single GRPO group difficulty verdict; GPU execution strictly gated by `assert_gpu_allowed`)
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ..jsonio import write_json
from ..teacher import now
from . import EVIDENCE_CARD_VERSION, REQUIRED_LINEAGE_FIELDS, TRACK_ID, V3_PROTOCOL
from .config import assert_gpu_allowed, assert_not_track_a
from .verify import content_words, jaccard, opt_text


def build_exported_record(
    *,
    qa_id: str,
    unit: dict[str, Any],
    q: dict[str, Any],
    decision: dict[str, Any],
    cfg: dict[str, Any],
    target_answer_letter: str,
    rng: random.Random,
    run_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a Track B V3 exported record with all mandatory lineage fields + audit sidecar."""
    cor = next(o for o in q["options"] if o["label"] == q["answer"])
    dis = [o for o in q["options"] if o["label"] != q["answer"]]
    rng.shuffle(dis)
    order = dis[:]
    order.insert("ABCD".index(target_answer_letter), cor)
    opts = {l: o["text"] for l, o in zip("ABCD", order)}
    perm = {l: o["label"] for l, o in zip("ABCD", order)}

    tcfg = cfg["track"]
    model_name = cfg["teacher"]["model"]
    split_val = "val" if unit["split_lock"] == "val" else "rl_train"

    rec: dict[str, Any] = {
        "id": qa_id,
        "protocol": V3_PROTOCOL,
        "run_id": run_id,
        # Mandatory 15 Track B protocol & lineage fields (§4.1)
        "track_id": tcfg["track_id"],
        "data_origin": tcfg["data_origin"],
        "generator_model": model_name,
        "verifier_model": model_name,
        "checkpoint_lineage": tcfg["checkpoint_lineage_ref"],
        "source_dataset": unit["source_dataset"],
        "source_split": unit["source_split"],
        "dialogue_id": int(unit["dialogue_id"]),
        "video_unit_id": unit["unit_id"],
        "evidence_card_version": unit.get("evidence_card_version") or EVIDENCE_CARD_VERSION,
        "qa_verified": bool(decision["qa_verified"]),
        "demonstration_verified": bool(decision["demonstration_verified"]),
        "eligible_for_sft": bool(decision["eligible_for_sft"]),
        "eligible_for_rl": bool(decision["eligible_for_rl"]),
        "leakage_check_status": unit["leakage_check_status"],
        # Media & MC prompt
        "media": {
            "video": unit.get("rendered_video_path") or f"outputs/tqa_v3/videos/d{unit['dialogue_id']}.mp4",
            "duration_s": unit["clip_total_s"],
            "video_sha256": unit.get("video_sha256"),
        },
        "prompt": {"question": q["question"], "options": opts},
        "answer": target_answer_letter,
        "answer_text": cor["text"],
        # Only populate `demonstration` when demonstration_verified=True; RLVR QA still keeps full record!
        "demonstration": q.get("evidence_demo", "") if decision["demonstration_verified"] else "",
        "labels": {
            "primary_skill": q["primary_skill"],
            "skills": q.get("skills", []),
            "question_mechanism": q["question_mechanism"],
            "is_t3b_probe": bool(q.get("is_t3b_probe", False)),
            "reassigned_from_t3b": bool(decision.get("reassigned_from_t3b", False)),
            "modality_requirement": q.get("modality_requirement"),
            "modality_verified": decision.get("modality_verified"),
            "show": unit["show"],
            "pool_partition": unit["pool_partition"],
            "pair_id": q.get("pair_id"),
        },
        "split": split_val,
        "quality_tier": decision["tier"],
        "human_spot_check": "not_done",
        "training_eligible": False,  # Never auto-flipped; requires human spot-check + leakage pass
    }

    missing_fields = [k for k in REQUIRED_LINEAGE_FIELDS if k not in rec]
    if missing_fields:
        raise AssertionError(f"Missing required lineage fields: {missing_fields}")

    audit_sidecar = {
        "id": qa_id,
        "dialogue_id": int(unit["dialogue_id"]),
        "video_unit_id": unit["unit_id"],
        "option_permutation_new_to_internal": perm,
        "internal_question": q,
        "decision": decision,
        "exported_at": now(),
    }
    return rec, audit_sidecar


def export_v3_datasets(
    items: list[dict[str, Any]],
    out_dir: str | Path,
    cfg: dict[str, Any],
    *,
    run_id: str,
) -> dict[str, Any]:
    """Deduplicate, balance A/B/C/D, and export separate RLVR, SFT, Val, and Q-only audit files."""
    out = Path(out_dir)
    assert_not_track_a(cfg, out)
    (out / "audit").mkdir(parents=True, exist_ok=True)
    global_dedup = float(cfg["verification"]["global_dedup_jaccard_max"])
    rng = random.Random(int(cfg["export"]["seed"]))

    # Separate QA-verified items from Q-only rejected items (for human false-reject auditing!)
    verified_items = [x for x in items if x["decision"]["qa_verified"]]
    qonly_rejected = [
        x for x in items if "shortcut:question_options_only" in (x["decision"].get("qa_hard") or [])
    ]

    # Global deduplication
    kept: list[tuple[dict[str, Any], set[str]]] = []
    dups: list[dict[str, str]] = []
    for it in sorted(verified_items, key=lambda x: x["qa_id"]):
        q = it["q"]
        w = content_words(q["question"] + " " + opt_text(q, q["answer"]))
        hit = next((k for k in kept if jaccard(w, k[1]) > global_dedup), None)
        if hit is not None:
            dups.append({"qa_id": it["qa_id"], "dup_of": hit[0]["qa_id"]})
        else:
            kept.append((it, w))

    letters = list("ABCD") * (len(kept) // 4 + 1)
    rng.shuffle(letters)

    rl_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for idx, (it, _) in enumerate(kept):
        rec, sidecar = build_exported_record(
            qa_id=it["qa_id"],
            unit=it["unit"],
            q=it["q"],
            decision=it["decision"],
            cfg=cfg,
            target_answer_letter=letters[idx],
            rng=rng,
            run_id=run_id,
        )
        write_json(out / "audit" / f"{it['qa_id']}.json", sidecar)
        if rec["split"] == "val":
            if rec["quality_tier"] in cfg["export"]["val_allow_tiers"]:
                val_rows.append(rec)
        else:
            if rec["eligible_for_rl"]:
                rl_rows.append(rec)
            if rec["eligible_for_sft"]:
                sft_rows.append(rec)

    def _write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out / "rlvr_candidates.jsonl", rl_rows)
    _write_jsonl(out / "sft_candidates.jsonl", sft_rows)
    _write_jsonl(out / "val_candidates.jsonl", val_rows)

    # Sample Q-only rejected items for human audit of potential false rejections (§4.4)
    sample_rate = float(cfg["verification"].get("qonly_reject_audit_sample_rate", 0.20))
    rng_q = random.Random(int(cfg["export"]["seed"]) + 99)
    qonly_shuffled = list(qonly_rejected)
    rng_q.shuffle(qonly_shuffled)
    n_sample = min(len(qonly_shuffled), max(1, round(len(qonly_shuffled) * sample_rate))) if qonly_shuffled else 0
    qonly_sample_rows = [
        {
            "qa_id": x["qa_id"],
            "dialogue_id": x["unit"]["dialogue_id"],
            "video_unit_id": x["unit"]["unit_id"],
            "question": x["q"]["question"],
            "options": x["q"]["options"],
            "answer": x["q"]["answer"],
            "qonly_runs": x.get("verification", {}).get("text_qonly", []),
            "human_false_reject_verdict": "pending",
        }
        for x in qonly_shuffled[:n_sample]
    ]
    _write_jsonl(out / "qonly_rejected_audit_sample.jsonl", qonly_sample_rows)

    summary = {
        "time": now(),
        "run_id": run_id,
        "track_id": TRACK_ID,
        "n_verified_before_dedup": len(verified_items),
        "n_duplicates_removed": len(dups),
        "n_rlvr_candidates": len(rl_rows),
        "n_sft_candidates": len(sft_rows),
        "n_val_candidates": len(val_rows),
        "n_qonly_rejected_total": len(qonly_rejected),
        "n_qonly_rejected_audit_sample": len(qonly_sample_rows),
        "rlvr_answer_letters": dict(Counter(r["answer"] for r in rl_rows)),
        "rlvr_skills": dict(Counter(r["labels"]["primary_skill"] for r in rl_rows)),
        "sft_skills": dict(Counter(r["labels"]["primary_skill"] for r in sft_rows)),
    }
    write_json(out / "export_summary.json", summary)
    return summary


# ------------------------------------------------------------------ Student Pilot Interface (GPU-Gated)
def summarize_student_pilot_item(
    qa_id: str,
    direct_rollouts: list[dict[str, Any]],
    evidence_rollouts: list[dict[str, Any]],
    blind_direct_rollouts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute strictly SEPARATED direct and evidence Student Pilot metrics (§4.3).

    NEVER mixes direct and evidence accuracies into a single combined GRPO group difficulty metric.
    Treats finite-sample all-correct/all-wrong as finite-sample difficulty signals (flagging
    `needs_adaptive_extra_sampling` rather than claiming true probability == 1.0 or 0.0).
    """

    def _mode_stats(rolls: list[dict[str, Any]]) -> dict[str, Any]:
        k = len(rolls)
        if k == 0:
            return {
                "k": 0,
                "semantic_accuracy": None,
                "strict_accuracy": None,
                "format_valid_rate": None,
                "pass_rate": None,
                "reward_variance": None,
                "finite_sample_signal": "untested",
                "needs_adaptive_extra_sampling": False,
            }
        sem_hits = sum(1 for r in rolls if r.get("semantic_correct"))
        strict_hits = sum(1 for r in rolls if r.get("format_valid") and r.get("strict_correct"))
        fmt_hits = sum(1 for r in rolls if r.get("format_valid"))
        rewards = [float(r.get("reward", 0.0)) for r in rolls]
        mean_r = sum(rewards) / k
        var_r = sum((x - mean_r) ** 2 for x in rewards) / k
        pass_rate = strict_hits / k
        if strict_hits == 0:
            signal = "all_wrong_finite_sample"
            extra = True
        elif strict_hits == k:
            signal = "all_correct_finite_sample"
            extra = True
        else:
            signal = "mixed_variance_group"
            extra = False
        return {
            "k": k,
            "semantic_accuracy": round(sem_hits / k, 4),
            "strict_accuracy": round(strict_hits / k, 4),
            "format_valid_rate": round(fmt_hits / k, 4),
            "pass_rate": round(pass_rate, 4),
            "reward_variance": round(var_r, 6),
            "finite_sample_signal": signal,
            "needs_adaptive_extra_sampling": extra,
        }

    d_stats = _mode_stats(direct_rollouts)
    e_stats = _mode_stats(evidence_rollouts)
    b_k = len(blind_direct_rollouts)
    blind_acc = round(sum(1 for r in blind_direct_rollouts if r.get("strict_correct")) / b_k, 4) if b_k else None

    return {
        "qa_id": qa_id,
        "direct": {**d_stats, "blind_accuracy": blind_acc},
        "evidence": {**e_stats, "blind_accuracy": blind_acc},
        "mode_separation_enforced": True,
    }


def run_student_pilot_gpu(cfg: dict[str, Any], *args: Any, **kwargs: Any) -> None:
    """Placeholder GPU entrypoint strictly blocked in Phase 0."""
    assert_gpu_allowed(cfg)
    raise NotImplementedError("GPU Student Pilot execution is deferred until after Pilot API approval & GPU window.")

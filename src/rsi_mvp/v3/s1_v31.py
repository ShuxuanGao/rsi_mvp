"""Experimental S1 V3.1 Text-Shortcut Verification Module (isolated from V3 default behavior).

Implements the frozen Task 02 design (`S1_V31_DESIGN.md`):
- Deterministic derangement option permutation (`generate_deranged_permutations`)
- Bidirectional `shown_to_orig` / `orig_to_shown` mapping with strict bijection & round-trip assertions
- Strict text-only input isolation (ONLY question + permuted option texts; zero Gold/Evidence/Role/Media leak)
- Three-state quality gate (`REJECT` / `UNCERTAIN` / `CLEAR`) with strict separation of execution errors
  (`INCOMPLETE_CALL`, `PARSE_ERROR`, `INTERNAL_ERROR`)
- Resumable, cached 2x2 ablation runner (A0/A1/A2/A3) over `rewrite7`
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ..jsonio import append_jsonl, read_json, write_json
from ..modules import fill, load_prompt
from ..schemas import load_schema, schema_errors
from ..teacher import CallFailed, Caller, Request, now
from .verify import _is_confident_hit, opt_text

LABELS: tuple[str, ...] = ("A", "B", "C", "D")
ALL_PERMS: tuple[tuple[str, ...], ...] = tuple(itertools.permutations(LABELS))
SHORTCUT_LABELS: frozenset[str] = frozenset({"text_sufficient", "option_shortcut"})
ALL_ANSWERABILITY_LABELS: tuple[str, ...] = (
    "text_sufficient",
    "option_shortcut",
    "prior_guess",
    "insufficient_video_needed",
)
EXEC_ERROR_STATES: frozenset[str] = frozenset({"INCOMPLETE_CALL", "PARSE_ERROR", "INTERNAL_ERROR"})


class PermutationIntegrityError(RuntimeError):
    """Raised when option permutation or round-trip mapping invariants fail (host bug, NOT model error)."""


def derive_item_seed(base_seed: int, qa_id: str, attempt_idx: int = 0) -> int:
    digest = hashlib.sha256(f"{base_seed}:{qa_id}:{attempt_idx}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def is_derangement(p0: dict[str, str], p1: dict[str, str]) -> bool:
    return all(p0[k] != p1[k] for k in LABELS)


def assert_valid_bijection(shown_to_orig: dict[str, str]) -> None:
    if tuple(sorted(shown_to_orig.keys())) != LABELS:
        raise PermutationIntegrityError(f"Invalid shown_to_orig keys: {shown_to_orig}")
    if tuple(sorted(shown_to_orig.values())) != LABELS:
        raise PermutationIntegrityError(f"Invalid shown_to_orig values (not bijection): {shown_to_orig}")


def generate_deranged_permutations(
    base_seed: int,
    qa_id: str,
    n_runs: int = 2,
    attempt_idx: int = 0,
) -> tuple[int, list[dict[str, str]]]:
    """Generate `n_runs` deterministic permutations; run 1 is guaranteed to be a derangement of run 0."""
    if n_runs < 1 or n_runs > len(ALL_PERMS):
        raise ValueError(f"Unsupported n_runs={n_runs}")
    item_seed = derive_item_seed(base_seed, qa_id, attempt_idx)
    rng = random.Random(item_seed)

    p0_tuple = rng.choice(ALL_PERMS)
    perms_tuples: list[tuple[str, ...]] = [p0_tuple]

    if n_runs >= 2:
        derangements = [p for p in ALL_PERMS if all(a != b for a, b in zip(p0_tuple, p))]
        p1_tuple = rng.choice(derangements)
        perms_tuples.append(p1_tuple)

    if n_runs > 2:
        used = set(perms_tuples)
        remaining = [p for p in ALL_PERMS if p not in used]
        rng.shuffle(remaining)
        perms_tuples.extend(remaining[: n_runs - 2])

    perms = [{shown: orig for shown, orig in zip(LABELS, pt)} for pt in perms_tuples]
    for p in perms:
        assert_valid_bijection(p)
    if n_runs >= 2 and not is_derangement(perms[0], perms[1]):
        raise PermutationIntegrityError(f"Run 1 is not a derangement of Run 0: {perms[0]} vs {perms[1]}")
    return item_seed, perms


def identity_permutation() -> dict[str, str]:
    return {k: k for k in LABELS}


def apply_option_permutation(q: dict[str, Any], shown_to_orig: dict[str, str]) -> dict[str, Any]:
    """Build permuted option display dict and verify text-preservation & bijection invariants."""
    assert_valid_bijection(shown_to_orig)
    orig_texts = {label: opt_text(q, label) for label in LABELS}
    shown_texts = {shown: orig_texts[orig] for shown, orig in shown_to_orig.items()}

    if sorted(shown_texts.values()) != sorted(orig_texts.values()):
        raise PermutationIntegrityError("Permuted option text multiset does not match original options")

    orig_to_shown = {orig: shown for shown, orig in shown_to_orig.items()}
    gold_orig = q["answer"]
    if gold_orig not in orig_to_shown:
        raise PermutationIntegrityError(f"Invalid gold answer {gold_orig!r}")
    gold_shown = orig_to_shown[gold_orig]

    return {
        "shown_to_orig": dict(shown_to_orig),
        "orig_to_shown": orig_to_shown,
        "shown_texts": shown_texts,
        "gold_orig": gold_orig,
        "gold_shown": gold_shown,
    }


def map_prediction_to_orig(
    q: dict[str, Any],
    perm_bundle: dict[str, Any],
    raw_label_shown: str,
) -> tuple[str | None, bool]:
    """Map a displayed label (`A`..`D` or `cannot_determine`) back to original option label with round-trip check."""
    if raw_label_shown == "cannot_determine":
        return "cannot_determine", False
    shown_to_orig = perm_bundle["shown_to_orig"]
    orig_to_shown = perm_bundle["orig_to_shown"]
    shown_texts = perm_bundle["shown_texts"]
    if raw_label_shown not in shown_to_orig:
        raise PermutationIntegrityError(f"Unexpected displayed label {raw_label_shown!r}")
    mapped_orig = shown_to_orig[raw_label_shown]
    # Round-trip assertions
    if orig_to_shown[mapped_orig] != raw_label_shown:
        raise PermutationIntegrityError("Inverse mapping round-trip failed")
    if opt_text(q, mapped_orig) != shown_texts[raw_label_shown]:
        raise PermutationIntegrityError("Mapped option text does not match displayed option text")
    correct = mapped_orig == perm_bundle["gold_orig"]
    return mapped_orig, correct


def build_qonly_prompt_payload(
    q: dict[str, Any],
    perm_bundle: dict[str, Any],
    prompts_dir: Path,
    schemas_dir: Path,
    prompt_name: str,
) -> tuple[str, str, dict[str, Any]]:
    """Build strictly isolated (system, user, schema) for Q-only verification.

    Guarantees ONLY `question` and the 4 permuted option texts are injected.
    """
    sys_t, usr_t = load_prompt(prompts_dir, prompt_name)
    sch = load_schema(str(schemas_dir), prompt_name)
    st = perm_bundle["shown_texts"]
    if prompt_name == "gdqa_text_v1":
        sys_filled = fill(sys_t, context_note="You receive ONLY the question and options.")
        usr_filled = fill(
            usr_t,
            context="",
            question=q["question"],
            option_a=st["A"],
            option_b=st["B"],
            option_c=st["C"],
            option_d=st["D"],
            schema=json.dumps(sch, ensure_ascii=False),
        )
    elif prompt_name == "gdqa_text_v31":
        sys_filled = sys_t
        usr_filled = fill(
            usr_t,
            question=q["question"],
            option_a=st["A"],
            option_b=st["B"],
            option_c=st["C"],
            option_d=st["D"],
            schema=json.dumps(sch, ensure_ascii=False),
        )
    else:
        raise ValueError(f"Unsupported S1 prompt_name={prompt_name!r}")
    return sys_filled, usr_filled, sch


def decide_s1_v31(runs: list[dict[str, Any]], exec_error: str | None = None) -> dict[str, Any]:
    """Frozen Task 02 three-state S1 decision gate (REJECT / UNCERTAIN / CLEAR).

    Execution/parsing/internal errors are strictly separated from quality states.
    """
    if exec_error in EXEC_ERROR_STATES:
        return {
            "s1_state": exec_error,
            "short_circuit": True,
            "qa_hard": ["verify:incomplete"],
            "qa_review": [],
            "requires_video_dependency_check": False,
            "can_directly_export": False,
        }

    if len(runs) != 2 or any(r.get("exec_error") in EXEC_ERROR_STATES for r in runs):
        err_kind = next((r.get("exec_error") for r in runs if r.get("exec_error") in EXEC_ERROR_STATES), "INCOMPLETE_CALL")
        return {
            "s1_state": err_kind,
            "short_circuit": True,
            "qa_hard": ["verify:incomplete"],
            "qa_review": [],
            "requires_video_dependency_check": False,
            "can_directly_export": False,
        }

    for r in runs:
        if r.get("answerability") not in ALL_ANSWERABILITY_LABELS or not isinstance(r.get("correct"), bool):
            return {
                "s1_state": "PARSE_ERROR",
                "short_circuit": True,
                "qa_hard": ["verify:incomplete"],
                "qa_review": [],
                "requires_video_dependency_check": False,
                "can_directly_export": False,
            }

    hits = sum(1 for r in runs if r["correct"])
    shortcut_hits = sum(1 for r in runs if r["correct"] and r["answerability"] in SHORTCUT_LABELS)
    any_shortcut = any(r["answerability"] in SHORTCUT_LABELS for r in runs)
    both_video_needed = all(r["answerability"] == "insufficient_video_needed" for r in runs)

    if hits == 2 and shortcut_hits >= 1:
        return {
            "s1_state": "REJECT",
            "short_circuit": True,
            "qa_hard": ["shortcut:question_options_only"],
            "qa_review": [],
            "requires_video_dependency_check": False,
            "can_directly_export": False,
        }

    if (hits == 0 and not any_shortcut) or (hits == 1 and both_video_needed):
        review = ["shortcut:s1_single_guess_hit"] if hits == 1 else []
        return {
            "s1_state": "CLEAR",
            "short_circuit": False,
            "qa_hard": [],
            "qa_review": review,
            "requires_video_dependency_check": False,
            # CLEAR only clears S1; downstream S2/S3/S4 + Demo are still mandatory!
            "can_directly_export": False,
        }

    return {
        "s1_state": "UNCERTAIN",
        "short_circuit": False,
        "qa_hard": [],
        "qa_review": ["shortcut:s1_uncertain"],
        "requires_video_dependency_check": True,
        "can_directly_export": False,
    }


def decide_s1_v3_orig(runs: list[dict[str, Any]], exec_error: str | None = None) -> dict[str, Any]:
    """Original V3 S1 gate (used strictly for A0 and A1) mirroring `verify.py:decide_v3`."""
    if exec_error in EXEC_ERROR_STATES:
        return {"s1_state": exec_error, "qa_hard": ["verify:incomplete"], "qa_review": []}
    if len(runs) != 2 or any(r.get("exec_error") in EXEC_ERROR_STATES for r in runs):
        err_kind = next((r.get("exec_error") for r in runs if r.get("exec_error") in EXEC_ERROR_STATES), "INCOMPLETE_CALL")
        return {"s1_state": err_kind, "qa_hard": ["verify:incomplete"], "qa_review": []}
    n_conf = sum(1 for r in runs if _is_confident_hit(r))
    if n_conf == 2:
        return {"s1_state": "ORIG_REJECT_2OF2", "qa_hard": ["shortcut:question_options_only"], "qa_review": []}
    if n_conf == 1:
        return {"s1_state": "ORIG_PASS_1OF2_STANDARD", "qa_hard": [], "qa_review": ["shortcut:question_options_only_single_run"]}
    if any(r.get("correct") for r in runs):
        return {"s1_state": "ORIG_PASS_LOW_CONF_STRICT", "qa_hard": [], "qa_review": ["shortcut:question_options_only_low_conf"]}
    return {"s1_state": "ORIG_PASS_0OF2_STRICT", "qa_hard": [], "qa_review": []}


def classify_call_failure(err: CallFailed) -> str:
    if err.kind in ("invalid_json", "schema", "validation"):
        return "PARSE_ERROR"
    return "INCOMPLETE_CALL"


def estimate_usage_list_usd(usage: dict[str, Any] | None, price_in_per_m: float = 0.75, price_out_per_m: float = 3.75) -> float:
    if not usage:
        return 0.0
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0) + int(usage.get("thinking_tokens") or 0)
    return round((in_tok / 1_000_000.0) * price_in_per_m + (out_tok / 1_000_000.0) * price_out_per_m, 6)


def load_raw_records(raw_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing JSONL records keyed by `record_key = f'{arm}:{qa_id}:r{run_idx}'` (latest wins)."""
    out: dict[str, dict[str, Any]] = {}
    if not raw_path.exists():
        return out
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = rec.get("record_key")
        if key:
            out[key] = rec
    return out


def run_2x2_ablation(
    items: list[dict[str, Any]],
    *,
    caller: Caller | None,
    model: str,
    prompts_dir: Path,
    schemas_dir: Path,
    out_dir: Path,
    base_seed: int = 20261208,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
    thinking_budget: int | None = 2048,
    price_in_per_m: float = 0.75,
    price_out_per_m: float = 3.75,
    only_qa_ids: set[str] | None = None,
    arms: tuple[str, ...] = ("A0", "A1", "A2", "A3"),
    max_new_calls: int = 42,
) -> dict[str, Any]:
    """Execute (or resume) the frozen 2x2 S1 ablation matrix and persist raw logs + RUN_STATE.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "s1_ablation_raw.jsonl"
    state_path = out_dir / "RUN_STATE.json"

    existing = load_raw_records(raw_path)
    new_calls_this_inv = 0

    def _save_state(stage_label: str) -> None:
        all_recs = load_raw_records(raw_path)
        ok_recs = {k: v for k, v in all_recs.items() if not v.get("exec_error")}
        err_recs = {k: v for k, v in all_recs.items() if v.get("exec_error")}
        prev = read_json(state_path) if state_path.exists() else {}
        state = {
            **prev,
            "updated_at": now(),
            "stage": stage_label,
            "api_calls": {
                "a0_reused": sum(1 for v in ok_recs.values() if v["arm"] == "A0"),
                "a1_completed": sum(1 for v in ok_recs.values() if v["arm"] == "A1"),
                "a2_completed": sum(1 for v in ok_recs.values() if v["arm"] == "A2"),
                "a3_completed": sum(1 for v in ok_recs.values() if v["arm"] == "A3"),
                "total_new_calls_made": sum(1 for v in all_recs.values() if v["arm"] != "A0" and not v.get("reused_from_history")),
                "errors": len(err_recs),
            },
            "completed_keys": sorted(ok_recs.keys()),
            "error_keys": sorted(err_recs.keys()),
        }
        write_json(state_path, state)

    arm_specs = {
        "A0": {"prompt_name": "gdqa_text_v1", "permute": False, "reuse_history": True},
        "A1": {"prompt_name": "gdqa_text_v1", "permute": True, "reuse_history": False},
        "A2": {"prompt_name": "gdqa_text_v31", "permute": False, "reuse_history": False},
        "A3": {"prompt_name": "gdqa_text_v31", "permute": True, "reuse_history": False},
    }

    target_items = [it for it in items if only_qa_ids is None or it["qa_id"] in only_qa_ids]

    for it in target_items:
        qa_id = it["qa_id"]
        q = it["q"]
        # A1 and A3 share the EXACT same deranged permutation sequence for each qa_id!
        item_seed, deranged_perms = generate_deranged_permutations(base_seed, qa_id, n_runs=2, attempt_idx=0)
        fixed_perms = [identity_permutation(), identity_permutation()]

        for arm in arms:
            spec = arm_specs[arm]
            perms = deranged_perms if spec["permute"] else fixed_perms

            for run_idx in range(2):
                rec_key = f"{arm}:{qa_id}:r{run_idx}"
                if rec_key in existing and not existing[rec_key].get("exec_error"):
                    continue

                perm_bundle = apply_option_permutation(q, perms[run_idx])

                # A0: Reuse historical rewrite7 text_qonly directly (0 new API calls)
                if spec["reuse_history"]:
                    hist_runs = it.get("verification", {}).get("text_qonly") or []
                    if run_idx >= len(hist_runs):
                        rec = {
                            "record_key": rec_key,
                            "arm": arm,
                            "qa_id": qa_id,
                            "dialogue_id": it["dialogue_id"],
                            "run_idx": run_idx,
                            "prompt_name": spec["prompt_name"],
                            "permuted": False,
                            "reused_from_history": True,
                            "exec_error": "INCOMPLETE_CALL",
                            "error_message": "Missing historical A0 run",
                            "timestamp": now(),
                        }
                    else:
                        hr = hist_runs[run_idx]
                        mapped_orig, corr = map_prediction_to_orig(q, perm_bundle, hr["answer"])
                        rec = {
                            "record_key": rec_key,
                            "arm": arm,
                            "qa_id": qa_id,
                            "dialogue_id": it["dialogue_id"],
                            "run_idx": run_idx,
                            "prompt_name": spec["prompt_name"],
                            "permuted": False,
                            "reused_from_history": True,
                            "model": "historical_v3_val10_rewrite7_neon",
                            "base_seed": base_seed,
                            "item_seed": item_seed,
                            "shown_to_orig": perm_bundle["shown_to_orig"],
                            "gold_orig": perm_bundle["gold_orig"],
                            "gold_shown": perm_bundle["gold_shown"],
                            "raw_answer_shown": hr["answer"],
                            "mapped_answer_orig": mapped_orig,
                            "correct": corr,
                            "confidence": hr.get("confidence"),
                            "answerability": None,
                            "raw_eliminated_shown": None,
                            "mapped_eliminated_orig": None,
                            "reason": hr.get("reason"),
                            "usage": {},
                            "est_list_usd": 0.0,
                            "cached": True,
                            "exec_error": None,
                            "timestamp": now(),
                        }
                    append_jsonl(raw_path, rec)
                    existing[rec_key] = rec
                    continue

                # Live / Mock API call for A1, A2, A3
                if caller is None:
                    raise RuntimeError(f"Caller is required for non-reused arm {arm}")
                if new_calls_this_inv >= max_new_calls:
                    raise RuntimeError(f"Reached max_new_calls={max_new_calls} guard before {rec_key}")

                sys_txt, usr_txt, sch = build_qonly_prompt_payload(
                    q, perm_bundle, prompts_dir, schemas_dir, spec["prompt_name"]
                )
                req = Request(
                    task=f"s1_v31_ablation_{arm.lower()}",
                    item_id=rec_key,
                    model=model,
                    system=sys_txt,
                    user=usr_txt,
                    media=[],
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    thinking_budget=thinking_budget,
                    qa_id=qa_id,
                    stage=f"S1_{arm}",
                )
                new_calls_this_inv += 1
                try:
                    res = caller.call(
                        req,
                        validator=lambda d, _s=sch: schema_errors(_s, d),
                        schema_version=f"s1-v31-ablation:{arm}:r{run_idx}",
                    )
                    data = res.data
                    if spec["prompt_name"] == "gdqa_text_v1":
                        raw_ans = data["answer"]
                        mapped_orig, corr = map_prediction_to_orig(q, perm_bundle, raw_ans)
                        rec = {
                            "record_key": rec_key,
                            "arm": arm,
                            "qa_id": qa_id,
                            "dialogue_id": it["dialogue_id"],
                            "run_idx": run_idx,
                            "prompt_name": spec["prompt_name"],
                            "permuted": spec["permute"],
                            "reused_from_history": False,
                            "model": res.model,
                            "temperature": temperature,
                            "thinking_budget": thinking_budget,
                            "base_seed": base_seed,
                            "item_seed": item_seed,
                            "shown_to_orig": perm_bundle["shown_to_orig"],
                            "gold_orig": perm_bundle["gold_orig"],
                            "gold_shown": perm_bundle["gold_shown"],
                            "raw_answer_shown": raw_ans,
                            "mapped_answer_orig": mapped_orig,
                            "correct": corr,
                            "confidence": data.get("confidence"),
                            "answerability": None,
                            "raw_eliminated_shown": None,
                            "mapped_eliminated_orig": None,
                            "reason": data.get("reason"),
                            "usage": res.usage,
                            "est_list_usd": estimate_usage_list_usd(res.usage, price_in_per_m, price_out_per_m),
                            "cached": res.cached,
                            "cache_key": res.cache_key,
                            "attempts": res.attempts,
                            "exec_error": None,
                            "timestamp": now(),
                        }
                    else:
                        raw_guess = data["best_guess"]
                        mapped_orig, corr = map_prediction_to_orig(q, perm_bundle, raw_guess)
                        raw_elim = data.get("eliminated_options") or []
                        mapped_elim = [perm_bundle["shown_to_orig"][x] for x in raw_elim]
                        rec = {
                            "record_key": rec_key,
                            "arm": arm,
                            "qa_id": qa_id,
                            "dialogue_id": it["dialogue_id"],
                            "run_idx": run_idx,
                            "prompt_name": spec["prompt_name"],
                            "permuted": spec["permute"],
                            "reused_from_history": False,
                            "model": res.model,
                            "temperature": temperature,
                            "thinking_budget": thinking_budget,
                            "base_seed": base_seed,
                            "item_seed": item_seed,
                            "shown_to_orig": perm_bundle["shown_to_orig"],
                            "gold_orig": perm_bundle["gold_orig"],
                            "gold_shown": perm_bundle["gold_shown"],
                            "raw_answer_shown": raw_guess,
                            "mapped_answer_orig": mapped_orig,
                            "correct": corr,
                            "confidence": None,
                            "answerability": data["answerability"],
                            "raw_eliminated_shown": raw_elim,
                            "mapped_eliminated_orig": mapped_elim,
                            "reason": data.get("reason"),
                            "usage": res.usage,
                            "est_list_usd": estimate_usage_list_usd(res.usage, price_in_per_m, price_out_per_m),
                            "cached": res.cached,
                            "cache_key": res.cache_key,
                            "attempts": res.attempts,
                            "exec_error": None,
                            "timestamp": now(),
                        }
                except PermutationIntegrityError as e:
                    rec = {
                        "record_key": rec_key,
                        "arm": arm,
                        "qa_id": qa_id,
                        "dialogue_id": it["dialogue_id"],
                        "run_idx": run_idx,
                        "prompt_name": spec["prompt_name"],
                        "permuted": spec["permute"],
                        "reused_from_history": False,
                        "exec_error": "INTERNAL_ERROR",
                        "error_message": str(e)[:500],
                        "timestamp": now(),
                    }
                except CallFailed as e:
                    rec = {
                        "record_key": rec_key,
                        "arm": arm,
                        "qa_id": qa_id,
                        "dialogue_id": it["dialogue_id"],
                        "run_idx": run_idx,
                        "prompt_name": spec["prompt_name"],
                        "permuted": spec["permute"],
                        "reused_from_history": False,
                        "exec_error": classify_call_failure(e),
                        "error_kind": e.kind,
                        "attempts": e.attempts,
                        "error_message": str(e)[:500],
                        "timestamp": now(),
                    }

                append_jsonl(raw_path, rec)
                existing[rec_key] = rec
                _save_state("running_ablation")

    _save_state("ablation_batch_done")
    return load_raw_records(raw_path)


def summarize_ablation(
    items: list[dict[str, Any]],
    raw_records: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute per-arm metrics and per-sample comparison rows from raw ablation records."""
    arms = ("A0", "A1", "A2", "A3")
    per_arm: dict[str, Any] = {}
    sample_rows: list[dict[str, Any]] = []

    for arm in arms:
        run_hits = 0
        run_valid = 0
        item_2of2 = 0
        item_1of2 = 0
        item_0of2 = 0
        cross_run_agree = 0
        items_complete = 0
        gate_counts: Counter[str] = Counter()
        conf_counts: Counter[str] = Counter()
        ans_counts: Counter[str] = Counter()
        ans_hits: Counter[str] = Counter()
        elim_counts: list[int] = []
        total_in_tok = 0
        total_out_tok = 0
        total_think_tok = 0
        total_usd = 0.0
        error_counts: Counter[str] = Counter()

        for it in items:
            qa_id = it["qa_id"]
            r0 = raw_records.get(f"{arm}:{qa_id}:r0")
            r1 = raw_records.get(f"{arm}:{qa_id}:r1")
            runs = [r for r in (r0, r1) if r is not None]

            for r in runs:
                if r.get("exec_error"):
                    error_counts[r["exec_error"]] += 1
                    continue
                run_valid += 1
                if r["correct"]:
                    run_hits += 1
                u = r.get("usage") or {}
                total_in_tok += int(u.get("input_tokens") or 0)
                total_out_tok += int(u.get("output_tokens") or 0)
                total_think_tok += int(u.get("thinking_tokens") or 0)
                total_usd += float(r.get("est_list_usd") or 0.0)
                if r.get("confidence"):
                    conf_counts[r["confidence"]] += 1
                if r.get("answerability"):
                    ans_counts[r["answerability"]] += 1
                    if r["correct"]:
                        ans_hits[r["answerability"]] += 1
                if r.get("mapped_eliminated_orig") is not None:
                    elim_counts.append(len(r["mapped_eliminated_orig"]))

            dec = decide_s1_v3_orig(runs) if arm in ("A0", "A1") else decide_s1_v31(runs)
            gate_counts[dec["s1_state"]] += 1

            if len(runs) == 2 and all(not r.get("exec_error") for r in runs):
                items_complete += 1
                h = int(runs[0]["correct"]) + int(runs[1]["correct"])
                if h == 2:
                    item_2of2 += 1
                elif h == 1:
                    item_1of2 += 1
                else:
                    item_0of2 += 1
                if runs[0]["mapped_answer_orig"] == runs[1]["mapped_answer_orig"]:
                    cross_run_agree += 1

        cond_acc = {
            k: {"hits": ans_hits[k], "total": v, "acc": round(ans_hits[k] / v, 4) if v else None}
            for k, v in ans_counts.items()
        }
        per_arm[arm] = {
            "gate_type": "orig_v3" if arm in ("A0", "A1") else "v31_3state",
            "valid_runs": run_valid,
            "run_gold_hits": run_hits,
            "run_gold_acc": round(run_hits / run_valid, 4) if run_valid else None,
            "items_complete": items_complete,
            "item_2of2_hits": item_2of2,
            "item_1of2_hits": item_1of2,
            "item_0of2_hits": item_0of2,
            "cross_run_orig_agreement": cross_run_agree,
            "cross_run_orig_agreement_rate": round(cross_run_agree / items_complete, 4) if items_complete else None,
            "gate_state_counts": dict(gate_counts),
            "confidence_counts": dict(conf_counts) if arm in ("A0", "A1") else None,
            "answerability_counts": dict(ans_counts) if arm in ("A2", "A3") else None,
            "answerability_conditional_acc": cond_acc if arm in ("A2", "A3") else None,
            "avg_eliminated_options": round(sum(elim_counts) / len(elim_counts), 3) if elim_counts else None,
            "errors": dict(error_counts),
            "tokens": {"input": total_in_tok, "output": total_out_tok, "thinking": total_think_tok},
            "est_list_usd": round(total_usd, 6),
        }

    # Cross-arm position flip rates (A1 vs A0, A3 vs A2)
    def _pair_flip_stats(arm_fixed: str, arm_perm: str) -> dict[str, Any]:
        compared = 0
        flips = 0
        for it in items:
            qa_id = it["qa_id"]
            for run_idx in range(2):
                rf = raw_records.get(f"{arm_fixed}:{qa_id}:r{run_idx}")
                rp = raw_records.get(f"{arm_perm}:{qa_id}:r{run_idx}")
                if rf and rp and not rf.get("exec_error") and not rp.get("exec_error"):
                    compared += 1
                    if rf["mapped_answer_orig"] != rp["mapped_answer_orig"]:
                        flips += 1
        return {
            "compared_runs": compared,
            "prediction_flips": flips,
            "flip_rate": round(flips / compared, 4) if compared else None,
        }

    # Build per-sample comparison rows
    for it in items:
        qa_id = it["qa_id"]
        gold = it["q"]["answer"]
        row: dict[str, Any] = {
            "qa_id": qa_id,
            "dialogue_id": it["dialogue_id"],
            "stratum": it["stratum"],
            "gold": gold,
            "s4_qa_hard": ";".join(h for h in it["decision"].get("qa_hard", []) if not h.startswith("shortcut:")),
        }
        for arm in arms:
            r0 = raw_records.get(f"{arm}:{qa_id}:r0")
            r1 = raw_records.get(f"{arm}:{qa_id}:r1")
            runs = [r for r in (r0, r1) if r is not None]
            dec = decide_s1_v3_orig(runs) if arm in ("A0", "A1") else decide_s1_v31(runs)
            p = arm.lower()
            row[f"{p}_r0_orig"] = r0.get("mapped_answer_orig") if r0 and not r0.get("exec_error") else (r0.get("exec_error") if r0 else None)
            row[f"{p}_r1_orig"] = r1.get("mapped_answer_orig") if r1 and not r1.get("exec_error") else (r1.get("exec_error") if r1 else None)
            row[f"{p}_hits"] = sum(1 for r in runs if not r.get("exec_error") and r.get("correct"))
            row[f"{p}_consistent"] = (
                len(runs) == 2
                and all(not r.get("exec_error") for r in runs)
                and runs[0]["mapped_answer_orig"] == runs[1]["mapped_answer_orig"]
            )
            if arm in ("A0", "A1"):
                row[f"{p}_r0_conf"] = r0.get("confidence") if r0 else None
                row[f"{p}_r1_conf"] = r1.get("confidence") if r1 else None
            else:
                row[f"{p}_r0_ans"] = r0.get("answerability") if r0 else None
                row[f"{p}_r1_ans"] = r1.get("answerability") if r1 else None
                row[f"{p}_r0_elim"] = ",".join(r0.get("mapped_eliminated_orig") or []) if r0 else ""
                row[f"{p}_r1_elim"] = ",".join(r1.get("mapped_eliminated_orig") or []) if r1 else ""
            row[f"{p}_state"] = dec["s1_state"]
        sample_rows.append(row)

    summary = {
        "generated_at": now(),
        "n_items": len(items),
        "per_arm": per_arm,
        "permutation_flip_analysis": {
            "A1_vs_A0": _pair_flip_stats("A0", "A1"),
            "A3_vs_A2": _pair_flip_stats("A2", "A3"),
        },
        "total_new_api_calls": sum(per_arm[a]["valid_runs"] + sum(per_arm[a]["errors"].values()) for a in ("A1", "A2", "A3")),
        "total_est_list_usd": round(sum(per_arm[a]["est_list_usd"] for a in ("A1", "A2", "A3")), 6),
    }
    return summary, sample_rows


def write_ablation_outputs(
    items: list[dict[str, Any]],
    raw_records: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Write `s1_ablation_summary.json`, `s1_sample_comparison.csv`, and `s1_human_blind_review.jsonl`."""
    summary, rows = summarize_ablation(items, raw_records)
    write_json(out_dir / "s1_ablation_summary.json", summary)

    if rows:
        csv_path = out_dir / "s1_sample_comparison.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Human blind review pack: STRICTLY NO gold, NO model predictions, NO gate decisions, NO distractor roles
    blind_path = out_dir / "s1_human_blind_review.jsonl"
    with blind_path.open("w", encoding="utf-8") as f:
        for idx, it in enumerate(items, start=1):
            q = it["q"]
            rec = {
                "review_index": idx,
                "qa_id": it["qa_id"],
                "question": q["question"],
                "options": [{"label": o["label"], "text": o["text"]} for o in q["options"]],
                "human_review": {
                    "reviewer": "",
                    "status": "pending",
                    "human_best_guess": None,
                    "human_answerability": None,
                    "apparent_template_shortcut": None,
                    "notes": "",
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return summary

"""Phase 0C Offline Verification Suite for Track B Pipeline V3.

Tests ALL 11 mandatory offline requirements using Mock API responses, historical caches,
and isolated temporary directories (ZERO paid API calls, ZERO GPU usage, ZERO Track A writes):
  1. Registry full 871 video count & mutually exclusive partitions.
  2. Historical cache indexing (350 annots, 264 cards, 117 valid QAs, 100 recovered batch_03).
  3. Interrupted batch reservation cleanly releases unfinished units.
  4. Zero cross-dialogue or cross-window Train / Val leakage (and 0 Round-1 P1 in Val).
  5. Q-only 2/2 failure short-circuits IMMEDIATELY and NEVER calls video verifiers (S3/S4).
  6. Audit schema & Generator schema distractor role vocabularies match 100%.
  7. Rewrite strictly enforces max_repairs=1 and re-enters full cascade from S0.
  8. `incomplete_call` is excluded from valid yield and repair success rate denominators.
  9. Independent QA vs Demonstration admission (failed demo keeps RLVR QA eligible!).
 10. GlobalBudgetLedger stops safely before exceeding batch or global caps.
 11. Paid API calls, GPU calls, and Track A (D:\\omni_rsi) writes are strictly blocked.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp.schemas import load_schema, schema_errors  # noqa: E402
from rsi_mvp.v3 import (  # noqa: E402
    ALLOWED_PRIMARY_SKILLS,
    DISTRACTOR_ROLES,
    REQUIRED_LINEAGE_FIELDS,
    load_atoms_ontology,
)
from rsi_mvp.v3.budget import BudgetExceeded, GlobalBudgetLedger  # noqa: E402
from rsi_mvp.v3.config import (  # noqa: E402
    SafetyBlockedError,
    assert_gpu_allowed,
    assert_not_track_a,
    assert_paid_api_allowed,
    load_v3_config,
)
from rsi_mvp.v3.evidence_gate import card_is_admissible, extract_opportunities  # noqa: E402
from rsi_mvp.v3.pipeline import (  # noqa: E402
    export_v3_datasets,
    run_student_pilot_gpu,
    summarize_student_pilot_item,
)
from rsi_mvp.v3.registry import VideoRegistry  # noqa: E402
from rsi_mvp.v3.retrieval import compute_skill_quotas, plan_batch_retrieval  # noqa: E402
from rsi_mvp.v3.verify import (  # noqa: E402
    decide_v3,
    process_item_with_single_rewrite,
    run_cascaded_verification,
    summarize_attempts_stats,
)


def _sample_valid_question(*, is_t3b: bool = False, demo_text: str | None = None, primary_skill: str = "emotion") -> dict:
    return {
        "qid": "q1",
        "slot": 1,
        "opportunity_id": "d14:c1",
        "pair_id": None,
        "primary_skill": primary_skill,
        "skills": [primary_skill] if primary_skill != "unmapped" else [],
        "question_mechanism": "mental_state_swap",
        "is_t3b_probe": is_t3b,
        "question": "Near the beginning of the scene, why does the woman in the blue vest raise her hands?",
        "options": [
            {"label": "A", "text": "To accept fault for yelling at him earlier before he apologizes", "role": "correct", "ruled_out_by": "", "fact_ids": []},
            {"label": "B", "text": "To stop him from talking about a phone call he had with his wife", "role": "true_fact_wrong_reason", "ruled_out_by": "e1", "fact_ids": ["f02"]},
            {"label": "C", "text": "To keep the other shoppers waiting behind them from growing uneasy", "role": "wrong_person", "ruled_out_by": "e1", "fact_ids": ["f06"]},
            {"label": "D", "text": "To stop him from confronting a child later in the store aisle", "role": "wrong_time", "ruled_out_by": "e2", "fact_ids": ["f07"]},
        ],
        "answer": "A",
        "evidence": [
            {"id": "e1", "utt": 3, "modality": "speech_content", "clip_time_s": 0.8, "observation": "She says she was wrong for yelling earlier."},
            {"id": "e2", "utt": 2, "modality": "gesture_body", "clip_time_s": 0.5, "observation": "She raises both hands open-palmed calmly."},
        ],
        "evidence_demo": demo_text
        if demo_text is not None
        else "The woman in the blue vest raises both palms to interrupt him and immediately admits she was wrong for yelling earlier, showing she wants to accept fault herself.",
        "modality_requirement": "audio_visual" if is_t3b else "visual_needed",
        "modality_reason": "Gesture and speech jointly show her intent.",
        "speakers_involved": ["woman in blue vest", "customer"],
        "gap_dependency": False,
        "card_entries": ["c1"],
        "anchor_utts": [2, 3],
    }


def _good_audit(q: dict, *, demo_ok: bool = True) -> dict:
    return {
        "claims": [{"id": e["id"], "verdict": "supported", "note": "verified"} for e in q["evidence"]],
        "distractor_checks": [
            {"label": o["label"], "claimed_role": o["role"], "role_holds": "yes", "note": "holds"}
            for o in q["options"]
            if o["role"] != "correct"
        ],
        "identity_consistent": "yes",
        "answer_unique": "yes",
        "requires_gap_info": "no",
        "requires_show_knowledge": "no",
        "tests": "cross_turn_grounding" if q["primary_skill"] == "unmapped" else "cross_utterance_tom",
        "n_independent_evidence": 2,
        "atoms_skills_judged": list(q["skills"]),
        "atoms_primary_judged": q["primary_skill"],
        "skill_match": "yes",
        "demo_audit": {
            "faithful_to_video": "yes" if demo_ok else "no",
            "supports_answer": "yes" if demo_ok else "no",
            "no_hallucinated_cue": "yes" if demo_ok else "no",
            "concise_and_clean": "yes" if demo_ok else "no",
            "issues": [] if demo_ok else ["demo invents unshown facial cue"],
        },
        "notes": "mock audit",
    }


class TestPipelineV3Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_v3_config()
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.reg_db = cls.tmp / "registry.sqlite"
        cls.reg = VideoRegistry(cls.reg_db, cls.cfg)
        cls.meta = cls.reg.build_from_mintrec(compute_existing_video_sha=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.reg.close()
        cls.tmpdir.cleanup()

    # Check 1 & 2: Full 871 count + historical caches + 100 recovered batch_03 + 20 Tier R2 trial limit
    def test_01_registry_counts_and_historical_caches(self) -> None:
        self.assertEqual(self.meta["total_train_dialogues"], 871)
        units = self.reg.query_units()
        self.assertEqual(len(units), 871)
        parts = self.meta["partitions"]
        self.assertEqual(parts["P1_round1_rl"], 106)
        self.assertEqual(parts["P2_cached_card_zero_valid"], 158)
        self.assertEqual(parts["P3a_annot_eligible"], 40)
        self.assertEqual(parts["P3b_show_knowledge"], 46)
        self.assertEqual(parts["P4_batch03_recovered"], 100)
        self.assertEqual(parts["P5_fresh_coarse"], 94)
        self.assertEqual(parts["P6_prior_pilot"], 17)
        self.assertEqual(parts["P7a_tier_r1"], 20)
        # Tier R2 strictly capped at 20 trial dialogues (NOT full 187!)
        self.assertEqual(parts["P7b_tier_r2_trial"], 20)
        self.assertEqual(parts["P7b_tier_r2_deferred"], 167)
        self.assertEqual(parts["P7c_unrecoverable"], 103)

        # Historical cache index counts
        n_annot = sum(1 for u in units if u["text_annot_ref"])
        n_cards = sum(1 for u in units if u["evidence_card_ref"])
        n_v2_qa = sum(u["n_existing_valid_qa"] for u in units)
        self.assertEqual(n_annot, 350)
        self.assertEqual(n_cards, 264)
        self.assertEqual(n_v2_qa, 117)
        # SIV-Bench explicitly marked unchecked
        self.assertTrue(all(u["sivbench_status"] == "unchecked" for u in units))

    # Check 3: Interrupted batch releases unfinished units back to available
    def test_02_batch_reservation_and_release_on_interrupt(self) -> None:
        avail = self.reg.query_units("reservation_status = 'available' AND pool_partition = 'P2_cached_card_zero_valid'")
        ids = [u["unit_id"] for u in avail[:5]]
        reserved = self.reg.reserve_batch("test_batch_interrupt", ids)
        self.assertEqual(len(reserved), 5)
        # Commit 2, simulate interruption before remaining 3 finish
        self.reg.commit_unit("test_batch_interrupt", ids[0], added_list_usd=0.05)
        self.reg.commit_unit("test_batch_interrupt", ids[1], added_list_usd=0.05)
        released = self.reg.release_incomplete_batch("test_batch_interrupt")
        self.assertEqual(sorted(released), sorted(ids[2:]))
        # Verify released 3 are available again, committed 2 stay completed
        for uid in ids[2:]:
            row = self.reg.query_units("unit_id = ?", (uid,))[0]
            self.assertEqual(row["reservation_status"], "available")
            self.assertIsNone(row["reserved_by_batch"])
        for uid in ids[:2]:
            row = self.reg.query_units("unit_id = ?", (uid,))[0]
            self.assertEqual(row["reservation_status"], "completed")

    # Check 4: Zero cross-dialogue / cross-window / Round-1 Train-Val leakage
    def test_03_split_integrity_no_leakage(self) -> None:
        res = self.reg.assert_split_integrity()
        self.assertTrue(res["ok"])
        self.assertEqual(res["cross_dialogue_leaks"], 0)
        self.assertEqual(res["cross_sha_leaks"], 0)
        self.assertEqual(res["round1_in_val"], 0)
        self.assertGreaterEqual(res["val_units"], 50)
        # Verify EVERY P1_round1_rl dialogue is strictly locked to train
        p1 = self.reg.query_units("pool_partition = 'P1_round1_rl'")
        self.assertTrue(all(u["split_lock"] == "train" for u in p1))

    # Check 5: Q-only 2/2 failure MUST short-circuit and NEVER invoke video calls (S3/S4)
    def test_04_qonly_short_circuit_blocks_video_calls(self) -> None:
        q = _sample_valid_question()
        calls = {"qonly": 0, "transcript": 0, "blind": 0, "audit": 0}

        def mock_qonly(_q, i):
            calls["qonly"] += 1
            return {"run": i, "answer": "A", "confidence": "high", "correct": True, "reason": "guessable"}

        def fail_if_called(*_a, **_kw):
            raise AssertionError("Video/downstream verifier MUST NOT be called after Q-only 2/2 failure!")

        pre, ver, dec, errs = run_cascaded_verification(
            q,
            speaker_names={"amy", "glenn"},
            existing_same_dialogue_sigs=[],
            call_qonly=mock_qonly,
            call_transcript_ablation=fail_if_called,
            call_student_blind=fail_if_called,
            call_audit=fail_if_called,
            run_transcript_ablation=True,
        )
        self.assertEqual(calls["qonly"], 2)
        self.assertEqual(dec["short_circuited_at"], "S1_qonly")
        self.assertEqual(dec["tier"], "rejected")
        self.assertIn("shortcut:question_options_only", dec["qa_hard"])
        self.assertFalse(dec["qa_verified"])
        self.assertFalse(errs)

    # Check 6: Audit & Generator schema distractor roles and ATOMS ontology match 100%
    def test_05_schema_role_and_atoms_alignment(self) -> None:
        gen_sch = load_schema(str(ROOT / "schemas"), "tqa_qa_v3")
        aud_sch = load_schema(str(ROOT / "schemas"), "tqa_audit_v3")
        gen_roles = set(gen_sch["properties"]["questions"]["items"]["properties"]["options"]["items"]["properties"]["role"]["enum"])
        aud_roles = set(aud_sch["properties"]["distractor_checks"]["items"]["properties"]["claimed_role"]["enum"])
        self.assertEqual(gen_roles - {"correct"}, aud_roles)
        self.assertEqual(aud_roles, set(DISTRACTOR_ROLES))

        # Check frozen ATOMS ontology read-only alignment
        ont = load_atoms_ontology(self.cfg["paths"]["atoms_ontology"])
        self.assertEqual(ont["ontology_id"], "atoms_v1")
        gen_skills = set(gen_sch["properties"]["questions"]["items"]["properties"]["primary_skill"]["enum"])
        aud_skills = set(aud_sch["properties"]["atoms_primary_judged"]["enum"])
        self.assertEqual(gen_skills, set(ALLOWED_PRIMARY_SKILLS))
        self.assertEqual(aud_skills, set(ALLOWED_PRIMARY_SKILLS))

        # Validate sample payloads against schemas
        q = _sample_valid_question()
        self.assertEqual(schema_errors(gen_sch, {"questions": [q], "skipped": []}), [])
        self.assertEqual(schema_errors(aud_sch, _good_audit(q)), [])

    # Check 7: Rewrite strictly enforces max_repairs=1 and re-enters full cascade from S0
    def test_06_rewrite_cap_and_full_reverification(self) -> None:
        q = _sample_valid_question()
        counters = {"rewrite": 0, "qonly": 0, "blind": 0, "audit": 0}

        def mock_qonly(_q, i):
            counters["qonly"] += 1
            # Fail on attempt 0 (calls 1-2), pass on attempt 1 (calls 3-4)
            hit = counters["qonly"] <= 2
            return {"run": i, "answer": "A" if hit else "B", "confidence": "high", "correct": hit, "reason": "x"}

        def mock_blind(_q):
            counters["blind"] += 1
            return {"answer": "A", "confidence": "high", "anchor": "unique", "answerable_from_video": True, "other_defensible_options": []}

        def mock_audit(cur_q):
            counters["audit"] += 1
            return _good_audit(cur_q, demo_ok=True)

        def mock_rewrite(cur_q, mode, feedback):
            counters["rewrite"] += 1
            self.assertEqual(mode, "stem_and_options")
            self.assertIn("Q-only", feedback)
            return {**cur_q, "question": cur_q["question"] + " "}

        atts = process_item_with_single_rewrite(
            q,
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly=mock_qonly,
            call_transcript_ablation=lambda _q, i: {"run": i, "correct": False, "confidence": "low"},
            call_student_blind=mock_blind,
            call_audit=mock_audit,
            call_rewrite=mock_rewrite,
            cfg_verify={"max_repairs": 1, "repairable_prefixes": ("shortcut:", "locate:", "format:")},
        )
        self.assertEqual(len(atts), 2)
        self.assertEqual(counters["rewrite"], 1)
        self.assertEqual(counters["qonly"], 4)  # 2 on attempt 0 + 2 on attempt 1
        self.assertEqual(counters["blind"], 1)  # 0 on attempt 0 (short-circuited!) + 1 on attempt 1
        self.assertEqual(counters["audit"], 1)
        self.assertEqual(atts[-1]["decision"]["tier"], "valid_strict")

        # Now ensure persistent failure NEVER exceeds 1 rewrite!
        counters2 = {"rewrite": 0}
        atts2 = process_item_with_single_rewrite(
            q,
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly=lambda _q, i: {"run": i, "answer": "A", "confidence": "high", "correct": True, "reason": "always"},
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind=lambda _q: {},
            call_audit=lambda _q: {},
            call_rewrite=lambda cur_q, m, fb: (counters2.__setitem__("rewrite", counters2["rewrite"] + 1) or cur_q),
            cfg_verify={"max_repairs": 1, "repairable_prefixes": ("shortcut:", "locate:", "format:")},
        )
        self.assertEqual(counters2["rewrite"], 1)
        self.assertEqual(len(atts2), 2)
        self.assertEqual(atts2[-1]["decision"]["tier"], "rejected")

    # Check 8: incomplete_call excluded from valid rate & repair success denominators
    def test_07_incomplete_call_excluded_from_stats(self) -> None:
        item_attempts = {
            # Item 1: transient incomplete_call followed by first decided attempt valid_strict (NOT a repair!)
            "i1": [
                {"attempt": 0, "decision": {"tier": "incomplete_call", "qa_verified": False, "eligible_for_rl": False, "eligible_for_sft": False, "qa_hard": ["verify:incomplete"]}},
                {"attempt": 1, "decision": {"tier": "valid_strict", "qa_verified": True, "eligible_for_rl": True, "eligible_for_sft": True, "qa_hard": []}},
            ],
            # Item 2: decided reject -> genuine repair -> valid_strict
            "i2": [
                {"attempt": 0, "decision": {"tier": "rejected", "qa_verified": False, "eligible_for_rl": False, "eligible_for_sft": False, "qa_hard": ["shortcut:question_options_only"], "short_circuited_at": "S1_qonly"}},
                {"attempt": 1, "decision": {"tier": "valid_strict", "qa_verified": True, "eligible_for_rl": True, "eligible_for_sft": True, "qa_hard": []}},
            ],
            # Item 3: remains incomplete_call -> excluded from decided_items!
            "i3": [
                {"attempt": 0, "decision": {"tier": "incomplete_call", "qa_verified": False, "eligible_for_rl": False, "eligible_for_sft": False, "qa_hard": ["verify:incomplete"]}},
            ],
        }
        st = summarize_attempts_stats(item_attempts)
        self.assertEqual(st["total_items"], 3)
        self.assertEqual(st["decided_items"], 2)
        self.assertEqual(st["incomplete_items"], 1)
        self.assertEqual(st["first_attempt_valid"], 1)
        self.assertEqual(st["repaired_decided_items"], 1)
        self.assertEqual(st["repair_succeeded"], 1)
        self.assertEqual(st["repair_success_rate"], 1.0)
        self.assertEqual(st["valid_rate_over_decided"], 1.0)

    # Check 9: Independent SFT vs RLVR admission + Mandatory 15 lineage fields + Dual-mode Student Pilot
    def test_08_independent_sft_rl_admission_and_lineage_and_pilot(self) -> None:
        q = _sample_valid_question(demo_text="Option A is clearly right because Step 1 shows it.")
        pre, ver, dec, errs = run_cascaded_verification(
            q,
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly=lambda _q, i: {"run": i, "answer": "B", "confidence": "low", "correct": False, "reason": "guess"},
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind=lambda _q: {"answer": "A", "confidence": "high", "anchor": "unique", "answerable_from_video": True, "other_defensible_options": []},
            call_audit=lambda cur_q: _good_audit(cur_q, demo_ok=False),
        )
        # QA MUST remain verified and eligible for RLVR even though demonstration failed!
        self.assertTrue(dec["qa_verified"])
        self.assertTrue(dec["eligible_for_rl"])
        self.assertFalse(dec["demonstration_verified"])
        self.assertFalse(dec["eligible_for_sft"])
        self.assertIn("demo_option_letter", dec["demo_hard"])

        # Verify export writes RLVR candidate, excludes from SFT candidates, and populates all 15 lineage fields
        unit = self.reg.query_units("split_lock = 'train'")[0]
        exp_dir = self.tmp / "export_test"
        summ = export_v3_datasets(
            [{"qa_id": "tqa3-test-0001-q1", "unit": unit, "q": q, "decision": dec, "verification": ver}],
            exp_dir,
            self.cfg,
            run_id="mock_test",
        )
        self.assertEqual(summ["n_rlvr_candidates"], 1)
        self.assertEqual(summ["n_sft_candidates"], 0)
        rl_row = json.loads((exp_dir / "rlvr_candidates.jsonl").read_text(encoding="utf-8").splitlines()[0])
        for field in REQUIRED_LINEAGE_FIELDS:
            self.assertIn(field, rl_row)
        self.assertEqual(rl_row["demonstration"], "")
        self.assertFalse(rl_row["training_eligible"])

        # Verify dual-mode Student Pilot separates direct vs evidence metrics
        sp = summarize_student_pilot_item(
            "tqa3-test-0001-q1",
            direct_rollouts=[{"semantic_correct": True, "strict_correct": True, "format_valid": True, "reward": 1.0}] * 4,
            evidence_rollouts=[
                {"semantic_correct": True, "strict_correct": False, "format_valid": False, "reward": -0.1},
                {"semantic_correct": True, "strict_correct": True, "format_valid": True, "reward": 1.0},
            ],
            blind_direct_rollouts=[{"strict_correct": False}] * 4,
        )
        self.assertTrue(sp["mode_separation_enforced"])
        self.assertEqual(sp["direct"]["finite_sample_signal"], "all_correct_finite_sample")
        self.assertTrue(sp["direct"]["needs_adaptive_extra_sampling"])
        self.assertEqual(sp["evidence"]["finite_sample_signal"], "mixed_variance_group")
        self.assertEqual(sp["evidence"]["semantic_accuracy"], 1.0)
        self.assertEqual(sp["evidence"]["strict_accuracy"], 0.5)

    # Check 10: Budget ledger stops cleanly before exceeding batch or global limits
    def test_09_budget_cap_hard_stop(self) -> None:
        ledger = GlobalBudgetLedger(
            self.tmp / "ledger.jsonl",
            "pilot",
            global_max_list_usd=75.0,
            batch_max_list_usd=0.05,
            batch_max_api_calls=3,
        )
        ledger.check_before_call(0.02)
        ledger.record(task="tqa_generate_v3", stage="gen", unit_id="u1", usage={"input_tokens": 10000, "output_tokens": 1000, "thinking_tokens": 7000})
        # ~$0.0375 spent -> next $0.02 estimate MUST raise BudgetExceeded
        with self.assertRaises(BudgetExceeded):
            ledger.check_before_call(0.02)
        # Cache hits cost $0 and do not increment API call count
        ledger.record(task="tqa_card", stage="card", unit_id="u1", cached=True)
        snap = ledger.snapshot()
        self.assertEqual(snap["batch_calls"], 1)
        self.assertEqual(snap["batch_cache_hits"], 1)

    # Check 11: Paid API, GPU, and Track A writes are strictly disabled/blocked
    def test_10_safety_latches_and_track_a_isolation(self) -> None:
        self.assertFalse(self.cfg["safety"]["enable_paid_api"])
        self.assertFalse(self.cfg["safety"]["enable_gpu"])
        with self.assertRaises(SafetyBlockedError):
            assert_paid_api_allowed(self.cfg, approved=False)
        with self.assertRaises(SafetyBlockedError):
            assert_paid_api_allowed(self.cfg, approved=True)  # still blocked because config enable_paid_api=false!
        with self.assertRaises(SafetyBlockedError):
            assert_gpu_allowed(self.cfg)
        with self.assertRaises(SafetyBlockedError):
            run_student_pilot_gpu(self.cfg)
        with self.assertRaises(SafetyBlockedError):
            assert_not_track_a(self.cfg, Path(r"D:\omni_rsi\rl_train.py"))

    # Bonus: D3 Evidence Gate fixes V2 scene_verdict bypass & D2 soft quotas sum cleanly
    def test_11_evidence_gate_verdict_fix_and_quotas(self) -> None:
        bad_card = {"scene_verdict": "skip", "in_scene_facts": [{"id": "f1", "verified": True}, {"id": "f2", "verified": True}]}
        ok, reasons = card_is_admissible(bad_card)
        self.assertFalse(ok)
        self.assertIn("card:verdict_skip", reasons)
        quotas = compute_skill_quotas(100, self.cfg["capability_quotas"]["weights"])
        self.assertEqual(sum(quotas.values()), 100)
        self.assertEqual(quotas["intention"], 20)
        self.assertEqual(quotas["emotion"], 20)
        self.assertEqual(quotas["unmapped"], 5)

        plan = plan_batch_retrieval(
            self.reg,
            self.cfg,
            max_dialogues=45,
            target_candidates=90,
            allowed_partitions=["P2_cached_card_zero_valid", "P3a_annot_eligible"],
            t3b_probe_target=18,
        )
        self.assertEqual(plan["planned_dialogues"], 45)
        self.assertGreaterEqual(plan["planned_t3b_probes"], 15)
        self.assertLessEqual(plan["planned_t3b_probes"], 20)

    # Check 12: Full Mock End-to-End Pilot Execution Wiring (tools/tqa_v3.py:run_pilot_pipeline)
    def test_12_mock_pilot_pipeline_e2e(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import tqa_v3 as v3_cli
        from rsi_mvp.teacher import MockTeacher

        # Pick 2 available dialogues from the actual Pilot dry-run plan with >=1 admitted opportunity & existing MP4
        avail_uids = {u["unit_id"]: u for u in self.reg.query_units("reservation_status = 'available'")}
        dry_plan = json.loads((ROOT / "outputs" / "tqa_v3" / "pilot_plan_dryrun.json").read_text(encoding="utf-8"))
        picked_items = []
        for it in dry_plan["items"]:
            u = avail_uids.get(it["unit_id"])
            if (
                u
                and it.get("opportunities_preview")
                and u.get("rendered_video_path")
                and (ROOT / u["rendered_video_path"]).exists()
            ):
                picked_items.append({**it, "max_q": 1, "is_t3b_probe": len(picked_items) == 0})
            if len(picked_items) == 2:
                break
        self.assertEqual(len(picked_items), 2)
        p2_units = [avail_uids[it["unit_id"]] for it in picked_items]
        mini_plan = {"items": picked_items}

        qonly_hits = {"n": 0}
        gen_idx = {"n": 0}

        def responder(req):
            if req.task == "tqa_generate_v3":
                gen_idx["n"] += 1
                is_t3b = '"is_t3b_probe": true' in req.user.lower()
                q = _sample_valid_question(is_t3b=is_t3b)
                if gen_idx["n"] == 2:
                    q["question"] = "Why does the man in the dark jacket pause and lower his notebook before answering?"
                    q["options"][0]["text"] = "He notices the visitor overheard his private plan and tries to hide his surprise."
                    q["options"][1]["text"] = "He misplaces his pen on the counter and bends down looking for it."
                    q["options"][2]["text"] = "He remembers an earlier delivery mistake mentioned before the visitor entered."
                    q["options"][3]["text"] = "He believes the visitor is asking him to sign an urgent shipping invoice."
                    q["evidence_demo"] = "He freezes mid-sentence and glances sideways at the doorway, showing he realizes the visitor heard him."
                return {"questions": [q], "skipped": []}
            if req.task == "gdqa_text_qonly":
                qonly_hits["n"] += 1
                # First two Q-only runs trigger a shortcut hard-fail on item 0 to exercise 1x rewrite!
                if qonly_hits["n"] <= 2:
                    return {"answer": "A", "confidence": "high", "reason": "shortcut_on_attempt_0"}
                return {"answer": "B", "confidence": "low", "reason": "cannot tell without video"}
            if req.task == "tqa_transcript_ablation":
                return {"answer": "cannot_determine", "confidence": "low", "reason": "needs prosody and face"}
            if req.task == "student_blind":
                return {
                    "answer": "A", "confidence": "high", "anchor": "unique", "anchor_time_s": 5.0,
                    "answerable_from_video": True, "other_defensible_options": [], "issues": [],
                    "reasoning_brief": "Observed tone and facial expression directly support option A.",
                    "relied_on": [{"time_s": 5.0, "modality": "face", "observation": "frown"}],
                }
            if req.task == "tqa_audit_v3":
                return _good_audit(_sample_valid_question(), demo_ok=True)
            if req.task == "tqa_rewrite_v3":
                q = _sample_valid_question()
                return {
                    "question": "Why does the woman in the blue vest pause and look downward after the man compliments her work?",
                    "options": [{"label": o["label"], "text": o["text"]} for o in q["options"]],
                    "evidence_demo": q["evidence_demo"],
                    "locator_type": ["person_appearance", "visible_action"],
                    "rationale": "Equalized distractor specificity",
                }
            raise AssertionError(f"Unexpected mock task: {req.task}")

        # Run real pipeline wiring with MockTeacher in temp dir ($0, no API, no live DB mutation)
        out_dir = self.tmp / "mock_pilot_run"
        report = v3_cli.run_pilot_pipeline(
            self.cfg,
            teacher_factory=lambda _cfg: MockTeacher(responder),
            batch_id="mock_pilot",
            plan_override=mini_plan,
            out_dir_override=out_dir,
            registry_db_override=self.reg.db_path,
            skip_quota_probe=True,
        )
        self.assertIsNone(report["stop_reason"])
        self.assertEqual(report["released_unfinished_units"], [])
        self.assertEqual(report["stats"]["decided_items"], len(p2_units))
        self.assertEqual(report["stats"]["valid_total"], len(p2_units))
        self.assertEqual(report["stats"]["repaired_decided_items"], 1)
        self.assertEqual(report["stats"]["repair_succeeded"], 1)
        self.assertEqual(report["export_summary"]["n_rlvr_candidates"], len(p2_units))
        self.assertEqual(report["export_summary"]["n_sft_candidates"], len(p2_units))
        self.assertTrue((out_dir / "pilot_stats.json").exists())
        self.assertTrue((out_dir / "export" / "rlvr_candidates.jsonl").exists())
        self.assertTrue((out_dir / "export" / "sft_candidates.jsonl").exists())
        self.assertTrue((out_dir / "export" / "qonly_rejected_audit_sample.jsonl").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

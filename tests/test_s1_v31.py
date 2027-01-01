"""Offline Unit Test Suite for TQA V3.1 S1 Verification Mechanism (Task 03).

Covers all 10 mandatory requirements with ZERO paid API calls:
  1. Deterministic permutation & bijection validity.
  2. Strict derangement between run 0 and run 1 (every option changes position).
  3. Gold mapping & round-trip identity recovery.
  4. Strict Q-only input isolation (no Gold, Evidence, Demo, Role, Transcript, or Media).
  5. All 3-state gate branches including conflicts (REJECT / UNCERTAIN / CLEAR).
  6. API errors, parse errors, and internal permutation errors separated from quality states.
  7. Caching & checkpoint/resume (+ identical permutation sequence shared across A1 & A3).
  8. Exhaustive state-space coverage (all 64 valid 2-run combinations covered with zero gaps).
  9. Neither UNCERTAIN nor CLEAR can bypass downstream S3/S4/Demo verification.
 10. Original V3 default verify.py behavior remains untouched (verified alongside test_v3_offline.py).
"""
from __future__ import annotations

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp.schemas import load_schema, schema_errors  # noqa: E402
from rsi_mvp.teacher import Caller, MockTeacher, TeacherError  # noqa: E402
from rsi_mvp.v3.s1_v31 import (  # noqa: E402
    ALL_ANSWERABILITY_LABELS,
    LABELS,
    PermutationIntegrityError,
    SHORTCUT_LABELS,
    apply_option_permutation,
    assert_valid_bijection,
    build_qonly_prompt_payload,
    decide_s1_v31,
    generate_deranged_permutations,
    is_derangement,
    load_raw_records,
    map_prediction_to_orig,
    run_2x2_ablation,
    write_ablation_outputs,
)
from rsi_mvp.v3.verify import decide_v3, opt_text, precheck_s0  # noqa: E402


def _make_sample_item(qa_id: str = "tqa3-val10-0065-q1", gold: str = "B") -> dict:
    return {
        "qa_id": qa_id,
        "dialogue_id": 65,
        "stratum": "emotion",
        "q": {
            "qid": "q1",
            "primary_skill": "emotion",
            "skills": ["emotion"],
            "question_mechanism": "causal_swap",
            "question": "In the middle of the scene, what explains the woman's immediate reply?",
            "options": [
                {"label": "A", "text": "OPT_TEXT_ALPHA_UNIQUE", "role": "wrong_time"},
                {"label": "B", "text": "OPT_TEXT_BETA_GOLD_UNIQUE", "role": "correct"},
                {"label": "C", "text": "OPT_TEXT_GAMMA_UNIQUE", "role": "wrong_mind"},
                {"label": "D", "text": "OPT_TEXT_DELTA_UNIQUE", "role": "wrong_cause"},
            ],
            "answer": gold,
            "evidence": [
                {"id": "e1", "utt": 5, "modality": "speech_content", "clip_time_s": 0.5, "observation": "SECRET_EVIDENCE_CLAIM_ONE"},
                {"id": "e2", "utt": 6, "modality": "face", "clip_time_s": 1.2, "observation": "SECRET_EVIDENCE_CLAIM_TWO"},
            ],
            "evidence_demo": "SECRET_EVIDENCE_DEMO_TEXT",
            "gap_dependency": False,
        },
        "verification": {
            "text_qonly": [
                {"run": 0, "answer": gold, "confidence": "medium", "correct": True, "reason": "hist_r0"},
                {"run": 1, "answer": gold, "confidence": "medium", "correct": True, "reason": "hist_r1"},
            ]
        },
        "decision": {"qa_hard": ["shortcut:question_options_only"]},
    }


class TestS1V31Offline(unittest.TestCase):
    def setUp(self) -> None:
        self.prompts_dir = ROOT / "prompts"
        self.schemas_dir = ROOT / "schemas"
        self.item = _make_sample_item()
        self.q = self.item["q"]

    # 1. Deterministic permutation & bijection validity
    def test_01_permutation_determinism_and_bijection(self) -> None:
        seed_a, perms_a = generate_deranged_permutations(20261208, "tqa3-val10-0065-q1", n_runs=2)
        seed_b, perms_b = generate_deranged_permutations(20261208, "tqa3-val10-0065-q1", n_runs=2)
        self.assertEqual(seed_a, seed_b)
        self.assertEqual(perms_a, perms_b)
        for p in perms_a:
            assert_valid_bijection(p)

        # Invalid bijection must raise PermutationIntegrityError
        with self.assertRaises(PermutationIntegrityError):
            assert_valid_bijection({"A": "A", "B": "A", "C": "C", "D": "D"})

    # 2. Strict derangement between run 0 and run 1 across many items
    def test_02_strict_derangement_all_positions_differ(self) -> None:
        for i in range(50):
            _, perms = generate_deranged_permutations(20261208, f"qa-{i:04d}", n_runs=2)
            self.assertTrue(is_derangement(perms[0], perms[1]))
            for label in LABELS:
                self.assertNotEqual(perms[0][label], perms[1][label])

    # 3. Gold mapping & round-trip recovery
    def test_03_gold_mapping_and_roundtrip_recovery(self) -> None:
        _, perms = generate_deranged_permutations(20261208, self.item["qa_id"], n_runs=2)
        for p in perms:
            bundle = apply_option_permutation(self.q, p)
            gold_shown = bundle["gold_shown"]
            # Displayed text at gold_shown must equal original gold text
            self.assertEqual(bundle["shown_texts"][gold_shown], opt_text(self.q, "B"))
            # Mapping gold_shown back recovers original "B" and correct=True
            mapped, corr = map_prediction_to_orig(self.q, bundle, gold_shown)
            self.assertEqual(mapped, "B")
            self.assertTrue(corr)
            # Every other displayed label recovers a non-gold original option and correct=False
            for lbl in LABELS:
                if lbl == gold_shown:
                    continue
                m_other, c_other = map_prediction_to_orig(self.q, bundle, lbl)
                self.assertNotEqual(m_other, "B")
                self.assertFalse(c_other)
                self.assertEqual(opt_text(self.q, m_other), bundle["shown_texts"][lbl])
            # Corrupted bundle triggers PermutationIntegrityError (never silently miscounted)
            bad_bundle = {**bundle, "shown_texts": {**bundle["shown_texts"], gold_shown: "CORRUPTED"}}
            with self.assertRaises(PermutationIntegrityError):
                map_prediction_to_orig(self.q, bad_bundle, gold_shown)

    # 4. Strict Q-only input isolation (no Gold, Evidence, Demo, Role, Transcript, or Media)
    def test_04_qonly_input_isolation_zero_leak(self) -> None:
        _, perms = generate_deranged_permutations(20261208, self.item["qa_id"], n_runs=2)
        bundle = apply_option_permutation(self.q, perms[0])
        for pname in ("gdqa_text_v1", "gdqa_text_v31"):
            sys_txt, usr_txt, sch = build_qonly_prompt_payload(
                self.q, bundle, self.prompts_dir, self.schemas_dir, pname
            )
            combined = sys_txt + "\n" + usr_txt
            self.assertIn(self.q["question"], combined)
            for lbl in LABELS:
                self.assertIn(bundle["shown_texts"][lbl], combined)
            # Forbidden leakage strings must NEVER appear
            for secret in (
                "SECRET_EVIDENCE_CLAIM_ONE",
                "SECRET_EVIDENCE_CLAIM_TWO",
                "SECRET_EVIDENCE_DEMO_TEXT",
                "wrong_time",
                "wrong_mind",
                "wrong_cause",
                "causal_swap",
                "Intended answer",
                "Transcript:",
            ):
                self.assertNotIn(secret, combined)
            self.assertIsInstance(sch, dict)

        # Verify v31 schema validates clean payload and rejects extra/invalid fields
        v31_sch = load_schema(str(self.schemas_dir), "gdqa_text_v31")
        valid_payload = {
            "answerability": "option_shortcut",
            "best_guess": "A",
            "eliminated_options": ["C", "D"],
            "reason": "Two options are clearly off-moment leaving a binary contrast.",
        }
        self.assertEqual(schema_errors(v31_sch, valid_payload), [])
        self.assertNotEqual(schema_errors(v31_sch, {**valid_payload, "confidence": "high"}), [])

    # 5. Three-state gate branches including conflicts
    def test_05_three_state_gate_all_branches_and_conflicts(self) -> None:
        # REJECT: 2/2 hits + >=1 shortcut
        r = decide_s1_v31([
            {"correct": True, "answerability": "option_shortcut"},
            {"correct": True, "answerability": "prior_guess"},
        ])
        self.assertEqual(r["s1_state"], "REJECT")
        self.assertTrue(r["short_circuit"])
        self.assertIn("shortcut:question_options_only", r["qa_hard"])

        # UNCERTAIN U1: 2/2 hits + 0 shortcut (prevents masking real shortcut as insufficient_video_needed)
        u1 = decide_s1_v31([
            {"correct": True, "answerability": "insufficient_video_needed"},
            {"correct": True, "answerability": "insufficient_video_needed"},
        ])
        self.assertEqual(u1["s1_state"], "UNCERTAIN")
        self.assertFalse(u1["short_circuit"])
        self.assertTrue(u1["requires_video_dependency_check"])
        self.assertFalse(u1["can_directly_export"])

        # UNCERTAIN U2: 1/2 hit + conflict (shortcut vs video_needed)
        u2 = decide_s1_v31([
            {"correct": True, "answerability": "option_shortcut"},
            {"correct": False, "answerability": "insufficient_video_needed"},
        ])
        self.assertEqual(u2["s1_state"], "UNCERTAIN")
        self.assertFalse(u2["can_directly_export"])

        # UNCERTAIN U3: 0/2 hits + misleading shortcut claim
        u3 = decide_s1_v31([
            {"correct": False, "answerability": "text_sufficient"},
            {"correct": False, "answerability": "prior_guess"},
        ])
        self.assertEqual(u3["s1_state"], "UNCERTAIN")

        # CLEAR C1: 0/2 hits + no shortcut
        c1 = decide_s1_v31([
            {"correct": False, "answerability": "prior_guess"},
            {"correct": False, "answerability": "insufficient_video_needed"},
        ])
        self.assertEqual(c1["s1_state"], "CLEAR")
        self.assertEqual(c1["qa_review"], [])
        self.assertFalse(c1["can_directly_export"])

        # CLEAR C2: 1/2 lucky hit + both insufficient_video_needed
        c2 = decide_s1_v31([
            {"correct": True, "answerability": "insufficient_video_needed"},
            {"correct": False, "answerability": "insufficient_video_needed"},
        ])
        self.assertEqual(c2["s1_state"], "CLEAR")
        self.assertIn("shortcut:s1_single_guess_hit", c2["qa_review"])
        self.assertFalse(c2["can_directly_export"])

    # 6. API errors, parse errors, and internal errors never count as quality states
    def test_06_execution_and_parse_errors_isolated_from_quality(self) -> None:
        for err_state in ("INCOMPLETE_CALL", "PARSE_ERROR", "INTERNAL_ERROR"):
            res = decide_s1_v31([], exec_error=err_state)
            self.assertEqual(res["s1_state"], err_state)
            self.assertIn("verify:incomplete", res["qa_hard"])
            self.assertFalse(res["can_directly_export"])

        res_partial = decide_s1_v31([
            {"correct": False, "answerability": "insufficient_video_needed"},
            {"exec_error": "PARSE_ERROR"},
        ])
        self.assertEqual(res_partial["s1_state"], "PARSE_ERROR")
        self.assertIn("verify:incomplete", res_partial["qa_hard"])

        # Real MockTeacher raising TeacherError & returning bad JSON inside ablation runner
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            call_count = {"n": 0}

            def flaky_responder(req):
                call_count["n"] += 1
                if req.item_id.endswith(":r0"):
                    raise TeacherError("simulated timeout", retryable=False, kind="timeout")
                return "NOT VALID JSON {"

            caller = Caller(
                MockTeacher(flaky_responder),
                tmp / "cache",
                tmp / "err.jsonl",
                tmp / "req.jsonl",
                max_attempts=1,
                backoff_s=0.0,
            )
            raw = run_2x2_ablation(
                [self.item],
                caller=caller,
                model="mock",
                prompts_dir=self.prompts_dir,
                schemas_dir=self.schemas_dir,
                out_dir=tmp / "out",
                arms=("A2",),
            )
            self.assertEqual(raw[f"A2:{self.item['qa_id']}:r0"]["exec_error"], "INCOMPLETE_CALL")
            self.assertEqual(raw[f"A2:{self.item['qa_id']}:r1"]["exec_error"], "PARSE_ERROR")

    # 7. Caching, checkpoint/resume, and shared A1/A3 permutation sequence
    def test_07_cache_resume_and_shared_a1_a3_permutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "exp"
            seen_requests = []

            def responder(req):
                seen_requests.append(req)
                self.assertEqual(req.media, [])  # Zero media ever passed!
                if "answerability" in req.user:
                    return {
                        "answerability": "insufficient_video_needed",
                        "best_guess": "A",
                        "eliminated_options": [],
                        "reason": "Video cues are required to answer this question.",
                    }
                return {"answer": "A", "confidence": "low", "reason": "guess"}

            caller = Caller(
                MockTeacher(responder),
                out_dir / "_cache",
                out_dir / "_err.jsonl",
                out_dir / "_req.jsonl",
                max_attempts=1,
                backoff_s=0.0,
            )

            # First run: all 4 arms on 1 item -> A0 reused (0 calls), A1/A2/A3 = 6 calls
            raw1 = run_2x2_ablation(
                [self.item],
                caller=caller,
                model="mock",
                prompts_dir=self.prompts_dir,
                schemas_dir=self.schemas_dir,
                out_dir=out_dir,
                base_seed=20261208,
                arms=("A0", "A1", "A2", "A3"),
            )
            self.assertEqual(len(seen_requests), 6)
            # A1 and A3 MUST use the exact same shown_to_orig for r0 and r1
            self.assertEqual(raw1[f"A1:{self.item['qa_id']}:r0"]["shown_to_orig"], raw1[f"A3:{self.item['qa_id']}:r0"]["shown_to_orig"])
            self.assertEqual(raw1[f"A1:{self.item['qa_id']}:r1"]["shown_to_orig"], raw1[f"A3:{self.item['qa_id']}:r1"]["shown_to_orig"])
            self.assertTrue(
                is_derangement(
                    raw1[f"A3:{self.item['qa_id']}:r0"]["shown_to_orig"],
                    raw1[f"A3:{self.item['qa_id']}:r1"]["shown_to_orig"],
                )
            )

            # Second run (resume): 0 new API calls!
            raw2 = run_2x2_ablation(
                [self.item],
                caller=caller,
                model="mock",
                prompts_dir=self.prompts_dir,
                schemas_dir=self.schemas_dir,
                out_dir=out_dir,
                base_seed=20261208,
                arms=("A0", "A1", "A2", "A3"),
            )
            self.assertEqual(len(seen_requests), 6)
            self.assertEqual(len(raw2), 8)

            # Verify blind review pack contains zero gold / predictions / gate states
            write_ablation_outputs([self.item], raw2, out_dir)
            blind_txt = (out_dir / "s1_human_blind_review.jsonl").read_text(encoding="utf-8")
            blind_rec = json.loads(blind_txt.splitlines()[0])
            self.assertNotIn("answer", blind_rec)
            self.assertNotIn("gold", blind_rec)
            self.assertNotIn("s1_state", blind_rec)
            self.assertEqual(blind_rec["human_review"]["status"], "pending")

    # 8. Exhaustive coverage of all 64 valid 2-run state combinations
    def test_08_exhaustive_64_state_combinations_covered(self) -> None:
        counts = {"REJECT": 0, "UNCERTAIN": 0, "CLEAR": 0}
        for c0, a0, c1, a1 in itertools.product(
            (False, True), ALL_ANSWERABILITY_LABELS, (False, True), ALL_ANSWERABILITY_LABELS
        ):
            res = decide_s1_v31([
                {"correct": c0, "answerability": a0},
                {"correct": c1, "answerability": a1},
            ])
            st = res["s1_state"]
            self.assertIn(st, counts)
            counts[st] += 1
            # Invariants
            if c0 and c1 and (a0 in SHORTCUT_LABELS or a1 in SHORTCUT_LABELS):
                self.assertEqual(st, "REJECT")
            if c0 and c1:
                self.assertNotEqual(st, "CLEAR")
            self.assertFalse(res["can_directly_export"])

        self.assertEqual(sum(counts.values()), 64)
        self.assertEqual(counts, {"REJECT": 12, "UNCERTAIN": 46, "CLEAR": 6})

    # 9. Neither UNCERTAIN nor CLEAR can bypass downstream S3/S4/Demo verification
    def test_09_uncertain_and_clear_cannot_bypass_downstream_verification(self) -> None:
        pre = precheck_s0(self.q, speaker_names=set())
        # Even if S1 is CLEAR (0/2 hits), missing S3/S4 MUST fail decide_v3!
        ver_s1_only = {
            "text_qonly": [
                {"run": 0, "answer": "A", "confidence": "low", "correct": False},
                {"run": 1, "answer": "C", "confidence": "low", "correct": False},
            ]
        }
        dec_no_video = decide_v3(self.q, pre, ver_s1_only)
        self.assertFalse(dec_no_video["qa_verified"])
        self.assertFalse(dec_no_video["eligible_for_rl"])
        self.assertFalse(dec_no_video["eligible_for_sft"])
        self.assertIn("verify:incomplete", dec_no_video["qa_hard"])

        # Even if S1 is CLEAR and S3 passes, S4 unsupported claim MUST reject!
        ver_s4_fail = {
            **ver_s1_only,
            "student_blind": {"anchor": "unique", "answer": "B", "other_defensible_options": [], "answerable_from_video": True},
            "audit": {
                "claims": [{"id": "e1", "verdict": "supported"}, {"id": "e2", "verdict": "unsupported"}],
                "distractor_checks": [],
                "identity_consistent": "yes",
                "answer_unique": "yes",
                "requires_gap_info": "no",
                "requires_show_knowledge": "no",
                "tests": "cross_utterance_tom",
                "atoms_primary_judged": "emotion",
                "atoms_skills_judged": ["emotion"],
                "skill_match": "yes",
                "demo_audit": {"faithful_to_video": "yes", "supports_answer": "yes", "no_hallucinated_cue": "yes", "concise_and_clean": "yes"},
            },
        }
        dec_s4_fail = decide_v3(self.q, pre, ver_s4_fail)
        self.assertFalse(dec_s4_fail["qa_verified"])
        self.assertIn("evidence:claim_unsupported", dec_s4_fail["qa_hard"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

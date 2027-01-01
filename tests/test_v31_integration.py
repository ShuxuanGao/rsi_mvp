"""Task 07A Integration & Replay Test Suite for Track B Pipeline V3.1 (ZERO API calls).

Covers all 12 mandatory integration requirements plus exact offline replay of the real
Task 01-05B `rewrite7` fixture asserting Task 06 B3 distribution:
  3 MACHINE_ELIGIBLE | 3 PENDING | 1 REJECT | 0 FINAL_ELIGIBLE
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from rsi_mvp.schemas import load_schema, schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, MockTeacher  # noqa: E402
from rsi_mvp.v3.config import load_v3_config  # noqa: E402
from rsi_mvp.v3.registry import VideoRegistry  # noqa: E402
from rsi_mvp.v3.v31_pipeline import (  # noqa: E402
    FrozenFieldMutationError,
    apply_evidence_repair_v31,
    decide_v31,
    diagnose_video_dependency_v31,
    filter_final_production_exports_v31,
    normalize_student_blind_v31,
    run_v31_verification,
)


def _sample_q() -> dict:
    return {
        "qid": "q1",
        "slot": 1,
        "opportunity_id": "d14:c1",
        "pair_id": None,
        "primary_skill": "emotion",
        "skills": ["emotion"],
        "question_mechanism": "mental_state_swap",
        "is_t3b_probe": False,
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
        "evidence_demo": "The woman in the blue vest raises both palms to interrupt him and immediately admits she was wrong for yelling earlier.",
        "modality_requirement": "visual_needed",
        "modality_reason": "Gesture and speech jointly show her intent.",
        "speakers_involved": ["woman in blue vest", "customer"],
        "gap_dependency": False,
        "card_entries": ["c1"],
        "anchor_utts": [2, 3],
    }


def _good_sb_v31(ans: str = "A", tpl_risk: str = "low") -> dict:
    return {
        "anchor": "unique",
        "anchor_time_s": 5.0,
        "answer": ans,
        "confidence": "high",
        "relied_on": [{"time_s": 5.0, "modality": "audio+visual", "observation": "She raises palms and apologizes."}],
        "reasoning_brief": "Clearly matches A.",
        "other_defensible_options": [],
        "answerable_from_video": True,
        "issues": [],
        "missing_in_text_qo": ["Her exact apology wording and calm open-palm gesture."],
        "strongest_distractor": "B",
        "video_distinction_vs_strongest_distractor": "She never mentions a phone call; she directly admits fault.",
        "template_shortcut_risk": tpl_risk,
        "template_shortcut_reason": "All options are plausible without watching the clip.",
    }


def _good_audit(q: dict, *, bad_claim: bool = False, bad_role: bool = False, bad_demo: bool = False) -> dict:
    claims = [
        {"id": e["id"], "verdict": ("unsupported" if (bad_claim and idx == 1) else "supported"), "note": "checked"}
        for idx, e in enumerate(q["evidence"])
    ]
    dchecks = [
        {"label": o["label"], "claimed_role": o["role"], "role_holds": ("no" if (bad_role and o["label"] == "B") else "yes"), "note": "checked"}
        for o in q["options"] if o["role"] != "correct"
    ]
    return {
        "claims": claims,
        "distractor_checks": dchecks,
        "identity_consistent": "yes",
        "answer_unique": "yes",
        "requires_gap_info": "no",
        "requires_show_knowledge": "no",
        "tests": "cross_utterance_tom",
        "n_independent_evidence": 2,
        "atoms_skills_judged": list(q["skills"]),
        "atoms_primary_judged": q["primary_skill"],
        "skill_match": "yes",
        "demo_audit": {
            "faithful_to_video": "no" if bad_demo else "yes",
            "supports_answer": "yes",
            "no_hallucinated_cue": "no" if bad_demo else "yes",
            "concise_and_clean": "yes",
            "issues": ["hallucinated cue"] if bad_demo else [],
        },
        "notes": "mock audit",
    }


class TestV31ProductionIntegration(unittest.TestCase):
    # 1. V3 default behavior preserved in config
    def test_01_v3_default_config_preserved(self) -> None:
        cfg = load_v3_config()
        self.assertEqual(cfg["verification"]["gate_version"], "v3")
        self.assertFalse(cfg["safety"]["enable_paid_api"])
        self.assertFalse(cfg["safety"]["enable_gpu"])
        self.assertTrue(cfg["verification"]["v31"]["require_human_approval_for_final_export"])

        # Validate new V3.1 schemas load cleanly
        sb_sch = load_schema(str(ROOT / "schemas"), "student_blind_v31")
        er_sch = load_schema(str(ROOT / "schemas"), "tqa_evidence_repair_v31")
        self.assertEqual(schema_errors(sb_sch, _good_sb_v31()), [])
        self.assertEqual(
            schema_errors(
                er_sch,
                {
                    "evidence": _sample_q()["evidence"],
                    "evidence_demo": _sample_q()["evidence_demo"],
                    "repair_rationale": "Verified strictly against clip frames.",
                },
            ),
            [],
        )

    # 2. V3.1 deranged option mapping & clean MACHINE_ELIGIBLE flow
    def test_02_v31_option_mapping_and_state_flow(self) -> None:
        q = _sample_q()
        seen_perms = []

        def mock_qonly(_qq, bundle, r_idx):
            seen_perms.append(bundle["shown_to_orig"])
            # Pick a non-gold displayed option
            wrong_shown = next(l for l in "ABCD" if l != bundle["gold_shown"])
            return {
                "answerability": "insufficient_video_needed",
                "best_guess": wrong_shown,
                "eliminated_options": [],
                "reason": "Video cues are required.",
            }

        res = run_v31_verification(
            q,
            qa_id="tqa3-int-0001-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=mock_qonly,
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: _good_sb_v31("A"),
            call_audit=lambda cur_q: _good_audit(cur_q),
        )
        self.assertEqual(len(seen_perms), 2)
        self.assertTrue(all(seen_perms[0][k] != seen_perms[1][k] for k in "ABCD"))
        self.assertEqual(res["decision"]["s1_state"], "CLEAR")
        self.assertEqual(res["decision"]["video_dependency_status"], "VIDEO_SUPPORTED")
        self.assertEqual(res["decision"]["final_status"], "MACHINE_ELIGIBLE")
        self.assertFalse(res["decision"]["eligible_for_final_export"])

    # 3. UNCERTAIN cannot bypass video dependency verification (missing or legacy S3 -> PENDING)
    def test_03_uncertain_cannot_bypass_video_dependency(self) -> None:
        q = _sample_q()
        # Legacy S3 payload lacking V3.1 fields
        legacy_sb = {
            "anchor": "unique",
            "anchor_time_s": 5.0,
            "answer": "A",
            "confidence": "high",
            "relied_on": [],
            "reasoning_brief": "legacy",
            "other_defensible_options": [],
            "answerable_from_video": True,
            "issues": [],
        }

        def mock_qonly_uncertain(_qq, bundle, r_idx):
            # 1/2 hit with prior_guess -> UNCERTAIN
            pick = bundle["gold_shown"] if r_idx == 0 else next(l for l in "ABCD" if l != bundle["gold_shown"])
            return {"answerability": "prior_guess", "best_guess": pick, "eliminated_options": [], "reason": "prior"}

        res = run_v31_verification(
            q,
            qa_id="tqa3-int-0002-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=mock_qonly_uncertain,
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: legacy_sb,
            call_audit=lambda _q: (_ for _ in ()).throw(AssertionError("S4 must not run when VD is INCOMPLETE")),
        )
        self.assertEqual(res["decision"]["s1_state"], "UNCERTAIN")
        self.assertEqual(res["decision"]["video_dependency_status"], "INCOMPLETE")
        self.assertEqual(res["decision"]["final_status"], "PENDING")

    # 4. SHORTCUT_RISK never triggers Evidence Repair
    def test_04_shortcut_risk_never_triggers_evidence_repair(self) -> None:
        q = _sample_q()
        repair_calls = {"n": 0}

        def mock_qonly_2of2_prior(_qq, bundle, r_idx):
            return {"answerability": "prior_guess", "best_guess": bundle["gold_shown"], "eliminated_options": [], "reason": "trope"}

        def fail_repair(_q, _fb):
            repair_calls["n"] += 1
            raise AssertionError("Evidence Repair MUST NOT be called on SHORTCUT_RISK!")

        res = run_v31_verification(
            q,
            qa_id="tqa3-int-0003-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=mock_qonly_2of2_prior,
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: _good_sb_v31("A", tpl_risk="moderate"),
            call_audit=lambda cur_q: _good_audit(cur_q, bad_claim=True),
            call_evidence_repair=fail_repair,
        )
        self.assertEqual(res["decision"]["video_dependency_status"], "SHORTCUT_RISK")
        self.assertEqual(res["decision"]["final_status"], "PENDING")
        self.assertEqual(repair_calls["n"], 0)

    # 5. Evidence Repair cannot mutate frozen fields
    def test_05_evidence_repair_frozen_fields_guard(self) -> None:
        q = _sample_q()
        with self.assertRaises(FrozenFieldMutationError):
            apply_evidence_repair_v31(
                q,
                {
                    "question": "MUTATED QUESTION",
                    "evidence": q["evidence"],
                    "evidence_demo": q["evidence_demo"],
                    "repair_rationale": "illegal mutation",
                },
            )
        repaired_q, diff = apply_evidence_repair_v31(
            q,
            {
                "evidence": [
                    q["evidence"][0],
                    {"id": "e2", "utt": 2, "modality": "gesture_body", "clip_time_s": 0.6, "observation": "She lifts both open palms calmly."},
                ],
                "evidence_demo": q["evidence_demo"],
                "repair_rationale": "Updated e2 timestamp and phrasing.",
            },
        )
        for f in ("question", "options", "answer", "primary_skill", "skills", "question_mechanism"):
            self.assertEqual(repaired_q[f], q[f])
        self.assertFalse(diff["evidence_demo_changed"])
        self.assertEqual([d["action"] for d in diff["evidence_diffs"]], ["unchanged", "modified"])

    # 6. Post-repair mandatory re-verification & no auto second repair on failure
    def test_06_repair_reverification_and_no_second_repair_loop(self) -> None:
        q = _sample_q()
        counts = {"audit": 0, "repair": 0}

        def mock_qonly(_qq, bundle, r_idx):
            wrong = next(l for l in "ABCD" if l != bundle["gold_shown"])
            return {"answerability": "insufficient_video_needed", "best_guess": wrong, "eliminated_options": [], "reason": "need video"}

        def mock_audit(cur_q):
            counts["audit"] += 1
            # Fail both before AND after repair to verify hard stop with max 1 repair!
            return _good_audit(cur_q, bad_claim=True)

        def mock_repair(cur_q, fb):
            counts["repair"] += 1
            self.assertIn("e2", fb)
            return {
                "evidence": cur_q["evidence"],
                "evidence_demo": cur_q["evidence_demo"],
                "repair_rationale": "attempted single repair",
            }

        res = run_v31_verification(
            q,
            qa_id="tqa3-int-0004-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=mock_qonly,
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: _good_sb_v31("A"),
            call_audit=mock_audit,
            call_evidence_repair=mock_repair,
        )
        self.assertEqual(counts["repair"], 1)
        self.assertEqual(counts["audit"], 2)  # 1 initial + 1 mandatory independent re-audit
        self.assertEqual(res["decision"]["final_status"], "REJECT")

    # 7. Unresolved distractor-role conflict blocks direct admission (PENDING, never silently dropped)
    def test_07_unresolved_distractor_role_conflict_stays_pending(self) -> None:
        q = _sample_q()
        res = run_v31_verification(
            q,
            qa_id="tqa3-int-0005-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=lambda _qq, b, i: {"answerability": "insufficient_video_needed", "best_guess": next(l for l in "ABCD" if l != b["gold_shown"]), "eliminated_options": [], "reason": "need video"},
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: _good_sb_v31("A"),
            call_audit=lambda cur_q: _good_audit(cur_q, bad_role=True),
        )
        self.assertEqual(res["decision"]["final_status"], "PENDING")
        self.assertIn("distractor:role_does_not_hold", res["decision"]["qa_review"])
        self.assertIn("conflict:distractor_role_does_not_hold", res["decision"]["pending_reasons"])

    # 8. Parse failure, API failure, and missing results never count as pass
    def test_08_parse_api_and_missing_failures_never_pass(self) -> None:
        q = _sample_q()
        res_api = run_v31_verification(
            q,
            qa_id="tqa3-int-0006a-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=lambda _qq, b, i: (_ for _ in ()).throw(CallFailed("timeout", "timeout", 2)),
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: {},
            call_audit=lambda _q: {},
        )
        self.assertEqual(res_api["decision"]["final_status"], "INCOMPLETE_CALL")
        self.assertFalse(res_api["decision"]["qa_verified"])

        res_parse = run_v31_verification(
            q,
            qa_id="tqa3-int-0006b-q1",
            speaker_names=set(),
            existing_same_dialogue_sigs=[],
            call_qonly_v31=lambda _qq, b, i: (_ for _ in ()).throw(CallFailed("bad json", "invalid_json", 2)),
            call_transcript_ablation=lambda _q, i: {},
            call_student_blind_v31=lambda _q: {},
            call_audit=lambda _q: {},
        )
        self.assertEqual(res_parse["decision"]["final_status"], "PARSE_ERROR")
        self.assertFalse(res_parse["decision"]["qa_verified"])

    # 9. Stage-level checkpoint & resume skips completed stages without duplicate calls
    def test_09_checkpoint_and_resume_skips_completed_stages(self) -> None:
        q = _sample_q()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.json"
            calls = {"qonly": 0, "blind": 0, "audit": 0}

            def mock_qonly(_qq, b, i):
                calls["qonly"] += 1
                return {"answerability": "insufficient_video_needed", "best_guess": next(l for l in "ABCD" if l != b["gold_shown"]), "eliminated_options": [], "reason": "need video"}

            def mock_blind(_qq):
                calls["blind"] += 1
                return _good_sb_v31("A")

            # First run fails at S4 with transient API error
            res1 = run_v31_verification(
                q,
                qa_id="tqa3-int-0007-q1",
                speaker_names=set(),
                existing_same_dialogue_sigs=[],
                call_qonly_v31=mock_qonly,
                call_transcript_ablation=lambda _q, i: {},
                call_student_blind_v31=mock_blind,
                call_audit=lambda _q: (_ for _ in ()).throw(CallFailed("503", "api", 2)),
                checkpoint_path=ckpt,
            )
            self.assertEqual(res1["decision"]["final_status"], "INCOMPLETE_CALL")
            self.assertEqual(calls, {"qonly": 2, "blind": 1, "audit": 0})

            # Resume: S1 and S3 MUST be reused from checkpoint; only S4 runs!
            def mock_audit_ok(cur_q):
                calls["audit"] += 1
                return _good_audit(cur_q)

            res2 = run_v31_verification(
                q,
                qa_id="tqa3-int-0007-q1",
                speaker_names=set(),
                existing_same_dialogue_sigs=[],
                call_qonly_v31=mock_qonly,
                call_transcript_ablation=lambda _q, i: {},
                call_student_blind_v31=mock_blind,
                call_audit=mock_audit_ok,
                checkpoint_path=ckpt,
            )
            self.assertEqual(res2["decision"]["final_status"], "MACHINE_ELIGIBLE")
            self.assertEqual(calls, {"qonly": 2, "blind": 1, "audit": 1})

    # 10. Legacy student_blind_v2 schema compatibility
    def test_10_legacy_s3_schema_backward_compatibility(self) -> None:
        legacy = {"anchor": "unique", "anchor_time_s": 10, "answer": "A", "confidence": "high", "relied_on": [], "reasoning_brief": "ok", "other_defensible_options": [], "answerable_from_video": True, "issues": []}
        norm = normalize_student_blind_v31(legacy)
        self.assertFalse(norm["v31_fields_present"])
        self.assertEqual(norm["template_shortcut_risk"], "unknown")
        # For S1 CLEAR, legacy S3 still resolves cleanly to VIDEO_SUPPORTED
        vd = diagnose_video_dependency_v31(
            [{"correct": False, "answerability": "insufficient_video_needed"}, {"correct": False, "answerability": "insufficient_video_needed"}],
            {"s1_state": "CLEAR"},
            legacy,
            "A",
        )
        self.assertEqual(vd["status"], "VIDEO_SUPPORTED")

    # 11 & 12. V3 / V3.1 version switch, rollback, and human-approval export gate in tqa_v3.py
    def test_11_version_switch_rollback_and_human_export_gate(self) -> None:
        import tqa_v3 as v3_cli

        cfg_base = load_v3_config()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reg = VideoRegistry(tmp / "reg.sqlite", cfg_base)
            try:
                reg.build_from_mintrec(compute_existing_video_sha=False)
                avail = {u["unit_id"]: u for u in reg.query_units("reservation_status = 'available'")}
                dry = json.loads((ROOT / "outputs/tqa_v3/pilot_plan_dryrun.json").read_text(encoding="utf-8"))
                picked = next(
                    it for it in dry["items"]
                    if it["unit_id"] in avail and it.get("opportunities_preview") and avail[it["unit_id"]].get("rendered_video_path") and (ROOT / avail[it["unit_id"]]["rendered_video_path"]).exists()
                )
                mini_plan = {"items": [{**picked, "max_q": 1, "is_t3b_probe": False}]}

                def v31_responder(req):
                    if req.task == "tqa_generate_v3":
                        return {"questions": [_sample_q()], "skipped": []}
                    if req.task == "gdqa_text_qonly":
                        # Pick whichever displayed letter does NOT hold the gold text
                        guess = next(
                            lbl for lbl in "ABCD"
                            if f"{lbl}) To accept fault" not in req.user
                        )
                        return {"answerability": "insufficient_video_needed", "best_guess": guess, "eliminated_options": [], "reason": "Video cues are required."}
                    if req.task == "student_blind":
                        return _good_sb_v31("A")
                    if req.task == "tqa_audit_v3" and req.stage == "S4_evidence_repair_v31":
                        q0 = _sample_q()
                        return {"evidence": q0["evidence"], "evidence_demo": q0["evidence_demo"], "repair_rationale": "repaired claim"}
                    if req.task == "tqa_audit_v3":
                        return _good_audit(_sample_q())
                    raise AssertionError(f"Unexpected task {req.task}/{req.stage}")

                # Switch to v3.1
                cfg_v31 = copy.deepcopy(cfg_base)
                cfg_v31["verification"]["gate_version"] = "v3.1"
                rep_v31 = v3_cli.run_pilot_pipeline(
                    cfg_v31,
                    teacher_factory=lambda _c: MockTeacher(v31_responder),
                    batch_id="mock_v31",
                    plan_override=mini_plan,
                    out_dir_override=tmp / "out_v31",
                    registry_db_override=reg.db_path,
                    skip_quota_probe=True,
                )
                self.assertEqual(rep_v31["gate_version"], "v3.1")
                # Machine-eligible item MUST NOT auto-export to final RLVR/SFT before human approval!
                self.assertEqual(rep_v31["export_summary"]["n_rlvr_candidates"], 0)
                self.assertEqual(rep_v31["export_summary"]["n_sft_candidates"], 0)
                mc = (tmp / "out_v31" / "export" / "v31_machine_candidates.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(mc), 1, f"rep_v31={rep_v31}")
                self.assertEqual(json.loads(mc[0])["final_status"], "MACHINE_ELIGIBLE")
            finally:
                reg.close()

        # Verify filter_final_production_exports_v31 only passes human-approved FINAL_ELIGIBLE
        items = [
            {"qa_id": "m1", "decision": {"final_status": "MACHINE_ELIGIBLE", "eligible_for_final_export": False, "human_review_status": "pending"}},
            {"qa_id": "f1", "decision": {"final_status": "FINAL_ELIGIBLE", "eligible_for_final_export": True, "human_review_status": "approved"}},
        ]
        self.assertEqual([x["qa_id"] for x in filter_final_production_exports_v31(items)], ["f1"])

    # 13. Real offline fixture replay: MUST reproduce Task 06 B3 (3 MACHINE_ELIGIBLE, 3 PENDING, 1 REJECT, 0 FINAL_ELIGIBLE)
    def test_12_real_rewrite7_fixture_reproduces_task06_b3_distribution(self) -> None:
        exp = ROOT / "outputs/tqa_v3/experiments/gate_calibration_v31"
        rw7 = json.loads((ROOT / "outputs/tqa_v3/pilot_val10_rewrite7/verification_results_7.json").read_text(encoding="utf-8"))
        s1_raw = [json.loads(l) for l in (exp / "s1_ablation_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        vd1 = {x["qa_id"]: x for x in [json.loads(l) for l in (exp / "video_dependency_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
        vd2 = {x["qa_id"]: x for x in [json.loads(l) for l in (exp / "video_dependency_batch2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
        vd_all = {**vd1, **vd2}
        rep_raw = {x["qa_id"]: x for x in [json.loads(l) for l in (exp / "evidence_repair_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if x.get("repair_executed")}
        rev_raw = {x["qa_id"]: x for x in [json.loads(l) for l in (exp / "evidence_reverification.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}

        statuses: Counter[str] = Counter()
        per_item = {}

        for it in rw7:
            qa_id = it["qa_id"]
            a3_runs = sorted([x for x in s1_raw if x["qa_id"] == qa_id and x["arm"] == "A3"], key=lambda x: x["run_idx"])
            audit_calls = {"n": 0}

            def mock_qonly(_qq, bundle, r_idx, _runs=a3_runs):
                rec = _runs[r_idx]
                # Map recorded original-option prediction back into the current bundle's displayed label
                shown_guess = bundle["orig_to_shown"][rec["mapped_answer_orig"]]
                shown_elim = [bundle["orig_to_shown"][e] for e in (rec.get("mapped_eliminated_orig") or [])]
                return {
                    "answerability": rec["answerability"],
                    "best_guess": shown_guess,
                    "eliminated_options": shown_elim,
                    "reason": rec.get("reason", ""),
                }

            def mock_blind(_qq, _qid=qa_id, _base=it):
                sb = dict(_base["verification"]["student_blind"])
                if _qid in vd_all:
                    vdr = vd_all[_qid]["response"]
                    sb.update({
                        "missing_in_text_qo": vdr["missing_in_text_qo"],
                        "strongest_distractor": vdr["strongest_distractor"],
                        "video_distinction_vs_strongest_distractor": vdr["video_distinction_vs_strongest_distractor"],
                        "template_shortcut_risk": vdr["template_shortcut_risk"],
                        "template_shortcut_reason": vdr["template_shortcut_reason"],
                    })
                return sb

            def mock_audit(_qq, _qid=qa_id, _base=it, _ac=audit_calls):
                _ac["n"] += 1
                if _ac["n"] == 1:
                    return _base["verification"]["audit"]
                return rev_raw[_qid]["s4_audit"]

            def mock_repair(_qq, _fb, _qid=qa_id):
                rr = rep_raw[_qid]
                return {
                    "evidence": rr["repaired_evidence"],
                    "evidence_demo": rr["repaired_evidence_demo"],
                    "repair_rationale": rr["repair_rationale"],
                }

            res = run_v31_verification(
                it["q"],
                qa_id=qa_id,
                speaker_names=set(),
                existing_same_dialogue_sigs=[],
                call_qonly_v31=mock_qonly,
                call_transcript_ablation=lambda _q, i, _b=it: _b["verification"]["text_transcript"][i],
                call_student_blind_v31=mock_blind,
                call_audit=mock_audit,
                call_evidence_repair=mock_repair,
                run_transcript_ablation=bool(it["verification"].get("text_transcript")),
                base_seed=20261208,
                human_review_status="pending",
            )
            st = res["decision"]["final_status"]
            statuses[st] += 1
            per_item[qa_id] = st

        self.assertEqual(statuses["MACHINE_ELIGIBLE"], 3, f"per_item={per_item}")
        self.assertEqual(statuses["PENDING"], 3, f"per_item={per_item}")
        self.assertEqual(statuses["REJECT"], 1, f"per_item={per_item}")
        self.assertEqual(statuses["FINAL_ELIGIBLE"], 0, f"per_item={per_item}")
        self.assertEqual(
            per_item,
            {
                "tqa3-val10-0192-q1": "MACHINE_ELIGIBLE",
                "tqa3-val10-0823-q1": "MACHINE_ELIGIBLE",
                "tqa3-val10-0065-q1": "MACHINE_ELIGIBLE",
                "tqa3-val10-0101-q1": "PENDING",
                "tqa3-val10-0439-q1": "PENDING",
                "tqa3-val10-0016-q1": "PENDING",
                "tqa3-val10-0190-q1": "REJECT",
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

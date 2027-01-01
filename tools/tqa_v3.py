"""Track B Pipeline V3 CLI Driver (Offline-First, Paid API & GPU Strictly Gated).

Commands:
  python tools/tqa_v3.py init-registry            Build SQLite Video Registry + JSONL snapshot ($0)
  python tools/tqa_v3.py plan-pilot               Generate deterministic Pilot retrieval & card-reuse plan ($0)
  python tools/tqa_v3.py prepare-pilot            Run 2-fps fingerprint + render missing Pilot MP4s + verify assets (CPU, $0)
  python tools/tqa_v3.py fingerprint-patch        Run 2-fps short-clip fingerprint patch (CPU, $0)
  python tools/tqa_v3.py run-pilot [--approved]   Refused unless config enable_paid_api=true AND --approved
  python tools/tqa_v3.py run-student-pilot        Refused unless config enable_gpu=true
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, write_json  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.schemas import schema_errors  # noqa: E402
from rsi_mvp.teacher import (  # noqa: E402
    CallFailed,
    Caller,
    GeminiTeacher,
    Media,
    Request,
    TeacherError,
    now,
)
from rsi_mvp.v3 import load_atoms_ontology  # noqa: E402
from rsi_mvp.v3.budget import BudgetExceeded, GlobalBudgetLedger  # noqa: E402
from rsi_mvp.v3.config import (  # noqa: E402
    assert_gpu_allowed,
    assert_not_track_a,
    assert_paid_api_allowed,
    load_v3_config,
    resolve_path,
)
from rsi_mvp.v3.evidence_gate import MECHANISM_GUIDES, extract_opportunities  # noqa: E402
from rsi_mvp.v3.fingerprint import check_dialogue_2fps, load_intentbench_fps, sha256_file  # noqa: E402
from rsi_mvp.v3.pipeline import export_v3_datasets  # noqa: E402
from rsi_mvp.v3.registry import VideoRegistry  # noqa: E402
from rsi_mvp.v3.retrieval import plan_batch_retrieval  # noqa: E402
from rsi_mvp.v3.s1_v31 import build_qonly_prompt_payload  # noqa: E402
from rsi_mvp.v3.v31_pipeline import filter_final_production_exports_v31, run_v31_verification  # noqa: E402
from rsi_mvp.v3.verify import (  # noqa: E402
    content_words,
    opt_text,
    process_item_with_single_rewrite,
    summarize_attempts_stats,
)


# ------------------------------------------------------------------ Helpers
def _load_mintrec_by_did(cfg: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    by_did: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with resolve_path(cfg, cfg["paths"]["mintrec_csv"]).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                by_did[int(r["Dialogue_id"])].append(r)
    for v in by_did.values():
        v.sort(key=lambda r: int(r["Utterance_id"]))
    return dict(by_did)


def _format_transcript(rows: list[dict[str, Any]]) -> str:
    lines = []
    prev_end = None
    for r in rows:
        uid = int(r["Utterance_id"])
        s = float(r.get("start_s") or 0.0)
        e = float(r.get("end_s") or s)
        gap = 0.0 if prev_end is None else max(0.0, round(s - prev_end, 1))
        prev_end = e
        spk = (r.get("speaker_name") or "Speaker").strip()
        txt = (r.get("Text") or "").strip()
        lines.append(f"line {uid} | {s:.1f}-{e:.1f}s | gap={gap:.1f}s | {spk}: {txt}")
    return "\n".join(lines)


def _speaker_names_from_rows(rows: list[dict[str, Any]]) -> set[str]:
    out = set()
    for r in rows:
        n = (r.get("speaker_name") or "").strip()
        if n and "person" not in n.lower() and len(n) >= 3:
            out.add(n.lower())
    return out


def _load_historical_caches(cfg: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    h = cfg["paths"]["history_runs"]
    cards_by_did: dict[int, dict[str, Any]] = {}
    annot_by_did: dict[int, dict[str, Any]] = {}
    for rk in ("v1_pilot", "v1_scale_b01", "v2_batch_01", "v2_batch_02"):
        d = resolve_path(cfg, h[rk])
        if (d / "cards.jsonl").exists():
            for r in read_jsonl(d / "cards.jsonl"):
                cards_by_did[int(r["dialogue_id"])] = r["output"]
        if (d / "text_annot.jsonl").exists():
            for r in read_jsonl(d / "text_annot.jsonl"):
                annot_by_did[int(r["dialogue_id"])] = r["output"]
    return annot_by_did, cards_by_did


def render_dialogue_video(
    cfg: dict[str, Any],
    dialogue_id: int,
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Render concatenated dialogue MP4 (640x360, 25fps, 0.5s black gap, CRF 26) + JSON segment index."""
    assert_not_track_a(cfg, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"d{dialogue_id}.mp4"
    idx_path = out_dir / f"d{dialogue_id}.json"
    if mp4_path.exists() and idx_path.exists():
        idx = read_json(idx_path)
        sha = sha256_file(mp4_path)
        rel = str(mp4_path.relative_to(Path(cfg["_repo_root"]))).replace("\\", "/")
        return {"dialogue_id": dialogue_id, "rel_path": rel, "abs_path": str(mp4_path), "sha256": sha, "index": idx, "rendered": False}

    v = cfg["video"]
    mintrec_root = resolve_path(cfg, cfg["paths"]["mintrec_root"])
    norm = [
        "-vf",
        f"scale={v['width']}:{v['height']}:force_original_aspect_ratio=decrease,"
        f"pad={v['width']}:{v['height']}:(ow-iw)/2:(oh-ih)/2,fps={v['fps']},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(v["crf"]),
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "96k",
    ]
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        parts: list[Path] = []
        segs: list[dict[str, Any]] = []
        t = 0.0
        black = td / "black.mp4"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"color=black:s={v['width']}x{v['height']}:r={v['fps']}",
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-t", str(v["gap_s"]), *norm, "-shortest", str(black),
            ],
            check=True,
        )
        for i, r in enumerate(rows):
            src_clip = mintrec_root / r["video_dirs"] / r["video_file"]
            part = td / f"c{i:02d}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src_clip), *norm, str(part)], check=True)
            dur = float(
                subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(part)],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
            )
            if i > 0:
                parts.append(black)
                t += float(v["gap_s"])
            segs.append({"utt": int(r["Utterance_id"]), "start_s": round(t, 2), "end_s": round(t + dur, 2)})
            parts.append(part)
            t += dur
        list_txt = td / "list.txt"
        list_txt.write_text("".join(f"file '{x.as_posix()}'\n" for x in parts), encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(mp4_path)],
            check=True,
        )
    idx = {
        "dialogue_id": dialogue_id,
        "video": mp4_path.name,
        "duration_s": round(t, 2),
        "segments": segs,
        "note": "internal only; never sent to the Student or the student-condition verifier",
    }
    write_json(idx_path, idx)
    sha = sha256_file(mp4_path)
    rel = str(mp4_path.relative_to(Path(cfg["_repo_root"]))).replace("\\", "/")
    return {"dialogue_id": dialogue_id, "rel_path": rel, "abs_path": str(mp4_path), "sha256": sha, "index": idx, "rendered": True}


def _fp_worker(task: tuple[int, list[tuple[int, str, float]], str, float, int, float, str, str]) -> dict[str, Any]:
    did, clips, ib_dir, fps, hmax, cmae, siv, cache_p_s = task
    cache_p = Path(cache_p_s)
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    ib_fps = load_intentbench_fps(ib_dir)
    res = check_dialogue_2fps(
        did, clips, ib_fps,
        sample_fps=fps, hamming_max=hmax, colour_mae_max=cmae, sivbench_status=siv,
    )
    write_json(cache_p, res)
    return res


# ------------------------------------------------------------------ Network & Teacher Wiring
class V3NetBreaker:
    """Stops batch after `limit` consecutive connection/timeout failures."""

    def __init__(self, inner: Any, limit: int = 12):
        self.inner = inner
        self.name = inner.name
        self.limit = int(limit)
        self._lock = threading.Lock()
        self.streak = 0
        self.tripped = False

    def complete(self, req: Request):
        if self.tripped:
            raise TeacherError(f"network breaker open ({self.streak} consecutive errors)", retryable=False, kind="net_breaker")
        try:
            resp = self.inner.complete(req)
        except TeacherError as e:
            if e.kind in ("connection", "timeout"):
                with self._lock:
                    self.streak += 1
                    if self.streak >= self.limit:
                        self.tripped = True
            raise
        with self._lock:
            self.streak = 0
        return resp


def _resolve_api_key(tcfg: dict[str, Any]) -> str:
    primary = os.environ.get(tcfg.get("api_key_env", ""), "")
    if primary:
        return primary
    fb_env = tcfg.get("api_key_env_fallback", "")
    return os.environ.get(fb_env, "") if fb_env else ""


def _probe_gateway_quota(cfg: dict[str, Any]) -> dict[str, Any]:
    import httpx

    tcfg = cfg["teacher"]
    base_url = os.environ.get(tcfg["base_url_env"], "").rstrip("/")
    api_key = _resolve_api_key(tcfg)
    trust_env = tcfg.get("network_mode", "direct") != "direct"
    with httpx.Client(timeout=20, trust_env=trust_env) as c:
        r = c.get(f"{base_url}/v1/usage", headers={"Authorization": f"Bearer {api_key}"})
    if r.status_code != 200:
        raise RuntimeError(f"Gateway /v1/usage probe failed: HTTP {r.status_code}")
    data = r.json()
    rem = float((data.get("quota") or {}).get("remaining") or 0.0)
    floor = float(cfg["budget"]["min_quota_remaining_usd"])
    if rem < floor:
        raise BudgetExceeded(f"Gateway remaining quota ${rem:.2f} < floor ${floor:.2f}")
    return {"remaining_usd": rem, "floor_usd": floor, "status": 200}


def _build_real_teacher(cfg: dict[str, Any]) -> Any:
    import httpx

    tcfg = cfg["teacher"]
    base_url = os.environ.get(tcfg["base_url_env"], "")
    api_key = _resolve_api_key(tcfg)
    teacher = GeminiTeacher(
        base_url=base_url,
        api_key=api_key,
        api_root=tcfg.get("api_root", "/v1beta"),
        timeout_s=float(tcfg.get("timeout_s", 480)),
    )
    if tcfg.get("network_mode", "direct") == "direct":
        teacher._client.close()
        teacher._client = httpx.Client(timeout=float(tcfg.get("timeout_s", 480)), trust_env=False)
    limit = int(cfg["verification"].get("breaker_consecutive_net_errors", 12))
    return V3NetBreaker(teacher, limit=limit)


# ------------------------------------------------------------------ Pilot Execution Engine
def run_pilot_pipeline(
    cfg: dict[str, Any],
    *,
    teacher_factory: Callable[[dict[str, Any]], Any] | None = None,
    batch_id: str = "pilot",
    plan_override: dict[str, Any] | None = None,
    out_dir_override: Path | None = None,
    registry_db_override: Path | None = None,
    skip_quota_probe: bool = False,
) -> dict[str, Any]:
    """Run the complete V3 Pilot pipeline (generation -> S0..S4 cascade + 1x rewrite -> export).

    When called via CLI `run-pilot`, `assert_paid_api_allowed` is enforced BEFORE calling this.
    Tests can pass `teacher_factory` returning a `MockTeacher` and `skip_quota_probe=True` ($0).
    """
    out_root = resolve_path(cfg, cfg["paths"]["output_root"])
    run_out = Path(out_dir_override) if out_dir_override else (out_root / batch_id)
    assert_not_track_a(cfg, run_out)
    run_out.mkdir(parents=True, exist_ok=True)

    db_path = Path(registry_db_override) if registry_db_override else resolve_path(cfg, cfg["paths"]["registry_db"])
    plan_path = out_root / "pilot_plan_dryrun.json"
    plan = plan_override if plan_override is not None else read_json(plan_path)

    quota_info = None
    if not skip_quota_probe:
        quota_info = _probe_gateway_quota(cfg)

    bcfg = cfg["budget"]
    batch_b = bcfg["batches"].get(batch_id, bcfg["batches"]["pilot"])
    ledger_path = (run_out / "cost" / "global_ledger.jsonl") if out_dir_override else (resolve_path(cfg, cfg["paths"]["cost_dir"]) / "global_ledger.jsonl")
    ledger = GlobalBudgetLedger(
        ledger_path,
        batch_id=batch_id,
        global_max_list_usd=float(bcfg["global_max_list_usd"]),
        global_max_api_calls=int(bcfg["global_max_api_calls"]),
        batch_max_list_usd=float(batch_b["max_list_usd"]),
        batch_max_api_calls=int(batch_b["max_api_calls"]),
        price_in_per_m=float(bcfg["price_in_per_m"]),
        price_out_per_m=float(bcfg["price_out_per_m"]),
        derived_actual_ratio=float(bcfg["derived_actual_ratio_reference"]),
    )

    teacher = teacher_factory(cfg) if teacher_factory else _build_real_teacher(cfg)
    tcfg = cfg["teacher"]
    caller = Caller(
        teacher,
        cache_dir=run_out / "cache",
        error_log=run_out / "errors.jsonl",
        request_log=run_out / "requests.jsonl",
        max_attempts=int(tcfg.get("max_attempts", 2)),
        backoff_s=0.0 if teacher.name == "mock" else float(tcfg.get("backoff_s", 5.0)),
        use_cache=True,
        max_api_calls=int(batch_b["max_api_calls"]),
    )

    prompts_dir = ROOT / "prompts"
    schemas_dir = ROOT / "schemas"
    gate_version = str(cfg.get("verification", {}).get("gate_version", "v3")).lower()
    if gate_version not in ("v3", "v3.1"):
        raise ValueError(f"Unsupported verification.gate_version={gate_version!r}; expected 'v3' or 'v3.1'")
    v31_cfg = dict(cfg.get("verification", {}).get("v31") or {})
    sch_gen = read_json(schemas_dir / "tqa_qa_v3.schema.json")
    sch_qonly = read_json(schemas_dir / "gdqa_text_v1.schema.json")
    sch_blind = read_json(schemas_dir / "student_blind_v2.schema.json")
    sch_audit = read_json(schemas_dir / "tqa_audit_v3.schema.json")
    sch_rewrite = read_json(schemas_dir / "tqa_rewrite_v3.schema.json")
    sch_blind_v31 = read_json(schemas_dir / "student_blind_v31.schema.json") if gate_version == "v3.1" else None
    sch_ev_repair = read_json(schemas_dir / "tqa_evidence_repair_v31.schema.json") if gate_version == "v3.1" else None

    by_did = _load_mintrec_by_did(cfg)
    annot_by_did, cards_by_did = _load_historical_caches(cfg)
    mintrec_root = resolve_path(cfg, cfg["paths"]["mintrec_root"])

    reg = VideoRegistry(db_path, cfg)
    units_by_id = {u["unit_id"]: u for u in reg.query_units()}
    planned_uids = [it["unit_id"] for it in plan["items"]]
    reserved = reg.reserve_batch(batch_id, planned_uids)

    all_attempts: dict[str, list[dict[str, Any]]] = {}
    exported_pool: list[dict[str, Any]] = []
    rng_av = random.Random(int(cfg["export"]["seed"]) + 7)
    stop_reason: str | None = None
    total_calls_attempted = 0
    unresolved_calls = 0

    def _call_with_ledger(
        *,
        task: str,
        stage: str,
        item_id: str,
        unit_id: str,
        qa_id: str | None,
        primary_skill: str | None,
        system: str,
        user: str,
        media: list[Media],
        schema: dict[str, Any],
        schema_ver: str,
    ) -> dict[str, Any]:
        nonlocal total_calls_attempted, unresolved_calls
        ledger.check_before_call(est_list_usd=0.0)
        total_calls_attempted += 1
        req = Request(
            task=task,
            item_id=item_id,
            model=tcfg["model"],
            system=system,
            user=user,
            media=media,
            temperature=float(tcfg.get("temperature", 0.2)),
            max_output_tokens=int(tcfg["max_output_tokens_by_task"].get(task, 8192)),
            thinking_budget=tcfg.get("thinking_budget_by_task", {}).get(task),
            video_id=unit_id,
            qa_id=qa_id,
            capability=primary_skill,
            stage=stage,
        )
        try:
            res = caller.call(req, lambda d: schema_errors(schema, d), schema_ver)
            ledger.record(
                task=task, stage=stage, unit_id=unit_id, qa_id=qa_id,
                primary_skill=primary_skill, model=res.model, cached=res.cached,
                outcome="ok", usage=res.usage, cache_key=res.cache_key,
            )
            return res.data
        except CallFailed as e:
            unresolved_calls += 1
            ledger.record(
                task=task, stage=stage, unit_id=unit_id, qa_id=qa_id,
                primary_skill=primary_skill, model=tcfg["model"], cached=False,
                outcome=f"error:{e.kind}", error_kind=e.kind,
            )
            raise

    try:
        for item in plan["items"]:
            uid = item["unit_id"]
            if uid not in reserved:
                continue
            unit = units_by_id[uid]
            did = int(unit["dialogue_id"])
            rows = by_did[did]
            transcript = _format_transcript(rows)
            spk_names = _speaker_names_from_rows(rows)

            # Reuse historical annot/card cache ($0)
            card = cards_by_did.get(did)
            annot = annot_by_did.get(did)
            if card is None:
                continue
            ledger.record(task="tqa_annot", stage="annot", unit_id=uid, cached=True, outcome="cache_hit")
            ledger.record(task="tqa_card", stage="card", unit_id=uid, cached=True, outcome="cache_hit")

            # D3 Evidence Gate
            gate = extract_opportunities(
                unit, card, annot,
                target_skills=item["target_skills"],
                allow_t3b_probe=bool(item["is_t3b_probe"]),
                max_opportunities=int(item["max_q"]),
            )
            opps = gate["admitted"]
            if not opps:
                reg.commit_unit(batch_id, uid, added_list_usd=0.0)
                continue

            # Resolve concatenated student video (offline render if missing)
            vp_rel = unit.get("rendered_video_path")
            vp_abs = resolve_path(cfg, vp_rel) if vp_rel else None
            if not vp_abs or not vp_abs.exists():
                ren = render_dialogue_video(cfg, did, rows, resolve_path(cfg, cfg["paths"]["videos_dir"]))
                reg.update_rendered_video(did, ren["rel_path"], ren["sha256"])
                unit["rendered_video_path"] = ren["rel_path"]
                unit["video_sha256"] = ren["sha256"]
                vp_abs = Path(ren["abs_path"])

            clip_media = [
                Media(
                    "video",
                    str(mintrec_root / r["video_dirs"] / r["video_file"]),
                    "video/mp4",
                    label=f"Line {r['Utterance_id']} | {r['speaker_name']}",
                )
                for r in rows
            ]
            student_media = [Media("video", str(vp_abs), "video/mp4")]

            # Generate candidates for this dialogue
            sys_g, usr_g = load_prompt(prompts_dir, "tqa_generate_v3")
            mech_txt = "\n".join(f"- `{m}`: {MECHANISM_GUIDES[m]}" for m in sorted({o["question_mechanism"] for o in opps}))
            gen_data = _call_with_ledger(
                task="tqa_generate_v3", stage="generate", item_id=f"d{did}",
                unit_id=uid, qa_id=None, primary_skill=opps[0]["primary_skill"],
                system=fill(sys_g, max_q=len(opps), mechanism_guide=mech_txt),
                user=fill(
                    usr_g, dialogue_id=did, n_clips=len(rows), clip_total_s=unit["clip_total_s"],
                    transcript=transcript, card=json.dumps(card, ensure_ascii=False),
                    opportunities_json=json.dumps(opps, ensure_ascii=False),
                    max_q=len(opps), schema=json.dumps(sch_gen, ensure_ascii=False),
                ),
                media=clip_media, schema=sch_gen, schema_ver="tqa-qa-v3",
            )
            append_jsonl(run_out / "generated.jsonl", {"dialogue_id": did, "unit_id": uid, "output": gen_data})

            same_diag_sigs: list[set[str]] = []
            for q in gen_data.get("questions", []):
                qa_id = f"tqa3-{batch_id}-{did:04d}-{q['qid']}"
                is_t3b = bool(q.get("is_t3b_probe"))
                is_av_claimed = q.get("modality_requirement") in ("audio_visual", "audio_needed", "visual_needed")
                run_t_abl = is_t3b or (is_av_claimed and rng_av.random() < float(cfg["verification"]["transcript_ablation_av_sample_rate"]))

                def _call_qonly(qq: dict[str, Any], run_idx: int) -> dict[str, Any]:
                    sys_t, usr_t = load_prompt(prompts_dir, "gdqa_text_v1")
                    d = _call_with_ledger(
                        task="gdqa_text_qonly", stage="S1_qonly", item_id=f"{qa_id}:qonly:{run_idx}",
                        unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                        system=fill(sys_t, context_note="You receive ONLY the question and options."),
                        user=fill(
                            usr_t, context="", question=qq["question"],
                            option_a=opt_text(qq, "A"), option_b=opt_text(qq, "B"),
                            option_c=opt_text(qq, "C"), option_d=opt_text(qq, "D"),
                            schema=json.dumps(sch_qonly, ensure_ascii=False),
                        ),
                        media=[], schema=sch_qonly, schema_ver=f"gdqa-text-v1:r{run_idx}",
                    )
                    return {**d, "correct": d["answer"] == qq["answer"]}

                def _call_tablation(qq: dict[str, Any], run_idx: int) -> dict[str, Any]:
                    sys_t, usr_t = load_prompt(prompts_dir, "gdqa_text_v1")
                    d = _call_with_ledger(
                        task="tqa_transcript_ablation", stage="S2_transcript", item_id=f"{qa_id}:tr:{run_idx}",
                        unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                        system=fill(sys_t, context_note="You receive the spoken transcript, question, and options, without video or audio."),
                        user=fill(
                            usr_t, context=f"Transcript:\n{transcript}\n", question=qq["question"],
                            option_a=opt_text(qq, "A"), option_b=opt_text(qq, "B"),
                            option_c=opt_text(qq, "C"), option_d=opt_text(qq, "D"),
                            schema=json.dumps(sch_qonly, ensure_ascii=False),
                        ),
                        media=[], schema=sch_qonly, schema_ver=f"gdqa-text-v1:r{run_idx}",
                    )
                    return {**d, "correct": d["answer"] == qq["answer"]}

                def _call_blind(qq: dict[str, Any]) -> dict[str, Any]:
                    sys_b, usr_b = load_prompt(prompts_dir, "student_blind_v2")
                    return _call_with_ledger(
                        task="student_blind", stage="S3_student_blind", item_id=f"{qa_id}:blind",
                        unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                        system=sys_b,
                        user=fill(
                            usr_b, question=qq["question"],
                            option_a=opt_text(qq, "A"), option_b=opt_text(qq, "B"),
                            option_c=opt_text(qq, "C"), option_d=opt_text(qq, "D"),
                            schema=json.dumps(sch_blind, ensure_ascii=False),
                        ),
                        media=student_media, schema=sch_blind, schema_ver="student-blind-v2",
                    )

                def _call_audit(qq: dict[str, Any]) -> dict[str, Any]:
                    sys_a, usr_a = load_prompt(prompts_dir, "tqa_audit_v3")
                    roles = {o["label"]: o["role"] for o in qq["options"]}
                    return _call_with_ledger(
                        task="tqa_audit_v3", stage="S4_audit", item_id=f"{qa_id}:audit",
                        unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                        system=sys_a,
                        user=fill(
                            usr_a, dialogue_id=did, transcript=transcript,
                            primary_skill=qq["primary_skill"], skills=json.dumps(qq.get("skills", [])),
                            question_mechanism=qq["question_mechanism"], question=qq["question"],
                            option_a=opt_text(qq, "A"), role_a=roles["A"],
                            option_b=opt_text(qq, "B"), role_b=roles["B"],
                            option_c=opt_text(qq, "C"), role_c=roles["C"],
                            option_d=opt_text(qq, "D"), role_d=roles["D"],
                            answer=qq["answer"],
                            claims_json=json.dumps(qq.get("evidence", []), ensure_ascii=False),
                            evidence_demo=qq.get("evidence_demo", ""),
                            schema=json.dumps(sch_audit, ensure_ascii=False),
                        ),
                        media=clip_media, schema=sch_audit, schema_ver="tqa-audit-v3",
                    )

                def _call_rewrite(qq: dict[str, Any], mode: str, feedback: str) -> dict[str, Any]:
                    sys_r, usr_r = load_prompt(prompts_dir, "tqa_rewrite_v3")
                    d = _call_with_ledger(
                        task="tqa_rewrite_v3", stage="rewrite", item_id=f"{qa_id}:rw",
                        unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                        system=fill(sys_r, mode=mode),
                        user=fill(
                            usr_r, transcript=transcript,
                            card_notes=json.dumps(card.get("in_scene_facts", [])[:12], ensure_ascii=False),
                            question_json=json.dumps(qq, ensure_ascii=False),
                            feedback=feedback, schema=json.dumps(sch_rewrite, ensure_ascii=False),
                        ),
                        media=[], schema=sch_rewrite, schema_ver="tqa-rewrite-v3",
                    )
                    new_opts = [
                        {**o, "text": next(x["text"] for x in d["options"] if x["label"] == o["label"])}
                        for o in qq["options"]
                    ]
                    return {**qq, "question": d["question"], "options": new_opts, "evidence_demo": d["evidence_demo"]}

                if gate_version == "v3.1":
                    def _call_qonly_v31(qq: dict[str, Any], perm_bundle: dict[str, Any], run_idx: int) -> dict[str, Any]:
                        sys_txt, usr_txt, sch_v31 = build_qonly_prompt_payload(
                            qq, perm_bundle, prompts_dir, schemas_dir, v31_cfg.get("s1_prompt", "gdqa_text_v31")
                        )
                        return _call_with_ledger(
                            task="gdqa_text_qonly", stage="S1_qonly_v31", item_id=f"{qa_id}:qonly_v31:{run_idx}",
                            unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                            system=sys_txt, user=usr_txt, media=[], schema=sch_v31,
                            schema_ver=f"gdqa-text-v31:r{run_idx}",
                        )

                    def _call_blind_v31(qq: dict[str, Any]) -> dict[str, Any]:
                        sys_b, usr_b = load_prompt(prompts_dir, v31_cfg.get("s3_prompt", "student_blind_v31"))
                        return _call_with_ledger(
                            task="student_blind", stage="S3_student_blind_v31", item_id=f"{qa_id}:blind_v31",
                            unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                            system=sys_b,
                            user=fill(
                                usr_b, question=qq["question"],
                                option_a=opt_text(qq, "A"), option_b=opt_text(qq, "B"),
                                option_c=opt_text(qq, "C"), option_d=opt_text(qq, "D"),
                                schema=json.dumps(sch_blind_v31, ensure_ascii=False),
                            ),
                            media=student_media, schema=sch_blind_v31, schema_ver="student-blind-v31",
                        )

                    def _call_evidence_repair_v31(qq: dict[str, Any], s4_feedback: str) -> dict[str, Any]:
                        sys_er, usr_er = load_prompt(prompts_dir, v31_cfg.get("evidence_repair_prompt", "tqa_evidence_repair_v31"))
                        return _call_with_ledger(
                            task="tqa_audit_v3", stage="S4_evidence_repair_v31", item_id=f"{qa_id}:ev_repair",
                            unit_id=uid, qa_id=qa_id, primary_skill=qq.get("primary_skill"),
                            system=sys_er,
                            user=fill(
                                usr_er, dialogue_id=did, transcript=transcript,
                                question=qq["question"],
                                option_a=opt_text(qq, "A"), option_b=opt_text(qq, "B"),
                                option_c=opt_text(qq, "C"), option_d=opt_text(qq, "D"),
                                answer=qq["answer"],
                                claims_json=json.dumps(qq.get("evidence", []), ensure_ascii=False),
                                evidence_demo=qq.get("evidence_demo", ""),
                                s4_feedback=s4_feedback,
                                schema=json.dumps(sch_ev_repair, ensure_ascii=False),
                            ),
                            media=clip_media, schema=sch_ev_repair, schema_ver="tqa-evidence-repair-v31",
                        )

                    v31_res = run_v31_verification(
                        q,
                        qa_id=qa_id,
                        speaker_names=spk_names,
                        existing_same_dialogue_sigs=same_diag_sigs,
                        call_qonly_v31=_call_qonly_v31,
                        call_transcript_ablation=_call_tablation,
                        call_student_blind_v31=_call_blind_v31,
                        call_audit=_call_audit,
                        call_evidence_repair=_call_evidence_repair_v31,
                        run_transcript_ablation=run_t_abl,
                        cfg_verify={**cfg["verification"], **v31_cfg},
                        base_seed=int(v31_cfg.get("permutation_seed", cfg["export"]["seed"])),
                        human_review_status="pending",
                        checkpoint_path=run_out / "checkpoints_v31" / f"{qa_id}.json",
                    )
                    fs = v31_res["decision"]["final_status"]
                    compat_tier = (
                        "incomplete_call" if fs in ("INCOMPLETE_CALL", "PARSE_ERROR")
                        else "valid_strict" if fs in ("MACHINE_ELIGIBLE", "FINAL_ELIGIBLE")
                        else "rejected"
                    )
                    dec_compat = {**v31_res["decision"], "tier": compat_tier}
                    attempts = [{
                        "attempt": 0,
                        "how": "v31_repaired" if v31_res["verification"].get("evidence_repair", {}).get("executed") else "v31_verified",
                        "q": v31_res["q_final"],
                        "q_original": v31_res["q_original"],
                        "precheck": v31_res["precheck"],
                        "verification": v31_res["verification"],
                        "decision": dec_compat,
                        "errors": v31_res["errors"],
                    }]
                else:
                    attempts = process_item_with_single_rewrite(
                        q,
                        speaker_names=spk_names,
                        existing_same_dialogue_sigs=same_diag_sigs,
                        call_qonly=_call_qonly,
                        call_transcript_ablation=_call_tablation,
                        call_student_blind=_call_blind,
                        call_audit=_call_audit,
                        call_rewrite=_call_rewrite,
                        run_transcript_ablation=run_t_abl,
                        cfg_verify=cfg["verification"],
                    )
                all_attempts[qa_id] = attempts
                for a in attempts:
                    append_jsonl(run_out / "attempts.jsonl", {"qa_id": qa_id, "dialogue_id": did, "unit_id": uid, **a})
                last = attempts[-1]
                if last["decision"]["qa_verified"]:
                    same_diag_sigs.append(content_words(last["q"]["question"] + " " + opt_text(last["q"], last["q"]["answer"])))
                exported_pool.append({
                    "qa_id": qa_id,
                    "unit": unit,
                    "q": last["q"],
                    "decision": last["decision"],
                    "verification": last["verification"],
                })

            reg.commit_unit(batch_id, uid, added_list_usd=0.0)

            # Check automatic stop conditions after each dialogue
            stats_now = summarize_attempts_stats(all_attempts)
            stop_cfg = cfg["verification"]["stop"]
            if (
                stats_now["decided_items"] >= int(stop_cfg["min_decided_for_rate_check"])
                and stats_now["valid_rate_over_decided"] < float(stop_cfg["min_valid_rate_over_decided"])
            ):
                stop_reason = f"valid_rate_floor_breached:{stats_now['valid_rate_over_decided']}"
                break
            if total_calls_attempted >= 20 and (unresolved_calls / total_calls_attempted) > float(stop_cfg["max_unresolved_call_share"]):
                stop_reason = f"unresolved_call_share_breached:{unresolved_calls}/{total_calls_attempted}"
                break
    except BudgetExceeded as e:
        stop_reason = f"budget_exceeded:{e}"
    finally:
        released = reg.release_incomplete_batch(batch_id)
        reg.close()

    stats = summarize_attempts_stats(all_attempts)
    if gate_version == "v3.1" and bool(v31_cfg.get("require_human_approval_for_final_export", True)):
        export_pool_final = filter_final_production_exports_v31(exported_pool)
        mc_path = run_out / "export" / "v31_machine_candidates.jsonl"
        mc_path.parent.mkdir(parents=True, exist_ok=True)
        with mc_path.open("w", encoding="utf-8") as mf:
            for it in exported_pool:
                if it["decision"].get("final_status") in ("MACHINE_ELIGIBLE", "PENDING"):
                    mf.write(json.dumps({
                        "qa_id": it["qa_id"],
                        "final_status": it["decision"]["final_status"],
                        "human_review_status": it["decision"].get("human_review_status", "pending"),
                        "pending_reasons": it["decision"].get("pending_reasons", []),
                        "q": it["q"],
                    }, ensure_ascii=False) + "\n")
    else:
        export_pool_final = exported_pool
    export_summary = export_v3_datasets(export_pool_final, run_out / "export", cfg, run_id=f"{gate_version}_{batch_id}")
    report = {
        "batch_id": batch_id,
        "gate_version": gate_version,
        "stop_reason": stop_reason,
        "quota_preflight": quota_info,
        "released_unfinished_units": released,
        "stats": stats,
        "export_summary": export_summary,
        "budget_snapshot": ledger.snapshot(),
    }
    write_json(run_out / "pilot_stats.json", report)
    return report


# ------------------------------------------------------------------ CLI Subcommands
def cmd_init_registry(cfg: dict, args: argparse.Namespace) -> None:
    load_atoms_ontology(cfg["paths"]["atoms_ontology"])
    db_path = resolve_path(cfg, cfg["paths"]["registry_db"])
    jsonl_path = resolve_path(cfg, cfg["paths"]["registry_jsonl"])
    reg = VideoRegistry(db_path, cfg)
    try:
        meta = reg.build_from_mintrec(compute_existing_video_sha=not args.skip_sha)
        integrity = reg.assert_split_integrity()
        n = reg.export_jsonl_snapshot(jsonl_path)
    finally:
        reg.close()
    print(json.dumps({"registry_rows": n, "integrity": integrity, **meta}, ensure_ascii=False, indent=2))


def cmd_plan_pilot(cfg: dict, _args: argparse.Namespace) -> None:
    db_path = resolve_path(cfg, cfg["paths"]["registry_db"])
    out_root = resolve_path(cfg, cfg["paths"]["output_root"])
    reg = VideoRegistry(db_path, cfg)
    try:
        plan = plan_batch_retrieval(
            reg,
            cfg,
            max_dialogues=int(cfg["pilot"]["max_dialogues"]),
            target_candidates=int(cfg["pilot"]["target_candidates_max"]),
            allowed_partitions=["P2_cached_card_zero_valid", "P3a_annot_eligible", "P4_batch03_recovered"],
            allowed_splits=["train"],
            t3b_probe_target=int(cfg["pilot"]["t3b_probe_target_max"]),
            seed=int(cfg["export"]["seed"]),
        )
        annot_by_did, cards_by_did = _load_historical_caches(cfg)
        units_by_id = {u["unit_id"]: u for u in reg.query_units()}
        admitted_opps = 0
        t3b_opps = 0
        for item in plan["items"]:
            did = item["dialogue_id"]
            if did in cards_by_did:
                res = extract_opportunities(
                    units_by_id[item["unit_id"]],
                    cards_by_did[did],
                    annot_by_did.get(did),
                    target_skills=item["target_skills"],
                    allow_t3b_probe=item["is_t3b_probe"],
                    max_opportunities=item["max_q"],
                )
                item["opportunities_preview"] = res["admitted"]
                admitted_opps += len(res["admitted"])
                t3b_opps += sum(1 for o in res["admitted"] if o["is_t3b_probe"])
        plan["d3_gate_preview"] = {"admitted_opportunities": admitted_opps, "admitted_t3b_probes": t3b_opps}
    finally:
        reg.close()
    dst = out_root / "pilot_plan_dryrun.json"
    write_json(dst, plan)
    print(json.dumps({k: v for k, v in plan.items() if k != "items"}, ensure_ascii=False, indent=2))
    print(f"Saved Pilot dry-run plan to {dst}")


def cmd_prepare_pilot(cfg: dict, args: argparse.Namespace) -> None:
    """Offline CPU-only Pilot asset preparation: 2-fps fingerprints + render missing MP4s + audit."""
    out_root = resolve_path(cfg, cfg["paths"]["output_root"])
    plan = read_json(out_root / "pilot_plan_dryrun.json")
    db_path = resolve_path(cfg, cfg["paths"]["registry_db"])
    fp_dir = resolve_path(cfg, cfg["paths"]["fingerprints_dir"])
    fp_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = resolve_path(cfg, cfg["paths"]["videos_dir"])
    videos_dir.mkdir(parents=True, exist_ok=True)
    ib_dir = str(resolve_path(cfg, cfg["paths"]["intentbench_fp_dir"]))
    mintrec_root = resolve_path(cfg, cfg["paths"]["mintrec_root"])
    by_did = _load_mintrec_by_did(cfg)
    annot_by_did, cards_by_did = _load_historical_caches(cfg)

    reg = VideoRegistry(db_path, cfg)
    try:
        units_by_id = {u["unit_id"]: u for u in reg.query_units()}
        pilot_units = [units_by_id[it["unit_id"]] for it in plan["items"]]

        # 1. Parallel 2-fps fingerprint patch for all 45 Pilot dialogues
        fp_tasks = []
        for u in pilot_units:
            did = int(u["dialogue_id"])
            clips = [
                (int(r["Utterance_id"]), str(mintrec_root / r["video_dirs"] / r["video_file"]), float(r["video_dur_s"] or 0.0))
                for r in by_did[did]
                if u["utt_start"] <= int(r["Utterance_id"]) <= u["utt_end"]
            ]
            fp_tasks.append((
                did, clips, ib_dir,
                float(cfg["fingerprint"]["short_clip_fps"]),
                int(cfg["fingerprint"]["hamming_max"]),
                float(cfg["fingerprint"]["colour_mae_max"]),
                str(cfg["fingerprint"]["sivbench_status"]),
                str(fp_dir / f"d{did:04d}_2fps.json"),
            ))

        fp_results: list[dict[str, Any]] = []
        workers = max(1, int(args.workers))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fp_worker, t) for t in fp_tasks]
            for fut in as_completed(futs):
                fp_results.append(fut.result())

        for res in fp_results:
            reg.update_fingerprint(int(res["dialogue_id"]), res)

        # 2. Parallel ffmpeg rendering for any missing Pilot MP4s
        missing_render = []
        for u in pilot_units:
            vp = u.get("rendered_video_path")
            if not vp or not resolve_path(cfg, vp).exists():
                missing_render.append(int(u["dialogue_id"]))

        rendered_list: list[dict[str, Any]] = []
        if missing_render:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(render_dialogue_video, cfg, did, by_did[did], videos_dir) for did in missing_render]
                for fut in as_completed(futs):
                    rendered_list.append(fut.result())
            for r in rendered_list:
                reg.update_rendered_video(int(r["dialogue_id"]), r["rel_path"], r["sha256"])

        # 3. Export snapshot & verify integrity
        integrity = reg.assert_split_integrity()
        reg.export_jsonl_snapshot(resolve_path(cfg, cfg["paths"]["registry_jsonl"]))

        # Reload units and verify all 45 Pilot assets
        units_after = {u["unit_id"]: u for u in reg.query_units()}
        pilot_after = [units_after[it["unit_id"]] for it in plan["items"]]
    finally:
        reg.close()

    sizes_mb = []
    missing_after = []
    over_22 = []
    for u in pilot_after:
        vp = u.get("rendered_video_path")
        p = resolve_path(cfg, vp) if vp else None
        if not p or not p.exists():
            missing_after.append(u["unit_id"])
        else:
            mb = round(p.stat().st_size / (1024 * 1024), 3)
            sizes_mb.append(mb)
            if mb > float(cfg["coarse_filter"]["max_request_mb"]):
                over_22.append((u["unit_id"], mb))

    # Confirm historical 117 QAs still have training_eligible == False
    v2_exp = resolve_path(cfg, cfg["paths"]["history_runs"]["v2_export"])
    hist_rows = list(read_jsonl(v2_exp)) if v2_exp.exists() else []
    hist_eligible_true = sum(1 for r in hist_rows if r.get("training_eligible") is True)

    covs = [r["clip_coverage"] for r in fp_results]
    report = {
        "time": now(),
        "pilot_dialogues": len(pilot_after),
        "fingerprints_checked": len(fp_results),
        "fingerprint_hits": sum(len(r["hits"]) for r in fp_results),
        "fingerprint_mean_clip_coverage": round(sum(covs) / max(1, len(covs)), 4),
        "fingerprint_full_coverage_count": sum(1 for c in covs if c == 1.0),
        "sivbench_status": cfg["fingerprint"]["sivbench_status"],
        "videos_newly_rendered": sum(1 for r in rendered_list if r["rendered"]),
        "videos_existing_before": len(pilot_after) - len(missing_render),
        "videos_ready_after": len(pilot_after) - len(missing_after),
        "videos_missing_after": missing_after,
        "videos_over_22mb": over_22,
        "video_mb_range": [min(sizes_mb), max(sizes_mb)] if sizes_mb else None,
        "all_pilot_in_train_split": all(u["split_lock"] == "train" for u in pilot_after),
        "all_pilot_have_sha256": all(bool(u.get("video_sha256")) for u in pilot_after),
        "pilot_annot_cache_hits": sum(1 for u in pilot_after if int(u["dialogue_id"]) in annot_by_did),
        "pilot_card_cache_hits": sum(1 for u in pilot_after if int(u["dialogue_id"]) in cards_by_did),
        "split_integrity": integrity,
        "historical_117_count": len(hist_rows),
        "historical_117_training_eligible_true": hist_eligible_true,
    }
    write_json(out_root / "pilot_prep_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_fingerprint_patch(cfg: dict, args: argparse.Namespace) -> None:
    db_path = resolve_path(cfg, cfg["paths"]["registry_db"])
    fp_dir = resolve_path(cfg, cfg["paths"]["fingerprints_dir"])
    fp_dir.mkdir(parents=True, exist_ok=True)
    ib_fps = load_intentbench_fps(resolve_path(cfg, cfg["paths"]["intentbench_fp_dir"]))
    mintrec_root = resolve_path(cfg, cfg["paths"]["mintrec_root"])
    by_did = _load_mintrec_by_did(cfg)

    reg = VideoRegistry(db_path, cfg)
    try:
        where = "split_lock IN ('train', 'val')"
        if args.partitions:
            parts = [p.strip() for p in args.partitions.split(",") if p.strip()]
            qmarks = ",".join("?" for _ in parts)
            units = reg.query_units(f"{where} AND pool_partition IN ({qmarks})", tuple(parts))
        else:
            units = reg.query_units(where)
        if args.limit > 0:
            units = units[: args.limit]

        summary = {"checked_dialogues": 0, "hits": 0, "coverages": []}
        for u in units:
            did = u["dialogue_id"]
            cache_p = fp_dir / f"d{did:04d}_2fps.json"
            if cache_p.exists() and not args.force:
                res = json.loads(cache_p.read_text(encoding="utf-8"))
            else:
                clips = [
                    (int(r["Utterance_id"]), str(mintrec_root / r["video_dirs"] / r["video_file"]), float(r["video_dur_s"] or 0.0))
                    for r in by_did[did]
                    if u["utt_start"] <= int(r["Utterance_id"]) <= u["utt_end"]
                ]
                res = check_dialogue_2fps(
                    did,
                    clips,
                    ib_fps,
                    sample_fps=float(cfg["fingerprint"]["short_clip_fps"]),
                    hamming_max=int(cfg["fingerprint"]["hamming_max"]),
                    colour_mae_max=float(cfg["fingerprint"]["colour_mae_max"]),
                    sivbench_status=str(cfg["fingerprint"]["sivbench_status"]),
                )
                write_json(cache_p, res)
            reg.update_fingerprint(did, res)
            summary["checked_dialogues"] += 1
            summary["hits"] += len(res["hits"])
            summary["coverages"].append(res["clip_coverage"])
        reg.export_jsonl_snapshot(resolve_path(cfg, cfg["paths"]["registry_jsonl"]))
    finally:
        reg.close()

    covs = summary.pop("coverages")
    summary["mean_clip_coverage"] = round(sum(covs) / max(1, len(covs)), 4)
    summary["full_coverage_count"] = sum(1 for c in covs if c == 1.0)
    summary["sivbench_status"] = cfg["fingerprint"]["sivbench_status"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_run_pilot(cfg: dict, args: argparse.Namespace) -> None:
    assert_paid_api_allowed(cfg, approved=args.approved)
    report = run_pilot_pipeline(cfg, batch_id=args.batch_id)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_run_student_pilot(cfg: dict, _args: argparse.Namespace) -> None:
    assert_gpu_allowed(cfg)
    raise SystemExit("GPU Student Pilot is disabled in Phase 0.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B Pipeline V3 CLI")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-registry")
    p_init.add_argument("--skip-sha", action="store_true")

    sub.add_parser("plan-pilot")

    p_prep = sub.add_parser("prepare-pilot")
    p_prep.add_argument("--workers", type=int, default=4)

    p_fp = sub.add_parser("fingerprint-patch")
    p_fp.add_argument("--partitions", default="", help="Comma-separated pool_partition filter (e.g. P1_round1_rl)")
    p_fp.add_argument("--limit", type=int, default=0)
    p_fp.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run-pilot")
    p_run.add_argument("--approved", action="store_true")
    p_run.add_argument("--batch-id", default="pilot")

    sub.add_parser("run-student-pilot")

    args = ap.parse_args()
    cfg = load_v3_config(args.config)
    {
        "init-registry": cmd_init_registry,
        "plan-pilot": cmd_plan_pilot,
        "prepare-pilot": cmd_prepare_pilot,
        "fingerprint-patch": cmd_fingerprint_patch,
        "run-pilot": cmd_run_pilot,
        "run-student-pilot": cmd_run_student_pilot,
    }[args.cmd](cfg, args)


if __name__ == "__main__":
    main()

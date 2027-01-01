"""Per-video orchestration with resume, provenance and a per-video result row."""
from __future__ import annotations

import time
import json
import hashlib
from pathlib import Path

from . import modules as M
from .jsonio import append_jsonl, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .media import probe, sample_frames
from .teacher import CallFailed, Caller, make_teacher, now


def load_inputs(cfg: dict, root: Path) -> tuple[dict, dict]:
    ann = read_json(root / cfg["paths"]["annotation"])
    tree = {x["path"].rsplit("/", 1)[-1]: x for x in read_json(root / cfg["paths"]["hf_tree"]) if x["path"].endswith(".mp4")}
    return ann, tree


def check_video(root: Path, cfg: dict, vid: str, tree: dict) -> dict:
    p = root / cfg["paths"]["videos"] / f"video_{vid}.mp4"
    if not p.exists():
        return {"ok": False, "reason": f"missing local file {p}"}
    sha = sha256_file(p)
    exp = tree.get(f"video_{vid}.mp4", {}).get("lfs", {}).get("oid")
    if exp and sha != exp:
        return {"ok": False, "reason": "sha256 differs from HF LFS record", "sha256": sha}
    m = probe(p)
    return {"ok": True, "path": p, "sha256": sha, "hf_sha256_match": bool(exp), "duration_s": m.duration_s,
            "fps": m.fps, "resolution": [m.width, m.height]}


def run(cfg: dict, root: Path, video_ids: list[str], out_dir: Path, mock: bool = False,
        max_api_calls: int | None = None, use_cache: bool = True, stop_after: str | None = None) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("refusing to overwrite a nonempty experiment directory")
    version = cfg.get("parser_version", "v2")
    if version not in ("v1", "v2"):
        raise ValueError("parser_version must be v1 or v2")
    def digest(paths):
        return hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in sorted(paths))).hexdigest()
    provenance = {"parser_version": version,
                  "schema_version": digest(list((root / cfg["paths"]["schemas"]).glob("*.json"))),
                  "prompt_version": digest(list((root / cfg["paths"]["prompts"]).glob("*.md"))),
                  "config_fingerprint": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run_manifest.json", {**provenance, "config": cfg})
    ann, tree = load_inputs(cfg, root)
    teacher = make_teacher(cfg) if not mock else make_teacher({**cfg, "teacher": {**cfg["teacher"], "provider": "mock"}})
    caller = Caller(teacher, out_dir / "cache", out_dir / "errors.jsonl", out_dir / "requests.jsonl",
                    max_attempts=int(cfg["teacher"]["max_attempts"]),
                    backoff_s=0.0 if mock else float(cfg["teacher"]["backoff_s"]),
                    use_cache=use_cache, max_api_calls=max_api_calls)
    targets = cfg["pipeline"]["target_capabilities"]
    min_actions = int(cfg["pipeline"]["min_valid_annotation_actions"])
    rows, all_cand, all_ver, accepted, rejected = [], [], [], [], []
    for vid in video_ids:
        t0 = time.time()
        row = {"video_id": vid, "status": "ok", "started_at": now(), **provenance}
        a = ann.get(vid)
        if a is None:
            rows.append({**row, "status": "skipped", "reason": "no annotation entry"})
            continue
        n_valid = sum(x is not None for x in a)
        row.update(annotation_slots=len(a), annotation_valid_actions=n_valid, annotation_nulls=len(a) - n_valid)
        vc = check_video(root, cfg, vid, tree)
        row["video"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vc.items()}
        if not vc["ok"]:
            rows.append({**row, "status": "skipped", "reason": vc["reason"]})
            continue
        if n_valid < min_actions:
            rows.append({**row, "status": "skipped",
                         "reason": f"only {n_valid} non-null annotation actions (< {min_actions}); no API call made"})
            continue
        vdir = out_dir / "videos" / vid
        frames = None
        if cfg["teacher"].get("input_mode") == "frames":
            frames = sample_frames(vc["path"], vdir / "frames", float(cfg["teacher"]["frames_fps"]),
                                   int(cfg["teacher"]["frames_max_side"]))
        ctx = M.Ctx(cfg, root, caller, vid, vc["path"], vc["duration_s"], a, vdir, frames)
        try:
            if version == "v2":
                from .parser_v2 import parse_events_v2
                events = parse_events_v2(ctx)
            else:
                events = M.parse_events(ctx)
            events.update(provenance)
            write_json(vdir / "events.json", events)
            usable = M.usable_events(events)
            row.update(events_total=len(events["events"]), events_usable=len(usable),
                       people=len(events["people"]), camera_segments=len(events["camera_segments"]),
                       annotation_alignment={s: sum(x["status"] == s for x in events["annotation_alignment"])
                                             for s in ("matched", "not_visible", "contradicted", "null_slot")})
            if stop_after == "events":
                rows.append(row)
                continue
            feas = M.assess_feasibility(ctx, events)
            write_json(vdir / "feasibility.json", feas)
            row["feasibility"] = {x["capability"]: x["status"] for x in feas["assessments"]}
            caps = M.supported_caps(feas, targets)
            row["supported_targets"] = caps
            if stop_after == "feasibility":
                rows.append(row)
                continue
            gen = M.generate_qa(ctx, events, feas, caps)
            write_json(vdir / "qa_candidates.json", gen)
            row["qa_generated"] = len(gen["qa"])
            row["generator_note"] = gen["decision_note"]
            n_ok = 0
            reasons_all = []
            for q in gen["qa"]:
                q["evidence_frames"] = M.export_evidence_frames(ctx, q, events)
                q["provenance"] = {**provenance, "video_file": f"video_{vid}.mp4", "video_sha256": vc["sha256"],
                                   "source": "SCAI-JHU/MUMA-TOM-BENCHMARK training_set",
                                   "events_cache_key": events["cache_key"], "feasibility_cache_key": feas["cache_key"],
                                   "generator_cache_key": gen.get("cache_key"), "run_name": cfg["run_name"]}
                all_cand.append(q)
                ver = M.verify_qa(ctx, q)
                all_ver.append(ver)
                ok, reasons = M.filter_qa(q, ver, cfg, accepted)
                rec = {**q, "verification": ver, "filter_reasons": reasons}
                (accepted if ok else rejected).append(rec)
                n_ok += ok
                reasons_all += reasons
            row.update(qa_passed=n_ok, qa_rejected=len(gen["qa"]) - n_ok, reject_reasons=reasons_all)
        except CallFailed as e:
            row.update(status="failed", reason=str(e), failure_kind=e.kind)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        append_jsonl(out_dir / "progress.jsonl", row)

    write_jsonl(out_dir / "generated_candidates.jsonl", all_cand)
    write_jsonl(out_dir / "verification.jsonl", all_ver)
    write_jsonl(out_dir / "verified_qa.jsonl", accepted)
    write_jsonl(out_dir / "rejected_qa.jsonl", rejected)
    summary = {**provenance, "run_name": cfg["run_name"], "mock": mock, "finished_at": now(), "videos": rows,
               "totals": {"videos": len(rows), "qa_generated": len(all_cand), "qa_passed": len(accepted),
                          "qa_rejected": len(rejected)},
               "api": caller.stats, "teacher": getattr(teacher, "name", "?"),
               "models": cfg["teacher"]["models"], "input_mode": cfg["teacher"].get("input_mode")}
    write_json(out_dir / "run_summary.json", summary)
    return summary

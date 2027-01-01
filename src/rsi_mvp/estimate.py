"""Pre-flight call / token / cost estimate. Makes no API calls.

Counts prompt text with a chars/4 heuristic and video with a tokens-per-second rate from config.
Prices are config values (marked unverified for gemini-3.8-flash); the report states this.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import modules as M
from .media import probe


def _toks(text: str) -> int:
    return len(text) // 4 + 1


def estimate(cfg: dict, root: Path, video_ids: list[str], ann: dict) -> dict:
    e, p = cfg["estimate"], cfg["pipeline"]
    pdir, sdir = root / cfg["paths"]["prompts"], root / cfg["paths"]["schemas"]
    prompt_len = {n: sum(len(x) for x in M.load_prompt(pdir, n)) for n in
                  ("event_parser", "feasibility", "qa_generator", "verify_blind", "verify_text", "verify_audit")}
    if cfg.get("parser_version", "v2") == "v2":
        for name in ("event_parser", "feasibility", "qa_generator"):
            prompt_len[name] = sum(len(x) for x in M.load_prompt(pdir, name + "_v2"))
    schema_len = {n: len(json.dumps(json.loads((sdir / f"{n}.schema.json").read_text(encoding="utf-8")), indent=1))
                  for n in ("events", "feasibility", "qa_candidates", "verify_blind", "verify_text", "verify_audit")}
    if cfg.get("parser_version", "v2") == "v2":
        schema_len["events"] = len((sdir / "events_v2.schema.json").read_text(encoding="utf-8"))
    max_qa, n_text = int(p["max_qa_per_video"]), int(p["n_text_only_trials"])
    think = int(e["thinking_tokens_per_call"])
    rows = []
    for vid in video_ids:
        a = ann.get(vid)
        path = root / cfg["paths"]["videos"] / f"video_{vid}.mp4"
        if a is None or not path.exists() or sum(x is not None for x in a) < int(p["min_valid_annotation_actions"]):
            rows.append({"video_id": vid, "skipped": True})
            continue
        dur = probe(path).duration_s
        vtok = int(dur * e["video_tokens_per_s"]) if cfg["teacher"].get("input_mode", "video") == "video" \
            else int(dur * cfg["teacher"]["frames_fps"]) * e["image_tokens_each"]
        events_out = 400 + (400 if cfg.get("parser_version", "v2") == "v2" else 220) * len(a)          # people + ~1 event per slot + alignment
        calls = [  # (name, n_calls, input_tokens_each, output_tokens_each)
            ("event_parser", 1, vtok + _toks("x" * (prompt_len["event_parser"] + schema_len["events"])) + 15 * len(a), events_out),
            ("feasibility", 1, _toks("x" * (prompt_len["feasibility"] + schema_len["feasibility"])) + events_out, 1500),
            ("qa_generator", 1, _toks("x" * (prompt_len["qa_generator"] + schema_len["qa_candidates"])) + events_out + 800, 1600),
            ("verify_blind", max_qa, vtok + _toks("x" * (prompt_len["verify_blind"] + schema_len["verify_blind"])) + 150, 350),
            ("verify_text", max_qa * n_text, _toks("x" * (prompt_len["verify_text"] + schema_len["verify_text"])) + 150, 120),
            ("verify_audit", max_qa, vtok + _toks("x" * (prompt_len["verify_audit"] + schema_len["verify_audit"])) + 500, 600),
        ]
        n = sum(c[1] for c in calls)
        tin = sum(c[1] * c[2] for c in calls)
        tout = sum(c[1] * (c[3] + think) for c in calls)
        rows.append({"video_id": vid, "duration_s": dur, "video_tokens": vtok, "calls_max": n,
                     "input_tokens_max": tin, "output_tokens_max": tout,
                     "by_call": [{"task": c[0], "n": c[1], "in_each": c[2], "out_each": c[3] + think} for c in calls]})
    live = [r for r in rows if not r.get("skipped")]
    tin = sum(r["input_tokens_max"] for r in live)
    tout = sum(r["output_tokens_max"] for r in live)
    list_cost = tin / 1e6 * e["price_in_per_m"] + tout / 1e6 * e["price_out_per_m"]
    return {"videos": rows, "calls_max": sum(r["calls_max"] for r in live),
            "calls_min": len(live) * 3,  # parser + feasibility + generator, if every video yields 0 QA
            "input_tokens_max": tin, "output_tokens_max": tout,
            "list_cost_usd_max": round(list_cost, 3), "billed_cost_usd_max": round(list_cost * e["billed_fraction"], 3),
            "retry_worst_case_factor": int(cfg["teacher"]["max_attempts"]),
            "assumptions": {k: e[k] for k in e}}

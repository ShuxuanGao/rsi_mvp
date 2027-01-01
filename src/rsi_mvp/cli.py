"""Command line: estimate | check-api | run | report.

  python -m rsi_mvp estimate                 # no API calls
  python -m rsi_mvp run --mock               # full pipeline offline, writes outputs/mock_*/
  python -m rsi_mvp check-api                # ONE tiny text-only request (costs a few tokens)
  python -m rsi_mvp run --videos 840 --stop-after events --max-api-calls 1
  python -m rsi_mvp run --max-api-calls 60   # the 5-video experiment, hard-capped
  python -m rsi_mvp report outputs/<run_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_cfg(path: str | None) -> dict:
    with open(path or ROOT / "configs" / "mvp.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ids(cfg: dict, args) -> list[str]:
    ids = [str(v) for v in (args.videos.split(",") if args.videos else cfg["selection"])]
    if getattr(args, "include_control", False):
        ids += [str(v) for v in cfg["control_videos"]]
    return ids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rsi_mvp")
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("estimate")
    pe.add_argument("--videos")
    pe.add_argument("--include-control", action="store_true")
    sub.add_parser("check-api")
    pr = sub.add_parser("run")
    pr.add_argument("--videos")
    pr.add_argument("--include-control", action="store_true")
    pr.add_argument("--mock", action="store_true")
    pr.add_argument("--out")
    pr.add_argument("--max-api-calls", type=int)
    pr.add_argument("--no-cache", action="store_true")
    pr.add_argument("--stop-after", choices=["events", "feasibility"])
    pr.add_argument("--input-mode", choices=["video", "frames"])
    pp = sub.add_parser("report")
    pp.add_argument("run_dir")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)

    if args.cmd == "estimate":
        from .estimate import estimate
        from .jsonio import read_json
        est = estimate(cfg, ROOT, _ids(cfg, args), read_json(ROOT / cfg["paths"]["annotation"]))
        print(json.dumps(est, indent=1))
        return 0

    if args.cmd == "check-api":
        from .teacher import Request, make_teacher
        t = make_teacher(cfg)
        r = t.complete(Request(task="check", item_id="check", model=cfg["teacher"]["models"]["event_parser"],
                               system="Reply with a JSON object only.", user='Return {"ok": true}.',
                               max_output_tokens=256))
        print(json.dumps({"model": r.model, "finish_reason": r.finish_reason, "usage": r.usage,
                          "text": r.text[:200]}, ensure_ascii=False, indent=1))
        return 0

    if args.cmd == "run":
        from .pipeline import run
        if args.input_mode:
            cfg["teacher"]["input_mode"] = args.input_mode
        if not args.mock and args.max_api_calls is None:
            print("refusing a real run without --max-api-calls (set an explicit budget)", file=sys.stderr)
            return 2
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(args.out) if args.out else ROOT / cfg["paths"]["outputs"] / f"{'mock' if args.mock else cfg['run_name']}_{stamp}"
        if out.exists() and any(out.iterdir()) and not args.out:
            print(f"output dir {out} already exists", file=sys.stderr)
            return 2
        s = run(cfg, ROOT, _ids(cfg, args), out, mock=args.mock, max_api_calls=args.max_api_calls,
                use_cache=not args.no_cache, stop_after=args.stop_after)
        from .report import build
        (out / "run_report.md").write_text(build(out), encoding="utf-8")
        print(json.dumps({"out_dir": str(out), **s["totals"], "api": s["api"]}, indent=1))
        return 0

    if args.cmd == "report":
        from .report import build
        d = Path(args.run_dir)
        (d / "run_report.md").write_text(build(d), encoding="utf-8")
        print(d / "run_report.md")
        return 0
    return 1

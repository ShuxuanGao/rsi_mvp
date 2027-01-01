#!/usr/bin/env python3
"""Build the frozen evaluation manifest for SIV-Bench Full (read-only on the dataset).
Every TSV row is kept and flagged; nothing is silently dropped. Units = videos whose origin file exists."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sivfull_protocol import build_manifest, load_tsv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="SIV-Bench root with SIV-Bench-QA.tsv and origin/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--available-list", default=None,
                    help="offline mode: text file of available origin/<video_path> (one per line) instead of stat()")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    tsv = os.path.join(args.data_root, "SIV-Bench-QA.tsv")
    paths = {r["video_path"] for r in load_tsv(tsv)}
    if args.available_list:
        listed = {l.strip()[len("origin/"):] for l in open(args.available_list, encoding="utf-8") if l.startswith("origin/")}
        available = paths & listed
    else:
        available = {p for p in paths if os.path.isfile(os.path.join(args.data_root, "origin", p))}
    m = build_manifest(tsv, available)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False)
    print(json.dumps({"manifest": args.out, "manifest_sha256": m["manifest_sha256"], **m["summary"]}, indent=1))


if __name__ == "__main__":
    main()

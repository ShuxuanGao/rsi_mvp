#!/usr/bin/env python3
"""Verify SIV-Bench-Hard release videos against the official checksums.

Checks: videos.zip sha256 == SHA256SUMS; exactly video_000..199.mp4; each file's sha256 and
size == data/hard_mapping.csv. Optionally (--compare-full <SIV-Bench root>) report whether the
mapping's source_relative_path exists in the Full-benchmark tree and whether bytes match. That
comparison is provenance only: the README says Hard must be evaluated on the release clips.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sivhard_common import OFFICIAL_ZIP_SHA256, sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--zip", default=None)
    ap.add_argument("--compare-full", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = {}
    if args.zip:
        z = sha256_file(args.zip)
        report["zip_sha256"] = z
        report["zip_ok"] = z == OFFICIAL_ZIP_SHA256
    with open(os.path.join(args.repo, "data", "hard_mapping.csv"), encoding="utf-8-sig") as f:
        mapping = list(csv.DictReader(f))
    present = sorted(x for x in os.listdir(args.videos) if x.endswith(".mp4"))
    expected = [f"video_{i:03d}.mp4" for i in range(200)]
    report["n_mp4"] = len(present)
    report["names_exact"] = present == expected
    bad = []
    for r in mapping:
        p = os.path.join(args.videos, r["video_file"])
        if not os.path.isfile(p):
            bad.append([r["hard_id"], "missing"])
            continue
        if os.path.getsize(p) != int(r["video_size_bytes"]):
            bad.append([r["hard_id"], "size"])
        elif sha256_file(p) != r["video_sha256"]:
            bad.append([r["hard_id"], "sha256"])
    report["per_video_mismatch"] = bad
    report["all_videos_ok"] = not bad and report["names_exact"]

    if args.compare_full:
        stats = {"src_exists_in_full": {}, "byte_identical": {}}
        for var in ("origin", "w_sub", "wo_sub"):
            exist = same = 0
            for r in mapping:
                p = os.path.join(args.compare_full, var, r["source_relative_path"])
                if os.path.isfile(p):
                    exist += 1
                    same += int(os.path.getsize(p) == int(r["video_size_bytes"]) and sha256_file(p) == r["video_sha256"])
            stats["src_exists_in_full"][var] = exist
            stats["byte_identical"][var] = same
        report["full_benchmark_provenance"] = stats
    print(json.dumps(report, indent=1))
    if args.out:
        if os.path.exists(args.out):
            raise SystemExit(f"refusing to overwrite {args.out}")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return 0 if report["all_videos_ok"] and report.get("zip_ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())

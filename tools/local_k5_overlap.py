"""Frame-fingerprint overlap check: MIntRec2.0 clips to be sent for verification vs all 633 IntentBench videos.

Reuses the dHash/colour fingerprints and the aligned-run matcher of tools/leak_check_v1.py. MIntRec2.0 clips are
short (median 2.5 s), so the per-clip minimum run is lowered to 2 consecutive seconds; any hit is reported for
human inspection, not auto-excluded. Writes outputs/local_k5_v1/overlap_check.json. Offline, no API.

  python tools/local_k5_overlap.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import leak_check_v1 as L  # noqa: E402
from rsi_mvp.jsonio import read_json, write_json  # noqa: E402

OUT = ROOT / "outputs" / "local_k5_v1"
AUDIT = Path("D:/dataset/MIntRec2.0/reports/annotation_audit")
MIN_RUN_CLIP = 2


def to_arr(d):
    h = np.unpackbits(np.array(d["hashes"], dtype=np.uint8), axis=1)[:, :144].astype(np.uint8)
    return {"bits": h, "col": np.array(d["colours"], dtype=np.int16)}


def main():
    spec = read_json(OUT / "video_retrieval_spec_r1.json")
    want = set(spec["selected_for_verification"])
    rows = [r for r in csv.DictReader(open(AUDIT / "merged_annotations.csv", encoding="utf-8-sig"))
            if int(r["Dialogue_id"]) in want]
    ib = L.load("ib")
    hits, n_fp, short = [], 0, 0
    for r in rows:
        p = str(Path("D:/dataset/MIntRec2.0") / r["video_dirs"] / r["video_file"])
        fp = L.fp_video(p)
        if len(fp["hashes"]) < MIN_RUN_CLIP:
            short += 1
            continue
        n_fp += 1
        a = to_arr(fp)
        for oid, b in ib.items():
            run, off, start, dist, motion = L.best_run(a, b) if len(fp["hashes"]) >= L.MIN_RUN else _short_run(a, b)
            if run >= MIN_RUN_CLIP:
                hits.append({"clip": r["video_file"], "dialogue_id": int(r["Dialogue_id"]), "intentbench": oid,
                             "run_s": run, "mean_hamming": round(dist, 1), "motion_bits": round(motion, 1)})
    res = {"dialogues": sorted(want), "clips": len(rows), "clips_fingerprinted": n_fp,
           "clips_too_short_for_check": short, "intentbench_videos": len(ib),
           "params": {"hamming_max_of_144": L.HAMMING_MAX, "colour_mae_max": 12, "min_run_s": MIN_RUN_CLIP},
           "hits": hits, "status": "no_overlap_found" if not hits else "hits_need_human_inspection",
           "limits": "1 frame per second; clips shorter than 2 s are not checked; re-encoded or cropped copies with "
                     "different framing can be missed"}
    write_json(OUT / "overlap_check.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "hits"}, ensure_ascii=False), "hits:", len(hits))
    for h in hits[:20]:
        print(" ", h)


def _short_run(a, b):
    """best_run with MIN_RUN lowered for short clips (same matching rule)."""
    old = L.MIN_RUN
    L.MIN_RUN = MIN_RUN_CLIP
    try:
        return L.best_run(a, b)
    finally:
        L.MIN_RUN = old


if __name__ == "__main__":
    main()

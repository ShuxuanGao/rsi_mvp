"""Foreground-motion leak check (MuMA reuses apartments + fixed cameras, so whole-frame hashes match by room).

Per video: 2 frames/s, grey 64x36. Background = per-pixel median over the video. Foreground mask =
|frame - background| > FG_THR. Two videos are compared at every integer offset (in 0.5 s steps) over the
overlapping seconds where either has foreground; score = mean IoU of foreground masks, also requiring the
whole-frame background to match (same room/camera, else IoU is meaningless).

Calibration:
  positive  = train 848 vs bench 848 (suspected re-render of one episode)
  negatives = train vs train pairs with disjoint object sets in their action scripts (known different episodes)
Threshold = max(negative p99.5, midpoint between negative max and positive) -- reported, not hand-tuned.

  python tools/leak_check_fg.py extract
  python tools/leak_check_fg.py calibrate
  python tools/leak_check_fg.py compare --train-list outputs/rsi_v1_batch1/candidates_for_leak.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "rsi_v1_leakcheck"
SETS = {"train": r"D:/dataset/MuMA-ToM/training_set", "bench": r"D:/dataset/MuMA-ToM/videos",
        "ib": r"D:/dataset/IntentBench/videos"}
W, H, SPS = 64, 36, 2
FG_THR = 25
BG_MAX = 12.0          # mean abs grey diff between backgrounds to call it the same room/camera


DIRNAME = {"train": "training_set", "bench": "videos", "ib": "videos_ib"}


def _expected_frames(fps: float, n: int) -> int:
    if fps <= 0 or n <= 0:
        return 0
    step, k = fps / SPS, 0
    while int(k * step + step / 2) < n:
        k += 1
    return k


def _valid_npy(dst: Path, exp: int) -> bool:
    """Existing result is reusable only if it loads, has the right dtype/shape and is not truncated."""
    try:
        a = np.load(dst)
    except Exception:
        return False
    return a.dtype == np.uint8 and a.ndim == 3 and a.shape[1:] == (H, W) and len(a) >= exp - 2


def extract(job):
    """Returns (status, dst, info). status: skipped | written | error. Never raises (errors are logged)."""
    import cv2
    tag, path = job
    dst = OUT / "fg" / DIRNAME[tag] / (Path(path).stem + ".npy")
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        exp = _expected_frames(fps, n)
        if dst.exists() and _valid_npy(dst, exp):
            cap.release()
            return ("skipped", str(dst), None)
        return _extract_frames(cap, fps, n, dst, exp)
    except Exception as e:  # noqa: BLE001
        import traceback
        return ("error", str(dst), {"path": path, "error": repr(e), "traceback": traceback.format_exc()})


def _extract_frames(cap, fps, n, dst, exp):
    import cv2
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    if fps > 0 and n > 0:
        step = fps / SPS
        k = 0
        while True:
            idx = int(k * step + step / 2)
            if idx >= n:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, im = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA))
            k += 1
    cap.release()
    arr = np.stack(frames).astype(np.uint8) if frames else np.zeros((0, H, W), np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + f".tmp{os.getpid()}.npy")
    np.save(tmp, arr)
    os.replace(tmp, dst)          # atomic on the same volume: no half-written .npy after a crash
    info = {"frames": len(arr), "expected": exp}
    return ("written", str(dst), info if len(arr) >= exp - 2 else {**info, "warning": "short_read"})


def cmd_extract(a):
    paths = [(t, p) for t, d in SETS.items() for p in sorted(glob.glob(os.path.join(d, "*.mp4")))]
    for t in glob.glob(str(OUT / "fg" / "*" / "*.tmp*.npy")):   # leftovers of an interrupted run
        os.remove(t)
    log_path = OUT / "recovery" / "fg_extract_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("videos", len(paths), "workers", a.workers, flush=True)
    from collections import Counter
    cnt = Counter()
    with open(log_path, "a", encoding="utf-8") as log:
        if a.workers <= 1:
            results = map(extract, paths)
            ex = None
        else:
            ex = ProcessPoolExecutor(max_workers=a.workers)
            results = ex.map(extract, paths, chunksize=1)
        try:
            for i, (status, dst, info) in enumerate(results):
                cnt[status] += 1
                if status != "skipped":
                    log.write(json.dumps({"i": i, "status": status, "dst": dst, **(info or {})}) + "\n")
                    log.flush()
                if i % 100 == 0:
                    print(i, dict(cnt), flush=True)
        finally:
            if ex:
                ex.shutdown()
    print("done", dict(cnt), flush=True)


def load(set_dir_name: str, stem: str):
    a = np.load(OUT / "fg" / set_dir_name / f"{stem}.npy").astype(np.int16)
    if len(a) == 0:
        return None
    bg = np.median(a, axis=0)
    fg = np.abs(a - bg) > FG_THR
    return {"bg": bg, "fg": fg}


def score(a, b) -> dict:
    """Best mean foreground IoU over offsets, requiring matching backgrounds."""
    bgd = float(np.abs(a["bg"] - b["bg"]).mean())
    if bgd > BG_MAX:
        return {"iou": 0.0, "bg_diff": round(bgd, 1), "offset_s": None, "active_s": 0}
    fa, fb = a["fg"].reshape(len(a["fg"]), -1), b["fg"].reshape(len(b["fg"]), -1)
    na, nb = len(fa), len(fb)
    sa, sb = fa.sum(1), fb.sum(1)
    inter = fa.astype(np.float32) @ fb.astype(np.float32).T          # (na, nb)
    uni = sa[:, None] + sb[None, :] - inter
    active = (sa[:, None] >= 8) | (sb[None, :] >= 8)                  # ignore near-empty frames
    iou = np.where(active, inter / np.maximum(uni, 1), np.nan)
    best = {"iou": 0.0, "bg_diff": round(bgd, 1), "offset_s": None, "active_s": 0}
    for off in range(-(nb - 1), na):
        d = np.diagonal(iou, offset=-off)
        d = d[~np.isnan(d)]
        if len(d) < 4 * SPS:          # at least 4 s of overlapping foreground
            continue
        m = float(d.mean())
        if m > best["iou"]:
            best = {"iou": round(m, 4), "bg_diff": round(bgd, 1), "offset_s": off / SPS, "active_s": len(d) / SPS}
    return best


def cmd_calibrate(_):
    sys.path.insert(0, str(ROOT / "tools"))
    import leak_check_v1 as L
    ann = json.loads(Path(SETS["train"], "annotation.json").read_text(encoding="utf-8"))
    pos = score(load("training_set", "video_848"), load("videos", "video_848"))
    ids = sorted(Path(p).stem for p in glob.glob(str(OUT / "fg" / "training_set" / "*.npy")))
    cache = {}
    get = lambda s: cache.setdefault(s, load("training_set", s))
    rng = random.Random(11)
    neg = []
    tries = 0
    # only same-room pairs are informative negatives; sample until 400 same-background pairs
    while len(neg) < 400 and tries < 40000:
        tries += 1
        x, y = rng.sample(ids, 2)
        ox = {o for _, o, _ in L.train_script(ann.get(x[6:]))}
        oy = {o for _, o, _ in L.train_script(ann.get(y[6:]))}
        if not ox or not oy or ox & oy:
            continue
        a, b = get(x), get(y)
        if a is None or b is None or float(np.abs(a["bg"] - b["bg"]).mean()) > BG_MAX:
            continue
        s = score(a, b)
        neg.append({"a": x, "b": y, **s})
    v = sorted(n["iou"] for n in neg)
    p995 = v[int(len(v) * 0.995)] if v else 0
    thr = max(p995, (v[-1] + pos["iou"]) / 2) if pos["iou"] > v[-1] else p995
    res = {"positive_848": pos, "n_negative_same_room": len(neg), "neg_p50": v[len(v) // 2], "neg_p95": v[int(len(v) * .95)],
           "neg_p995": p995, "neg_max": v[-1], "threshold": round(thr, 4),
           "positive_separable": pos["iou"] > v[-1], "top_negatives": sorted(neg, key=lambda n: -n["iou"])[:5]}
    (OUT / "fg_calibration.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def _cmp(args):
    stem, others, thr = args
    a = load("training_set", stem)
    if a is None:
        return {"train": stem, "error": "no frames"}
    best, hits = None, []
    for set_name, ostem in others:
        b = load(set_name, ostem)
        if b is None:
            continue
        s = score(a, b)
        if best is None or s["iou"] > best["iou"]:
            best = {"other": f"{set_name}/{ostem}", **s}
        if s["iou"] >= thr:
            hits.append({"other": f"{set_name}/{ostem}", **s})
    return {"train": stem, "best": best, "hits": hits}


def cmd_compare(a):
    cal = json.loads((OUT / "fg_calibration.json").read_text(encoding="utf-8"))
    thr = cal["threshold"]
    stems = json.loads(Path(a.train_list).read_text(encoding="utf-8"))
    others = [("videos", Path(p).stem) for p in glob.glob(str(OUT / "fg" / "videos" / "*.npy"))] + \
             [("videos_ib", Path(p).stem) for p in glob.glob(str(OUT / "fg" / "videos_ib" / "*.npy"))]
    res_path = OUT / "fg_compare.json"
    done = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    todo = [s for s in stems if s not in done]
    print("compare", len(todo), "train videos vs", len(others), "eval videos; threshold", thr, flush=True)
    with ProcessPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 2)) as ex:
        for r in ex.map(_cmp, [(s, others, thr) for s in todo]):
            done[r["train"]] = r
            res_path.write_text(json.dumps(done, indent=1), encoding="utf-8")
            print(r["train"], "best", r.get("best"), "hits", len(r.get("hits", [])), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "calibrate", "compare"])
    ap.add_argument("--train-list")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"extract": cmd_extract, "calibrate": cmd_calibrate, "compare": cmd_compare}[a.cmd](a)

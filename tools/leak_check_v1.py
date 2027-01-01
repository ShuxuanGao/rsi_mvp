"""Leak check for RSI V1: MuMA-ToM training videos vs MuMA-ToM benchmark and IntentBench.

Three independent checks (results in outputs/rsi_v1_leakcheck/):
  1. per-second frame fingerprints: 1 frame/s, 16x9 grey dHash + 8x8 colour mean. Each train video is
     compared with every benchmark/IntentBench video by aligned subsequence matching (any offset, so
     crops and trims are found). Flag when >= MIN_RUN consecutive seconds match within HAMMING_MAX.
     Because MuMA reuses a few apartments, static-scene matches are expected; a run only counts if the
     matched window contains motion (frame-to-frame change), and the threshold is calibrated against
     known-different pairs (train vs train with different action scripts).
  2. action script: (verb, object, container) tuples from training annotation vs the benchmark
     episode descriptions (texts.json); flag when the train script's ordered object/container tuples
     are a near-subsequence of one benchmark episode (LCS ratio >= SCRIPT_RATIO).
  3. id/hash: SHA-256 identical files and identical video ids.

  python tools/leak_check_v1.py fingerprints   # slow, cached per video
  python tools/leak_check_v1.py compare
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "rsi_v1_leakcheck"
TRAIN = r"D:/dataset/MuMA-ToM/training_set"
BENCH = r"D:/dataset/MuMA-ToM/videos"
IB = r"D:/dataset/IntentBench/videos"
HAMMING_MAX = 20        # of 144 dHash bits (16x9); calibrated below, reported in output
MIN_RUN = 5             # consecutive seconds
SCRIPT_RATIO = 0.8
MOTION_MIN = 6.0      # mean dHash bits changing per second inside the matched run


def fp_video(path: str) -> dict:
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    hashes, colours = [], []
    if fps > 0 and n > 0:
        for s in range(int(n / fps)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps + fps / 2))
            ok, im = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(im, (17, 9), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            bits = (g[:, 1:] > g[:, :-1]).flatten()
            hashes.append(np.packbits(bits).tolist())
            colours.append(cv2.resize(im, (8, 8), interpolation=cv2.INTER_AREA).astype(int).flatten().tolist())
    cap.release()
    return {"path": path, "fps": fps, "frames": n, "hashes": hashes, "colours": colours}


def cmd_fingerprints(_):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for tag, d, pat in (("train", TRAIN, "*.mp4"), ("bench", BENCH, "*.mp4"), ("ib", IB, "*.mp4")):
        for p in sorted(glob.glob(os.path.join(d, pat))):
            dst = OUT / "fp" / tag / (Path(p).stem + ".json")
            if not dst.exists():
                jobs.append((p, dst))
    print("to fingerprint:", len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 2)) as ex:
        for i, ((p, dst), r) in enumerate(zip(jobs, ex.map(fp_video, [j[0] for j in jobs], chunksize=4))):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(r), encoding="utf-8")
            if i % 100 == 0:
                print(i, p, len(r["hashes"]), flush=True)


def load(tag):
    out = {}
    for f in glob.glob(str(OUT / "fp" / tag / "*.json")):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if d["hashes"]:
            h = np.unpackbits(np.array(d["hashes"], dtype=np.uint8), axis=1)[:, :144].astype(np.uint8)
            out[Path(f).stem] = {"bits": h, "col": np.array(d["colours"], dtype=np.int16)}
    return out


def best_run(a, b):
    """Longest run of consecutive aligned seconds (same offset) whose dHash distance <= HAMMING_MAX and colour
    MAE <= 12. Returns (run_len, offset, start_a, mean_dist, motion_in_run) where motion is the mean number of
    dHash bits that change per second inside the run on the train side (0 = static shot)."""
    fa, fb = a["bits"].astype(np.float32), b["bits"].astype(np.float32)
    D = fa @ (1 - fb).T + (1 - fa) @ fb.T
    best = (0, 0, 0, 0.0, 0.0)
    M = D <= HAMMING_MAX
    if M.sum() < MIN_RUN:
        return best
    C = np.abs(a["col"][:, None, :] - b["col"][None, :, :]).mean(-1)
    M &= C <= 12
    if M.sum() < MIN_RUN:
        return best
    na, nb = M.shape
    R = np.zeros((na, nb), dtype=np.int32)
    R[0] = M[0]
    for i in range(1, na):
        R[i, 0] = M[i, 0]
        R[i, 1:] = M[i, 1:] * (R[i - 1, :-1] + 1)
    k = int(R.argmax())
    ie, je = divmod(k, nb)
    run = int(R[ie, je])
    if run == 0:
        return best
    ia0, ib0 = ie - run + 1, je - run + 1
    seg = a["bits"][ia0:ia0 + run]
    motion = float((seg[1:] != seg[:-1]).sum(-1).mean()) if run > 1 else 0.0
    dists = D[np.arange(ia0, ia0 + run), np.arange(ib0, ib0 + run)]
    return (run, ia0 - ib0, ia0, float(dists.mean()), motion)


def _compare_one(args):
    vid, a, others, tag = args
    hits = []
    for oid, b in others.items():
        run, off, start, dist, motion = best_run(a, b)
        if run >= MIN_RUN:
            hits.append({"train": vid, "other": oid, "set": tag, "run_s": run, "offset_s": off,
                         "train_start_s": start, "mean_hamming": round(dist, 1), "motion_bits": round(motion, 1)})
    return hits


# ----------------------------------------------------------------- action scripts
VERB = {"walk": "walk", "grab": "grab", "open": "open", "close": "close", "putin": "put", "putback": "put"}
OBJ_ALIAS = {"remotecontrol": "remote control", "kitchencabinet": "kitchen cabinet", "cellphone": "phone",
             "wineglass": "wine glass", "waterglass": "water glass", "livingroom": "living room",
             "coffeetable": "coffee table", "kitchentable": "kitchen table", "bathroomcabinet": "bathroom cabinet",
             "dishbowl": "bowl", "cutleryfork": "fork", "cutleryknife": "knife", "toothpaste": "toothpaste"}


def norm(o):
    return OBJ_ALIAS.get(o, o).replace("_", " ")


def train_script(seq):
    out = []
    for s in seq or []:
        if not s:
            continue
        m = re.match(r"\[(\w+)\]\s*<(\w+)>\s*\(\d+\)(?:\s*<(\w+)>\s*\(\d+\))?", s)
        if not m or m.group(1) == "walk":
            continue
        out.append((VERB.get(m.group(1), m.group(1)), norm(m.group(2)), norm(m.group(3)) if m.group(3) else ""))
    return out


def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def text_tokens(t, vocab):
    """Ordered object mentions in a benchmark description, restricted to the training object vocabulary."""
    t = t.lower()
    hits = []
    for w in vocab:
        for m in re.finditer(r"\b" + re.escape(w) + r"s?\b", t):
            hits.append((m.start(), w))
    hits.sort()
    out = []
    for _, w in hits:
        if not out or out[-1] != w:
            out.append(w)
    return out


def cmd_compare(_):
    import hashlib
    res = {"params": {"hamming_max_of_144": HAMMING_MAX, "colour_mae_max": 12, "min_run_s": MIN_RUN,
                      "script_lcs_ratio": SCRIPT_RATIO}}
    tr, be, ib = load("train"), load("bench"), load("ib")
    res["fingerprinted"] = {"train": len(tr), "bench": len(be), "intentbench": len(ib)}
    print(res["fingerprinted"], flush=True)

    # calibration: train vs train pairs with disjoint object sets (known different episodes)
    ann = json.loads(Path(TRAIN, "annotation.json").read_text(encoding="utf-8"))
    import random
    rng = random.Random(7)
    ids = sorted(tr)
    calib = []
    while len(calib) < 300:
        x, y = rng.sample(ids, 2)
        ox = {o for _, o, _ in train_script(ann.get(x.split("_")[-1]))}
        oy = {o for _, o, _ in train_script(ann.get(y.split("_")[-1]))}
        if ox and oy and not (ox & oy):
            calib.append(best_run(tr[x], tr[y]) + (x, y))
    runs = sorted(c[0] for c in calib)
    res["calibration_train_vs_train_disjoint_scripts"] = {
        "pairs": len(calib), "run_s_p50": runs[150], "run_s_p95": runs[284], "run_s_max": runs[-1],
        "pairs_with_run_ge_min": sum(r >= MIN_RUN for r in runs),
        "examples_ge_min": [{"a": c[5], "b": c[6], "run": c[0], "motion": round(c[4], 1)} for c in calib if c[0] >= MIN_RUN][:10]}
    print("calibration", res["calibration_train_vs_train_disjoint_scripts"], flush=True)

    hits = []
    with ProcessPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 2)) as ex:
        for tag, others in (("muma_bench", be), ("intentbench", ib)):
            for h in ex.map(_compare_one, [(v, a, others, tag) for v, a in tr.items()], chunksize=8):
                hits += h
            print(tag, "hits so far", len(hits), flush=True)
    (OUT / "frame_hits.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")

    # action scripts vs benchmark texts
    texts = json.loads(Path(r"D:/dataset/MuMA-ToM/texts.json").read_text(encoding="utf-8"))
    vocab = sorted({o for seq in ann.values() for _, o, c in train_script(seq) for o in (o, c) if o}, key=len, reverse=True)
    btok = {k: text_tokens(v, vocab) for k, v in texts.items()}
    script_hits = []
    for v in ids:
        vid = v.split("_")[-1]
        objs = []
        for _, o, c in train_script(ann.get(vid)):
            for w in (o, c):
                if w and (not objs or objs[-1] != w):
                    objs.append(w)
        if len(objs) < 3:
            continue
        for k, toks in btok.items():
            l = lcs(objs, toks)
            r = l / len(objs)
            if r >= SCRIPT_RATIO:
                script_hits.append({"train": vid, "bench_key": k, "lcs": l, "train_len": len(objs), "ratio": round(r, 3),
                                    "train_objs": objs, "bench_objs": toks[:20]})
    (OUT / "script_hits.json").write_text(json.dumps(script_hits, indent=1, ensure_ascii=False), encoding="utf-8")
    # baseline: how often a random *training* script matches another training script's object list
    res["script_hits"] = len(script_hits)
    res["script_hit_train_videos"] = len({h["train"] for h in script_hits})

    # sha / id
    def shas(d):
        return {hashlib.sha256(Path(p).read_bytes()).hexdigest(): Path(p).stem for p in glob.glob(os.path.join(d, "*.mp4"))}
    st, sb, si = shas(TRAIN), shas(BENCH), shas(IB)
    res["sha_overlap"] = {"bench": sorted(st[h] for h in set(st) & set(sb)), "intentbench": sorted(st[h] for h in set(st) & set(si))}
    res["id_overlap_bench"] = sorted({Path(p).stem for p in glob.glob(os.path.join(TRAIN, "*.mp4"))} &
                                     {Path(p).stem for p in glob.glob(os.path.join(BENCH, "*.mp4"))})
    res["frame_hits"] = len(hits)
    res["frame_hit_train_videos"] = sorted({h["train"] for h in hits})
    # strict flag: a match run that is longer than every calibration pair's run, or that contains motion
    cal_max = res["calibration_train_vs_train_disjoint_scripts"]["run_s_max"]
    strict = [h for h in hits if h["run_s"] > cal_max or h["motion_bits"] >= MOTION_MIN]
    res["strict_rule"] = f"run_s > {cal_max} (max over known-different calibration pairs) or motion_bits >= {MOTION_MIN}"
    res["frame_hit_train_videos_strict"] = sorted({h["train"] for h in strict})
    res["script_hit_train_videos_list"] = sorted({"video_" + h["train"] for h in script_hits})
    (OUT / "leak_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("frame_hit_train_videos",)}, indent=1)[:3000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fingerprints", "compare"])
    a = ap.parse_args()
    {"fingerprints": cmd_fingerprints, "compare": cmd_compare}[a.cmd](a)

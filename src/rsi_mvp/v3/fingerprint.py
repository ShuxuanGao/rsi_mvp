"""Offline 2-fps short-clip fingerprint patch, SHA-256 hashing, and IntentBench overlap check.

Extends tools/leak_check_v1.py (1 fps, which skipped clips <2s) by sampling short clips at 2 fps
and comparing against cached IntentBench fingerprints (outputs/rsi_v1_leakcheck/fp/ib/).
Explicitly keeps SIV-Bench marked `unchecked` when local SIV-Bench videos are absent.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_dhash_frames(path: str | Path, sample_fps: float = 2.0) -> dict[str, Any]:
    """Sample video frames at `sample_fps` (CPU OpenCV) and compute 16x9 dHash + 8x8 BGR color."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    hashes, colours, times = [], [], []
    if fps > 0 and n_frames > 0:
        duration = n_frames / fps
        step = 1.0 / sample_fps
        t = step / 2.0
        if t >= duration and n_frames > 0:
            # Very short clip (< 0.25s): sample midpoint once
            t = duration / 2.0
        while t < duration:
            idx = min(n_frames - 1, max(0, int(round(t * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, im = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(im, (17, 9), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            bits = (gray[:, 1:] > gray[:, :-1]).flatten()
            hashes.append(np.packbits(bits).tolist())
            colours.append(cv2.resize(im, (8, 8), interpolation=cv2.INTER_AREA).astype(int).flatten().tolist())
            times.append(round(t, 3))
            t += step
    cap.release()
    return {
        "path": str(path),
        "source_fps": round(fps, 3),
        "frames": n_frames,
        "sample_fps": sample_fps,
        "times_s": times,
        "hashes": hashes,
        "colours": colours,
    }


def load_intentbench_fps(ib_fp_dir: str | Path) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    p = Path(ib_fp_dir)
    if not p.is_dir():
        return out
    for f in sorted(p.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("hashes"):
            bits = np.unpackbits(np.array(d["hashes"], dtype=np.uint8), axis=1)[:, :144].astype(np.uint8)
            out[f.stem] = {"bits": bits, "col": np.array(d["colours"], dtype=np.int16)}
    return out


def _match_short_2fps_against_1fps(
    clip_bits: np.ndarray,
    clip_col: np.ndarray,
    ib_bits: np.ndarray,
    ib_col: np.ndarray,
    hamming_max: int = 20,
    colour_mae_max: float = 12.0,
) -> tuple[int, float]:
    """Compare a short 2fps clip against a 1fps IB video.

    Checks whether >=2 clip frames (separated by ~0.5s or ~1.0s) match consecutive or identical
    1fps IB frames within dHash Hamming <= hamming_max and colour MAE <= colour_mae_max.
    """
    na = clip_bits.shape[0]
    if na < 2 or ib_bits.shape[0] == 0:
        return 0, 144.0
    fa, fb = clip_bits.astype(np.float32), ib_bits.astype(np.float32)
    D = fa @ (1.0 - fb).T + (1.0 - fa) @ fb.T
    M = D <= hamming_max
    if not M.any():
        return 0, float(D.min())
    C = np.abs(clip_col[:, None, :] - ib_col[None, :, :]).mean(-1)
    M &= C <= colour_mae_max
    if M.sum() < 2:
        return int(M.sum()), float(D.min())
    # Look for any monotonically aligned match of >=2 clip frames within +-1s IB frame progression
    best_hits = 0
    best_dist = 144.0
    for i in range(na - 1):
        js = np.where(M[i])[0]
        if js.size == 0:
            continue
        for j in js:
            # Next 2fps frame (+0.5s) can match j or j+1; +1.0s frame matches j+1
            matched = [(i, j, float(D[i, j]))]
            if i + 1 < na:
                cand_j = [jj for jj in (j, j + 1) if jj < ib_bits.shape[0] and M[i + 1, jj]]
                if cand_j:
                    j2 = min(cand_j, key=lambda jj: D[i + 1, jj])
                    matched.append((i + 1, j2, float(D[i + 1, j2])))
            if i + 2 < na and j + 1 < ib_bits.shape[0] and M[i + 2, j + 1]:
                matched.append((i + 2, j + 1, float(D[i + 2, j + 1])))
            if len(matched) > best_hits:
                best_hits = len(matched)
                best_dist = sum(x[2] for x in matched) / len(matched)
    return best_hits, round(best_dist, 2)


def check_dialogue_2fps(
    dialogue_id: int,
    clip_paths: list[tuple[int, str, float]],
    ib_fps: dict[str, dict[str, np.ndarray]],
    *,
    sample_fps: float = 2.0,
    hamming_max: int = 20,
    colour_mae_max: float = 12.0,
    sivbench_status: str = "unchecked",
) -> dict[str, Any]:
    """Run 2-fps fingerprint overlap check across all utterance clips of a dialogue."""
    checked = 0
    unchecked_utts = []
    hits = []
    dur_total = 0.0
    dur_checked = 0.0

    for utt, cpath, dur in clip_paths:
        dur_total += dur
        fp = extract_dhash_frames(cpath, sample_fps=sample_fps)
        n = len(fp["hashes"])
        if n < 2:
            unchecked_utts.append(utt)
            continue
        checked += 1
        dur_checked += dur
        bits = np.unpackbits(np.array(fp["hashes"], dtype=np.uint8), axis=1)[:, :144].astype(np.uint8)
        col = np.array(fp["colours"], dtype=np.int16)
        for oid, ib in ib_fps.items():
            matched_n, mean_dist = _match_short_2fps_against_1fps(
                bits, col, ib["bits"], ib["col"], hamming_max=hamming_max, colour_mae_max=colour_mae_max
            )
            if matched_n >= 2:
                hits.append({
                    "utt": utt,
                    "intentbench_id": oid,
                    "matched_frames_2fps": matched_n,
                    "mean_hamming": mean_dist,
                })

    n_clips = len(clip_paths)
    coverage = round(checked / max(1, n_clips), 3)
    dur_cov = round(dur_checked / max(1e-6, dur_total), 3)
    if hits:
        ib_status = "hit_excluded"
    elif checked == n_clips:
        ib_status = "no_overlap_found_full_2fps"
    else:
        ib_status = "no_overlap_found_partial_2fps"

    return {
        "dialogue_id": dialogue_id,
        "sample_fps": sample_fps,
        "clips_total": n_clips,
        "clips_checked": checked,
        "clip_coverage": coverage,
        "duration_coverage": dur_cov,
        "unchecked_utts": unchecked_utts,
        "intentbench_videos_compared": len(ib_fps),
        "hits": hits,
        "intentbench_status": ib_status,
        "sivbench_status": sivbench_status,  # explicitly unchecked when SIV-Bench media missing!
        "leakage_check_status": (
            f"ib:{ib_status}|siv:{sivbench_status}"
        ),
    }

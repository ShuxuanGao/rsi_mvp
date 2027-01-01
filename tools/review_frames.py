"""Read-only review helper: timestamped full frames, region crops, and a motion trace for one video.

Writes only into --out (must not already contain files). Never touches outputs/ of a run.
Usage:
  python -I tools/review_frames.py --video data/muma_train/videos/video_840.mp4 --out reports/review_840 \
      --times 4.5,5.0,5.5 --crop "fridge:900,120,1280,620" --crop-times 17,18,19
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def grab(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, img = cap.read()
    return img if ok else None


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (12 * len(text) + 10, 28), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def grid(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", default="")
    ap.add_argument("--tile-width", type=int, default=480)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--crop", action="append", default=[], help="name:x1,y1,x2,y2 in source pixels")
    ap.add_argument("--crop-times", default="")
    ap.add_argument("--sheet-name", default="full")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    meta = {"video": a.video, "fps": fps, "frames": n, "duration_s": round(n / fps, 2), "sheets": []}
    if a.times:
        ts = [float(x) for x in a.times.split(",")]
        tiles = []
        for t in ts:
            img = grab(cap, fps, t)
            h = int(img.shape[0] * a.tile_width / img.shape[1])
            tiles.append(label(cv2.resize(img, (a.tile_width, h)), f"t={t:.1f}s"))
        p = out / f"{a.sheet_name}.jpg"
        cv2.imwrite(str(p), grid(tiles, a.cols), [cv2.IMWRITE_JPEG_QUALITY, 80])
        meta["sheets"].append({"file": p.name, "times": ts})
    if a.crop and a.crop_times:
        ts = [float(x) for x in a.crop_times.split(",")]
        for spec in a.crop:
            name, box = spec.split(":")
            x1, y1, x2, y2 = map(int, box.split(","))
            tiles = []
            for t in ts:
                img = grab(cap, fps, t)[y1:y2, x1:x2]
                s = 360 / img.shape[0]
                tiles.append(label(cv2.resize(img, (int(img.shape[1] * s), 360)), f"{name} t={t:.1f}s"))
            p = out / f"crop_{name}.jpg"
            cv2.imwrite(str(p), grid(tiles, a.cols), [cv2.IMWRITE_JPEG_QUALITY, 85])
            meta["sheets"].append({"file": p.name, "crop": [x1, y1, x2, y2], "times": ts})
    # per-0.25 s mean abs frame difference, to locate cuts and motion bursts
    prev, trace = None, []
    for f in range(0, n, max(1, int(fps / 4))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            trace.append([round(f / fps, 2), round(float(np.abs(g - prev).mean()), 2)])
        prev = g
    meta["motion_trace"] = trace
    meta["cuts_s"] = [t for t, d in trace if d > 30]
    (out / f"{a.sheet_name}_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "motion_trace"}, indent=1))


if __name__ == "__main__":
    main()

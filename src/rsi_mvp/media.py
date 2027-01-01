"""Video probing, frame extraction and evidence-frame export (OpenCV)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class VideoMeta:
    fps: float
    frame_count: int
    duration_s: float
    width: int
    height: int


def probe(path: str | Path) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n <= 0:
            raise RuntimeError(f"bad metadata fps={fps} frames={n} for {path}")
        return VideoMeta(fps, n, round(n / fps, 2), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def _resize(img, max_side: int):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def frame_at(path: str | Path, t_s: float, out_path: Path, max_side: int = 768, label: str | None = None) -> dict:
    """Save the frame nearest to t_s (clamped to the video). Returns provenance for that frame."""
    meta = probe(path)
    fno = max(0, min(meta.frame_count - 1, int(round(t_s * meta.fps))))
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {fno} of {path}")
    img = _resize(img, max_side)
    if label:
        cv2.rectangle(img, (0, 0), (min(img.shape[1], 12 * len(label) + 10), 26), (0, 0, 0), -1)
        cv2.putText(img, label, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"requested_s": round(t_s, 2), "frame_number": fno, "frame_time_s": round(fno / meta.fps, 3),
            "path": str(out_path)}


def sample_frames(path: str | Path, out_dir: Path, fps: float = 1.0, max_side: int = 768) -> list[dict]:
    """Uniform 1/fps sampling, used only for the frames fallback mode."""
    meta = probe(path)
    out = []
    t, i = 0.5 / fps, 0
    while t < meta.duration_s:
        p = out_dir / f"f{i:03d}_{t:06.1f}s.jpg"
        if not p.exists():
            frame_at(path, t, p, max_side)
        out.append({"index": i, "t_s": round(t, 2), "path": str(p)})
        t += 1.0 / fps
        i += 1
    return out

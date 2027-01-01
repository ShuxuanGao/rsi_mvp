"""Validate per-second fingerprint JSONs (leak_check_v1 fingerprints) against source videos. Read-only."""
import glob, json, os, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "rsi_v1_leakcheck"
SETS = {"train": r"D:/dataset/MuMA-ToM/training_set", "bench": r"D:/dataset/MuMA-ToM/videos", "ib": r"D:/dataset/IntentBench/videos"}
rows = []
for tag, d in SETS.items():
    for p in sorted(glob.glob(os.path.join(d, "*.mp4"))):
        f = OUT / "fp" / tag / (Path(p).stem + ".json")
        r = {"set": tag, "stem": Path(p).stem, "status": "ok"}
        cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS) or 0; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); cap.release()
        exp = int(n / fps) if fps > 0 else 0
        r["expected_s"] = exp
        if not f.exists():
            r["status"] = "missing"
        elif f.stat().st_size == 0:
            r["status"] = "empty_file"
        else:
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
                h, c = j.get("hashes"), j.get("colours")
                r["got_s"] = len(h or [])
                if not isinstance(h, list) or not isinstance(c, list) or len(h) != len(c):
                    r["status"] = "bad_structure"
                elif any(len(x) != 18 for x in h) or any(len(x) != 192 for x in c):
                    r["status"] = "bad_vector_len"
                elif len(h) == 0:
                    r["status"] = "zero_frames"
                elif len(h) < exp - 1:
                    r["status"] = "short"   # stopped reading early (decode failure)
            except Exception as e:
                r["status"] = "json_error"; r["err"] = repr(e)[:200]
        rows.append(r)
from collections import Counter
cnt = Counter((r["set"], r["status"]) for r in rows)
bad = [r for r in rows if r["status"] != "ok"]
res = {"total": len(rows), "counts": {f"{a}/{b}": v for (a, b), v in sorted(cnt.items())}, "not_ok": bad}
(OUT / "recovery" / "fp_validation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "not_ok"}, indent=1)); print("not_ok:", len(bad)); [print(b) for b in bad[:60]]

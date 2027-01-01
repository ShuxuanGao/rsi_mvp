"""Local review server for outputs/human_review_v1/review.html. No external network, no API calls.

  python tools/review_server.py            -> http://127.0.0.1:8765/

- Binds to 127.0.0.1 only.
- Serves only the videos listed in review_sample.json, addressed by review_index (no arbitrary file paths).
  HTTP Range is supported so the browser can seek.
- POST /api/review appends one record to reviews.jsonl (append-only; earlier records are never rewritten).
  GET /api/reviews returns the latest record per case_id, so a later session resumes where you stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "human_review_v1"
REVIEWS = OUT / "reviews.jsonl"
LOCK = threading.Lock()

ENUMS = {"gt_verdict": {"supported", "ambiguous", "incorrect", "insufficient"},
         "evidence_verdict": {"verified", "inaccurate", "insufficient"},
         "attribution_verdict": {"supported", "unsupported", "uncertain", "not_applicable"}}
EV_ITEM = {"verified", "inaccurate", "not_found", "cannot_judge"}


def load_sample():
    s = json.loads((OUT / "review_sample.json").read_text(encoding="utf-8"))
    return {c["review_index"]: c for c in s["cases"]}, {c["case_id"]: c for c in s["cases"]}


def latest_reviews() -> list[dict]:
    last = {}
    if REVIEWS.exists():
        for line in REVIEWS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    last[r["case_id"]] = r
                except (json.JSONDecodeError, KeyError):
                    continue
    return list(last.values())


def validate(rec: dict, by_id: dict) -> list[str]:
    errs = []
    c = by_id.get(rec.get("case_id"))
    if c is None:
        return ["unknown case_id"]
    for k in ("question_id", "video_id"):
        if rec.get(k) != c[k]:
            errs.append(f"{k} does not match sample")
    if not str(rec.get("reviewer", "")).strip():
        errs.append("reviewer required")
    for k, vals in ENUMS.items():
        if rec.get(k) not in vals:
            errs.append(f"{k} must be one of {sorted(vals)}")
    n_ev = len(c["evidence"])
    for i, v in (rec.get("evidence_items") or {}).items():
        if not str(i).isdigit() or int(i) >= n_ev or v not in EV_ITEM:
            errs.append(f"bad evidence_items entry {i}={v}")
    return errs


class H(BaseHTTPRequestHandler):
    by_index: dict = {}
    by_id: dict = {}

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html", "/review.html"):
            return self._send(200, (OUT / "review.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/reviews":
            return self._send(200, json.dumps(latest_reviews(), ensure_ascii=False).encode("utf-8"))
        m = re.fullmatch(r"/video/(\d+)", self.path)
        if m and int(m.group(1)) in self.by_index:
            return self._video(Path(self.by_index[int(m.group(1))]["video_path"]))
        self._send(404, b'{"error":"not found"}')

    def _video(self, p: Path):
        size = p.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if not m:
                return self._send(416, b"")
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                return self._send(416, b"")
        length = end - start + 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(p, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass

    def do_POST(self):
        if self.path != "/api/review":
            return self._send(404, b'{"error":"not found"}')
        n = int(self.headers.get("Content-Length") or 0)
        if n > 200_000:
            return self._send(413, b'{"error":"too large"}')
        try:
            rec = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._send(400, b'{"error":"bad json"}')
        errs = validate(rec, self.by_id)
        if errs:
            return self._send(400, json.dumps({"errors": errs}).encode("utf-8"))
        rec["server_received_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rec["status_note"] = "human review record; Teacher outputs and source data unchanged"
        with LOCK:
            with open(REVIEWS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        self._send(200, b'{"ok":true}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    H.by_index, H.by_id = load_sample()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"review server: http://127.0.0.1:{a.port}/  ({len(H.by_index)} cases; reviews -> {REVIEWS})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

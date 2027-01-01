"""Local human-review server for RSI V1 Batch 1. Python stdlib only, no API calls, no external network.

  python tools/batch1_review_server.py          -> http://127.0.0.1:8770/   (or double-click tools/start_batch1_review.bat)

Read-only inputs (never modified):
  outputs/rsi_v1_batch1/qa_all.jsonl, selection.json, videos/<id>/events.json, evidence_frames/
  D:/dataset/MuMA-ToM/training_set/annotation.json and the source videos
Append-only outputs (the only files this server writes):
  outputs/rsi_v1_batch1/human_review.jsonl     one record per save of a QA review (latest per qa_id wins)
  outputs/rsi_v1_batch1/parser_review.jsonl    one record per save of a parser review (latest per video_id wins)

Blind-first: GET /api/qa returns only question, options, video and evidence timestamps. The answer, CoT, evidence
descriptions and automatic checks come from GET /api/qa/<i>/reveal, which the page calls only after the reviewer
has chosen an answer. Videos and frames are served by index from an allow-list (no arbitrary paths); HTTP Range
is supported so the browser can seek.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "outputs" / "rsi_v1_batch1"
PAGE = ROOT / "tools" / "batch1_review.html"
ANNOTATION = Path("D:/dataset/MuMA-ToM/training_set/annotation.json")
HUMAN = B / "human_review.jsonl"
PARSER = B / "parser_review.jsonl"
PARSE_VIDEOS = ["777", "353", "191"]
LOCK = threading.Lock()

QA_DIMS = {
    "evidence_sufficiency": ["sufficient", "partial", "insufficient", "unsure"],
    "answer_uniqueness": ["unique", "multiple_defensible", "no_correct_option", "unsure"],
    "genuine_tom": ["yes", "weak", "no_action_prediction", "no_action_recognition", "unsure"],
    "language_shortcut": ["none", "possible", "present", "unsure"],
    "capability_match": ["match", "mismatch", "unsure"],
    "cot_correctness": ["correct", "minor_errors", "wrong", "unsure"],
}
QA_VERDICT = ["accept", "reject", "discuss"]          # 合格 / 不合格 / 待讨论 (report.py counts accept/reject)
ANN_ITEM = {"visible": ["yes", "no", "unsure"], "parser": ["captured", "missed", "wrong", "unsure"]}
PARSE_VERDICT = ["parser_missed_actions", "parser_ok", "annotation_mismatch", "discuss"]


def read_jsonl(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def load_data():
    rows = {}
    for r in read_jsonl(B / "qa_all.jsonl"):
        rows[r["qa_id"]] = r                      # last write wins, same rule as rsi_v1_batch1.py report
    qa = [rows[k] for k in sorted(rows)]          # sorted by id: order does not reveal the auto verdict
    sel = {v["video_id"]: v for v in json.loads((B / "selection.json").read_text(encoding="utf-8"))["videos"]}
    ann = json.loads(ANNOTATION.read_text(encoding="utf-8"))
    parse = []
    for vid in PARSE_VIDEOS:
        ev = json.loads((B / "videos" / vid / "events.json").read_text(encoding="utf-8"))
        done = json.loads((B / "videos" / vid / "DONE.json").read_text(encoding="utf-8"))
        evi = json.loads((B / "videos" / vid / "evidence.json").read_text(encoding="utf-8"))
        parse.append({"video_id": vid, "path": sel[vid]["path"], "stratum": sel[vid]["stratum"],
                      "duration_s": sel[vid]["duration_s"], "annotation": list(ann.get(vid) or []),
                      "people": ev["people"], "camera_segments": ev["camera_segments"], "events": ev["events"],
                      "annotation_alignment": ev.get("annotation_alignment", []), "unknowns": ev.get("unknowns", []),
                      "pipeline_stop": done.get("stop"), "evidence_notes": evi.get("notes"),
                      "evidence_rejected_subtypes": evi.get("rejected_subtypes")})
    return qa, parse


def public_qa(i: int, r: dict) -> dict:
    ts = sorted({float(t) for t in r["evidence_timestamps_s"]} |
                {float(e["t_start"]) for e in r["evidence"]})
    return {"index": i, "qa_id": r["qa_id"], "video_id": r["video"]["video_id"], "duration_s": r["video"]["duration_s"],
            "video_path": r["video"]["path"], "target_capability": r["target_capability"],
            "question": r["question"], "options": r["options"], "evidence_timestamps_s": ts,
            "target_moment_s": r["episode"].get("target_moment_s")}


def reveal_qa(r: dict) -> dict:
    qc = r["quality_checks"]
    return {"answer": r["answer"], "distractor_roles": r["distractor_roles"], "cot": r["cot"], "subtype": r["subtype"],
            "evidence": r["evidence"], "episode": r["episode"], "auto_verdict": r["auto_verdict"],
            "reject_reasons": r["reject_reasons"], "check_dimensions": r["check_dimensions"],
            "quality_checks": qc, "frames": [{"i": k, "path": f["path"], "t": f.get("t", None)}
                                             for k, f in enumerate(r["evidence_frames"])]}


def latest(p: Path, key: str) -> dict:
    d = {}
    for r in read_jsonl(p):
        if key in r:
            d[r[key]] = r
    return d


def validate_qa(rec: dict, qa_by_id: dict) -> list[str]:
    e = []
    r = qa_by_id.get(rec.get("qa_id"))
    if r is None:
        return ["unknown qa_id"]
    if rec.get("video_id") != r["video"]["video_id"]:
        e.append("video_id does not match")
    if not str(rec.get("reviewer", "")).strip():
        e.append("reviewer required")
    if rec.get("human_answer") not in list(r["options"]) + ["cannot_determine"]:
        e.append("human_answer must be an option letter or cannot_determine")
    if rec.get("answered_before_reveal") is not True:
        e.append("an answer must be chosen before revealing the teacher answer")
    for k, vals in QA_DIMS.items():
        if (rec.get("dimensions") or {}).get(k) not in vals:
            e.append(f"dimensions.{k} must be one of {vals}")
    if rec.get("verdict") not in QA_VERDICT:
        e.append(f"verdict must be one of {QA_VERDICT}")
    if len(str(rec.get("notes", ""))) > 5000:
        e.append("notes too long")
    return e


def validate_parse(rec: dict, parse_by_id: dict) -> list[str]:
    e = []
    p = parse_by_id.get(rec.get("video_id"))
    if p is None:
        return ["unknown video_id"]
    if not str(rec.get("reviewer", "")).strip():
        e.append("reviewer required")
    n = len(p["annotation"])
    for idx, it in (rec.get("annotation_items") or {}).items():
        if not str(idx).isdigit() or int(idx) >= n:
            e.append(f"bad annotation index {idx}")
            continue
        for k, vals in ANN_ITEM.items():
            if it.get(k) not in vals:
                e.append(f"annotation_items.{idx}.{k} must be one of {vals}")
    if rec.get("verdict") not in PARSE_VERDICT:
        e.append(f"verdict must be one of {PARSE_VERDICT}")
    if len(str(rec.get("notes", ""))) > 5000:
        e.append("notes too long")
    return e


class H(BaseHTTPRequestHandler):
    qa: list = []
    parse: list = []

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if p == "/api/qa":
            return self._send(200, {"items": [public_qa(i, r) for i, r in enumerate(self.qa)],
                                    "dims": QA_DIMS, "verdicts": QA_VERDICT})
        m = re.fullmatch(r"/api/qa/(\d+)/reveal", p)
        if m and int(m.group(1)) < len(self.qa):
            return self._send(200, reveal_qa(self.qa[int(m.group(1))]))
        if p == "/api/parse":
            return self._send(200, {"items": self.parse, "item_enums": ANN_ITEM, "verdicts": PARSE_VERDICT})
        if p == "/api/reviews":
            return self._send(200, {"qa": latest(HUMAN, "qa_id"), "parse": latest(PARSER, "video_id")})
        m = re.fullmatch(r"/video/qa/(\d+)", p)
        if m and int(m.group(1)) < len(self.qa):
            return self._file(Path(self.qa[int(m.group(1))]["video"]["path"]), "video/mp4")
        m = re.fullmatch(r"/video/parse/(\d+)", p)
        if m and int(m.group(1)) < len(self.parse):
            return self._file(Path(self.parse[int(m.group(1))]["path"]), "video/mp4")
        m = re.fullmatch(r"/frame/(\d+)/(\d+)", p)
        if m and int(m.group(1)) < len(self.qa):
            fr = self.qa[int(m.group(1))]["evidence_frames"]
            if int(m.group(2)) < len(fr):
                return self._file(B / fr[int(m.group(2))]["path"], "image/jpeg")
        self._send(404, {"error": "not found"})

    def _file(self, p: Path, ctype: str):
        size = p.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if not m or not (m.group(1) or m.group(2)):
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
        self.send_header("Content-Type", ctype)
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
        targets = {"/api/review": (HUMAN, validate_qa, {r["qa_id"]: r for r in self.qa}),
                   "/api/parse_review": (PARSER, validate_parse, {p["video_id"]: p for p in self.parse})}
        if self.path not in targets:
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > 200_000:
            return self._send(413, {"error": "too large"})
        try:
            rec = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._send(400, {"errors": ["bad json"]})
        if not isinstance(rec, dict):
            return self._send(400, {"errors": ["record must be an object"]})
        path, check, by_id = targets[self.path]
        errs = check(rec, by_id)
        if errs:
            return self._send(400, {"errors": errs})
        rec["server_received_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rec["source"] = "human_review_ui_v1"
        with LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        try:
            shown = path.relative_to(ROOT).as_posix()
        except ValueError:
            shown = str(path)
        self._send(200, {"ok": True, "saved_to": shown, "at": rec["server_received_at"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    H.qa, H.parse = load_data()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Batch 1 review: {url}  ({len(H.qa)} QA, {len(H.parse)} parser videos)")
    print(f"  QA reviews     -> {HUMAN}\n  parser reviews -> {PARSER}\n  Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

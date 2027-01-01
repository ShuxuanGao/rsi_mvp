"""Human QA review for the targeted retrieval + QA pilot (stdlib only, no API calls).

  python -I tools/tqa_review/build_data.py      (after `tqa_pilot.py score`)
  python -I tools/tqa_review/server.py [--port 8774]
  open http://127.0.0.1:8774/

Two steps per question, enforced by the server:
  1. scene (clips + transcript) and question/options without the answer, group, target or verifier results -> reviewer answers;
  2. reveal intended answer, distractor roles, evidence, card excerpt and automatic verdict -> quality judgement.
Group (targeted/random) is never shown, so the reviewer stays blind to it. Records are appended to
outputs/tqa_pilot_v1/human_qa_review.jsonl; the first submission of each step is locked. Binds to 127.0.0.1.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

SITE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SITE))
OUT = os.path.join(ROOT, "outputs", "tqa_pilot_v1")
DATA = os.path.join(OUT, "qa_review_data.json")
REVIEWS = os.environ.get("TQA_REVIEW_FILE") or os.path.join(OUT, "human_qa_review.jsonl")
STATIC = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
LOCK = threading.Lock()
E1 = {"answer": ["A", "B", "C", "D", "cannot_determine"], "confidence": ["high", "medium", "low"]}
E2 = {
    "answer_correct": ["yes", "no", "unsure"],
    "unique": ["yes", "other_defensible", "no_correct", "unsure"],
    "needs_video": ["yes", "partly", "no", "unsure"],
    "reasoning": ["social_mind", "dialogue_understanding", "simple_line_matching", "perception_only", "unsure"],
    "stem_hint": ["none", "some", "strong"],
    "distractor_quality": ["strong", "mixed", "weak"],
    "show_knowledge": ["no", "possible", "yes"],
    "translation_ok": ["ok", "minor", "bad", "na"],
    "overall": ["keep", "keep_after_edit", "reject"],
}
LIST2 = {"bad_distractors": ["A", "B", "C", "D"],
         "issues": ["stem_reveals_answer", "options_unbalanced", "distractor_not_excluded", "distractor_absurd", "evidence_wrong",
                    "timestamp_wrong", "identity_ambiguous", "gap_or_missing_info", "answer_in_one_line", "other"]}


def load():
    with open(DATA, encoding="utf-8") as f:
        d = json.load(f)
    return d, {q["uid"]: q for q in d["questions"]}


def records():
    out = []
    if os.path.exists(REVIEWS):
        for line in open(REVIEWS, encoding="utf-8"):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def state():
    st = {}
    for r in records():
        s = st.setdefault(r["uid"], {"steps": {}, "notes": []})
        if r["step"] == "note":
            s["notes"].append(r)
        elif r["step"] not in s["steps"]:
            s["steps"][r["step"]] = r
    return st


def clean(body, qs, st):
    r = json.loads(body)
    uid = str(r.get("uid"))
    if uid not in qs:
        raise ValueError("unknown uid")
    if r.get("training_eligible", False) is not False:
        raise ValueError("training_eligible must stay false")
    step = r.get("step")
    done = st.get(uid, {"steps": {}})["steps"]
    base = {"uid": uid, "reviewer": str(r.get("reviewer", ""))[:80], "training_eligible": False,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    f = r.get("fields") or {}
    if step == "note":
        return {**base, "step": "note", "note": str(r.get("note", ""))[:5000]}
    if step not in (1, 2):
        raise ValueError("step must be 1, 2 or 'note'")
    if step in done:
        raise ValueError("step already submitted and locked; add a note")
    if step == 2 and 1 not in done:
        raise ValueError("submit step 1 first")
    rec = {**base, "step": step}
    for k, allowed in (E1 if step == 1 else E2).items():
        v = f.get(k, "")
        if v and v not in allowed:
            raise ValueError(f"{k}: invalid")
        rec[k] = v
    if step == 1:
        if not rec["answer"]:
            raise ValueError("answer required")
        rec["note"] = str(f.get("note", ""))[:3000]
        rec["seconds_spent"] = int(f.get("seconds_spent") or 0)
    else:
        for k, allowed in LIST2.items():
            rec[k] = [x for x in (f.get(k) or []) if x in allowed]
        for k in ("comment", "suggested_edit"):
            rec[k] = str(f.get(k, ""))[:5000]
    return rec


class H(BaseHTTPRequestHandler):
    data, qs = load()

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)

    def j(self, o, code=200):
        return self.send(code, json.dumps(o, ensure_ascii=False))

    def do_GET(self):
        u = urlparse(self.path); path, q = unquote(u.path), parse_qs(u.query)
        if path in STATIC:
            fp = os.path.join(SITE, STATIC[path])
            return self.send(200, open(fp, "rb").read(), (mimetypes.guess_type(fp)[0] or "text/plain") + "; charset=utf-8")
        st = state()
        if path == "/api/list":
            return self.j({"meta": self.data["meta"], "enums": {"e2": E2, "list2": LIST2},
                           "items": [{"uid": x["uid"], "order": x["order"], "steps_done": sorted(st.get(x["uid"], {"steps": {}})["steps"])}
                                     for x in self.data["questions"]]})
        if path == "/api/item":
            uid = (q.get("id") or [""])[0]
            if uid not in self.qs:
                return self.j({"error": "unknown"}, 404)
            x = self.qs[uid]; s = st.get(uid, {"steps": {}, "notes": []})
            body = {"uid": uid, "scene": self.data["scenes"][str(x["dialogue_id"])], "step1": x["step1"],
                    "submitted": {str(k): v for k, v in s["steps"].items()}, "notes": s["notes"]}
            if 1 in s["steps"]:
                body["step2"] = x["step2"]
            return self.j(body)
        if path == "/api/export.jsonl":
            out = []
            for x in self.data["questions"]:
                s = st.get(x["uid"])
                if s:
                    out.append({"uid": x["uid"], "group": x["hidden"]["group"], "target_category": x["hidden"]["target_category"],
                                "auto_status": x["step2"]["auto"]["status"], "intended_answer": x["step2"]["answer"],
                                **{f"step{k}": v for k, v in s["steps"].items()}, "notes": s["notes"], "training_eligible": False})
            return self.send(200, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "application/x-ndjson; charset=utf-8",
                             {"Content-Disposition": "attachment; filename=tqa_human_review.jsonl"})
        m = re.fullmatch(r"/clip/(\d+)/(\d+)", path)
        if m:
            sc = self.data["scenes"].get(m.group(1))
            c = next((c for c in (sc or {}).get("clips", []) if str(c["utt"]) == m.group(2)), None)
            if c:
                return self.stream(c["path"])
        return self.j({"error": "not found"}, 404)

    def stream(self, fp):
        size = os.path.getsize(fp); rng = self.headers.get("Range"); start, end = 0, size - 1
        if rng:
            mm = re.match(r"bytes=(\d*)-(\d*)", rng)
            if mm:
                if mm.group(1):
                    start = int(mm.group(1)); end = int(mm.group(2)) if mm.group(2) else size - 1
                else:
                    start = max(0, size - int(mm.group(2)))
            end = min(end, size - 1)
        n = end - start + 1
        self.send_response(206 if rng else 200); self.send_header("Content-Type", "video/mp4"); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(n))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(fp, "rb") as f:
            f.seek(start); left = n
            while left > 0:
                ch = f.read(min(1 << 16, left))
                if not ch:
                    break
                try:
                    self.wfile.write(ch)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                left -= len(ch)

    def do_POST(self):
        if urlparse(self.path).path != "/api/submit":
            return self.j({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length", "0"))
        if n > 200_000:
            return self.j({"error": "too large"}, 413)
        with LOCK:
            try:
                rec = clean(self.rfile.read(n).decode("utf-8"), self.qs, state())
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.j({"error": str(e)}, 400)
            with open(REVIEWS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self.j({"ok": True})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8774); a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"TQA review: http://127.0.0.1:{a.port}/  (reviews -> {REVIEWS})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

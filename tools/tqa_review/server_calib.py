"""Three-stage human calibration site for TQA (stdlib only, no API calls, binds 127.0.0.1).

  python -I tools/tqa_review/build_calib.py            (once; writes outputs/tqa_calib_v1/calib_items.json)
  python -I tools/tqa_review/server_calib.py [--dir outputs/tqa_calib_v1] [--port 8775]
  open http://127.0.0.1:8775/

Per item, enforced by the server (each stage locks on submit):
  stage 1  question + options only (no video, no transcript)  -> text answerability, certain vs guess;
  stage 2  clips with audio + transcript                       -> blind answer;
  stage 3  intended answer, option roles, evidence             -> answer / uniqueness / evidence / modality / capability judgement.
Batch, group, tier, stratum and every automatic verifier result stay hidden until ALL items finished stage 3.
Drafts are autosaved to <dir>/drafts.json; locked submissions are appended to <dir>/reviews.jsonl (UTF-8).
The old pilot site (server.py, outputs/tqa_pilot_v1/) is not touched.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

SITE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SITE))
STATIC = {"/": "calib.html", "/calib.html": "calib.html", "/calib.js": "calib.js", "/calib.css": "calib.css"}
LOCK = threading.Lock()
ABCD = ["A", "B", "C", "D"]

# field -> (allowed values, required). Lists are multi-select.
SCHEMA = {
    1: {"answer": (ABCD + ["cannot_determine"], True),
        "basis": (["certain", "eliminated_some", "guess"], True),
        "note": (str, False)},
    2: {"answer": (ABCD + ["cannot_determine"], True),
        "confidence": (["high", "medium", "low"], True),
        "relied_on": ([["transcript_text", "voice_prosody", "face_gesture", "scene_action", "show_knowledge"]], True),
        "note": (str, False)},
    3: {"answer_correct": (["yes", "no", "unsure"], True),
        "unique": (["yes", "other_defensible", "no_correct", "unsure"], True),
        "evidence_sufficient": (["yes", "partly", "no"], True),
        "modality_dependency": (["text_enough", "av_helps", "av_required", "unsure"], True),
        "capability_match": (["yes", "partly", "no"], True),
        "reasoning": (["social_mind", "dialogue_understanding", "simple_line_matching", "perception_only", "unsure"], True),
        "stem_hint": (["none", "some", "strong"], True),
        "distractor_quality": (["strong", "mixed", "weak"], True),
        "show_knowledge": (["no", "possible", "yes"], True),
        "overall": (["keep", "keep_after_edit", "reject"], True),
        "bad_distractors": ([ABCD], False),
        "issues": ([["stem_reveals_answer", "options_unbalanced", "distractor_not_excluded", "distractor_absurd", "evidence_wrong",
                     "timestamp_wrong", "identity_ambiguous", "gap_or_missing_info", "answer_in_one_line", "capability_mislabeled",
                     "other"]], False),
        "comment": (str, False),
        "suggested_edit": (str, False)},
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, d):
        self.dir = d
        self.reviews = os.path.join(d, "reviews.jsonl")
        self.drafts_fp = os.path.join(d, "drafts.json")
        with open(os.path.join(d, "calib_items.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.meta, self.items = data["meta"], data["items"]
        self.by = {x["id"]: x for x in self.items}

    def records(self):
        out = []
        if os.path.exists(self.reviews):
            with open(self.reviews, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            out.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        return out

    def state(self):
        st = {}
        for r in self.records():
            s = st.setdefault(r["id"], {"stages": {}, "notes": []})
            if r["stage"] == "note":
                s["notes"].append(r)
            elif str(r["stage"]) not in s["stages"]:
                s["stages"][str(r["stage"])] = r
        return st

    def drafts(self):
        if os.path.exists(self.drafts_fp):
            try:
                with open(self.drafts_fp, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def save_drafts(self, d):
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=0)
        os.replace(tmp, self.drafts_fp)

    def all_done(self, st):
        return all("3" in st.get(x["id"], {"stages": {}})["stages"] for x in self.items)


def clean_fields(stage, f):
    rec, missing = {}, []
    for k, (allowed, req) in SCHEMA[stage].items():
        v = f.get(k)
        if allowed is str:
            rec[k] = str(v or "")[:5000]
            continue
        if isinstance(allowed[0], list):
            vals = [x for x in (v or []) if x in allowed[0]] if isinstance(v, list) else []
            if len(vals) != len(v or []):
                raise ValueError(f"{k}: invalid value")
            rec[k] = vals
            if req and not vals:
                missing.append(k)
            continue
        if v in (None, ""):
            rec[k] = ""
            if req:
                missing.append(k)
        elif v not in allowed:
            raise ValueError(f"{k}: invalid value")
        else:
            rec[k] = v
    if stage == 3 and rec.get("overall") in ("keep_after_edit", "reject") and not rec["issues"] and not rec["comment"].strip():
        missing.append("issues_or_comment")
    if missing:
        raise ValueError("missing:" + ",".join(missing))
    return rec


def make_handler(S: Store):
    class H(BaseHTTPRequestHandler):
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
                with open(fp, "rb") as f:
                    return self.send(200, f.read(), (mimetypes.guess_type(fp)[0] or "text/plain") + "; charset=utf-8")
            st = S.state()
            done = S.all_done(st)
            if path == "/api/list":
                items = []
                for x in S.items:
                    it = {"id": x["id"], "stages_done": sorted(st.get(x["id"], {"stages": {}})["stages"])}
                    if done:
                        it["reveal"] = {k: x["hidden"][k] for k in ("batch", "uid", "stratum", "group")}
                    items.append(it)
                return self.j({"n": len(S.items), "all_done": done, "schema": {s: {k: ("str" if v[0] is str else v[0]) for k, v in f.items()} for s, f in SCHEMA.items()},
                               "items": items})
            if path == "/api/item":
                iid = (q.get("id") or [""])[0]
                x = S.by.get(iid)
                if not x:
                    return self.j({"error": "unknown"}, 404)
                s = st.get(iid, {"stages": {}, "notes": []})
                body = {"id": iid, "stage1": x["stage1"], "submitted": s["stages"], "notes": s["notes"],
                        "drafts": S.drafts().get(iid, {}), "all_done": done}
                if "1" in s["stages"]:
                    body["scene"] = {"clips": [{k: c[k] for k in ("utt", "speaker", "text", "dur", "gap_before")} for c in x["scene"]["clips"]],
                                     "anchor_utts": x["scene"]["anchor_utts"], "total_s": x["scene"]["total_s"]}
                if "2" in s["stages"]:
                    body["stage3"] = x["stage3"]
                if done:
                    body["auto"] = x["auto"]; body["hidden"] = x["hidden"]
                return self.j(body)
            if path == "/api/export.jsonl":
                out = []
                for x in S.items:
                    s = st.get(x["id"])
                    if not s:
                        continue
                    r = {"id": x["id"], **{f"stage{k}": v for k, v in s["stages"].items()}, "notes": s["notes"], "training_eligible": False}
                    if done:
                        r = {**r, "hidden": x["hidden"], "intended_answer": x["stage3"]["answer"], "auto": x["auto"]}
                    out.append(r)
                return self.send(200, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "application/x-ndjson; charset=utf-8",
                                 {"Content-Disposition": "attachment; filename=tqa_calib_reviews.jsonl"})
            m = re.fullmatch(r"/clip/(C\d+)/(\d+)", path)
            if m:
                x = S.by.get(m.group(1))
                if x and "1" in st.get(x["id"], {"stages": {}})["stages"]:
                    c = next((c for c in x["scene"]["clips"] if str(c["utt"]) == m.group(2)), None)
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
                    elif mm.group(2):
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

        def body(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n > 200_000:
                raise ValueError("too large")
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                r = self.body()
            except (ValueError, json.JSONDecodeError) as e:
                return self.j({"error": str(e)}, 400)
            iid = str(r.get("id"))
            if iid not in S.by:
                return self.j({"error": "unknown id"}, 400)
            with LOCK:
                st = S.state(); done = st.get(iid, {"stages": {}})["stages"]
                if path == "/api/draft":
                    stage = str(r.get("stage"))
                    if stage not in ("1", "2", "3") or stage in done:
                        return self.j({"error": "stage locked or invalid"}, 400)
                    d = S.drafts()
                    d.setdefault(iid, {})[stage] = {"fields": r.get("fields") or {}, "seconds": int(r.get("seconds") or 0), "saved_at": now()}
                    S.save_drafts(d)
                    return self.j({"ok": True, "saved_at": d[iid][stage]["saved_at"]})
                if path != "/api/submit":
                    return self.j({"error": "not found"}, 404)
                reviewer = str(r.get("reviewer", "")).strip()[:80]
                if not reviewer:
                    return self.j({"error": "reviewer required"}, 400)
                base = {"id": iid, "reviewer": reviewer, "training_eligible": False, "saved_at": now()}
                stage = r.get("stage")
                if stage == "note":
                    rec = {**base, "stage": "note", "note": str(r.get("note", ""))[:5000]}
                else:
                    try:
                        stage = int(stage)
                        if stage not in (1, 2, 3):
                            raise ValueError("stage must be 1, 2, 3 or 'note'")
                        if str(stage) in done:
                            raise ValueError("stage already submitted and locked; add a note")
                        if stage > 1 and str(stage - 1) not in done:
                            raise ValueError(f"submit stage {stage - 1} first")
                        rec = {**base, "stage": stage, **clean_fields(stage, r.get("fields") or {}),
                               "seconds_spent": max(0, int(r.get("seconds") or 0))}
                    except (ValueError, TypeError) as e:
                        return self.j({"error": str(e)}, 400)
                with open(S.reviews, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if stage != "note":
                    d = S.drafts()
                    if d.get(iid, {}).pop(str(stage), None) is not None:
                        S.save_drafts(d)
            return self.j({"ok": True})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/tqa_calib_v1")
    ap.add_argument("--port", type=int, default=8775)
    a = ap.parse_args()
    d = a.dir if os.path.isabs(a.dir) else os.path.join(ROOT, a.dir)
    S = Store(d)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(S))
    print(f"TQA calibration: http://127.0.0.1:{a.port}/  ({len(S.items)} items, reviews -> {S.reviews})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

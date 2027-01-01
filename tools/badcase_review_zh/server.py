"""Chinese-assisted human review of IntentBench bad-case Teacher attributions (stdlib only, no API calls).

  python -I tools/badcase_review_zh/server.py [--port 8773]
  open http://127.0.0.1:8773/

Staged reveal is enforced by the server: stage n+1 material is only returned after stage n was submitted for that case.
  Stage 1: video, bilingual subtitles, question, options -> reviewer answers independently
  Stage 2: ground truth -> answerability / label check
  Stage 3: Student answer -> candidate error causes
  Stage 4: Teacher attribution -> plausibility, evidence, competing explanations, mechanism (optional)
Submitted stages are locked; later notes are appended as stage "note". Records are appended to
outputs/badcase_review_zh_v1/human_review.jsonl. The server rejects training_eligible=true and confirmed=true.
Videos: only the 30 whitelisted originals (read-only, HTTP Range). Binds to 127.0.0.1 only.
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
OUT = os.path.join(ROOT, "outputs", "badcase_review_zh_v1")
DATA = os.path.join(OUT, "review_data.json")
REVIEWS = os.environ.get("BADCASE_REVIEW_FILE") or os.path.join(OUT, "human_review.jsonl")
STATIC = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
LOCK = threading.Lock()

CATS = ["visual_perception", "audio_understanding", "event_tracking", "social_reasoning", "option_shortcut",
        "benchmark_defect", "translation_or_asr", "other"]
MODS = ["speech_content", "prosody", "face", "gesture_body", "scene_context", "other_people_reaction", "on_screen_text",
        "music_or_sound", "question_options_only"]
INTERVENTIONS = ["options_only", "question_options_only", "transcript_only", "mute_audio", "video_only_no_audio",
                 "shuffle_options", "replace_distractors", "clip_window", "paraphrase_question", "other"]
ENUMS = {
    1: {"answer": ["A", "B", "C", "D", "cannot_determine"], "confidence": ["high", "medium", "low"]},
    2: {"answerable": ["yes", "partly", "no", "unsure"],
        "gt_judgement": ["reasonable", "other_option_defensible", "no_correct_option", "gt_wrong", "unsure"]},
    3: {"student_choice_defensible": ["yes", "partly", "no", "unsure"]},
    4: {"attribution_verdict": ["plausible", "partly_plausible", "implausible", "cannot_judge"],
        "evidence_sufficiency": ["sufficient", "partial", "insufficient", "unsure"]},
}
TEXT_FIELDS = {
    1: ["cannot_reason", "reasoning_note"],
    2: ["label_note"],
    3: ["cause_note"],
    4: ["attribution_note", "competing_attributions", "candidate_shared_mechanism", "new_qa_evidence_conditions",
        "intervention_note"],
}
LIST_FIELDS = {
    1: {"modalities_needed": MODS},
    2: {"other_defensible_options": ["A", "B", "C", "D"]},
    3: {"candidate_causes": CATS},
    4: {"competing_categories": CATS, "suggested_interventions": INTERVENTIONS},
}


def load_data():
    with open(DATA, encoding="utf-8") as f:
        d = json.load(f)
    return d, {c["case_id"]: c for c in d["cases"]}


def all_records():
    out = []
    if os.path.exists(REVIEWS):
        with open(REVIEWS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return out


def state():
    """case_id -> {'stages': {n: record}, 'notes': [...]} using the first submission of each stage (locked)."""
    st = {}
    for r in all_records():
        s = st.setdefault(r["case_id"], {"stages": {}, "notes": []})
        if r.get("stage") == "note":
            s["notes"].append(r)
        elif isinstance(r.get("stage"), int) and r["stage"] not in s["stages"]:
            s["stages"][r["stage"]] = r
    return st


def done_stage(st, cid):
    s = st.get(cid, {"stages": {}})["stages"]
    n = 0
    while n + 1 in s:
        n += 1
    return n


def clean_evidence(items, dur):
    out = []
    for e in (items or [])[:30]:
        try:
            t0 = round(float(e.get("start_s")), 1)
            t1 = round(float(e.get("end_s", t0)), 1)
        except (TypeError, ValueError):
            continue
        if not (0 <= t0 <= dur + 1 and t0 <= t1 <= dur + 1):
            continue
        out.append({"start_s": t0, "end_s": t1, "modality": e.get("modality") if e.get("modality") in MODS else "",
                    "note": str(e.get("note", ""))[:1000]})
    return out


def clean(body, cases, st):
    r = json.loads(body)
    cid = str(r.get("case_id"))
    if cid not in cases:
        raise ValueError("unknown case_id")
    if r.get("training_eligible", False) is not False or r.get("confirmed", False) is not False:
        raise ValueError("training_eligible and confirmed must stay false")
    stage = r.get("stage")
    base = {"case_id": cid, "reviewer": str(r.get("reviewer", ""))[:80], "evaluation_only": True,
            "training_eligible": False, "confirmed": False,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if stage == "note":
        return {**base, "stage": "note", "after_stage": done_stage(st, cid),
                "note": str(r.get("note", ""))[:5000],
                "translation_issues": str(r.get("translation_issues", ""))[:3000],
                "evidence": clean_evidence(r.get("evidence"), cases[cid]["duration_s"])}
    if stage not in (1, 2, 3, 4):
        raise ValueError("stage must be 1-4 or 'note'")
    done = done_stage(st, cid)
    if stage <= done:
        raise ValueError(f"stage {stage} already submitted and locked; add a note instead")
    if stage != done + 1:
        raise ValueError(f"submit stage {done + 1} first")
    f = r.get("fields") or {}
    rec = {**base, "stage": stage}
    for k, allowed in ENUMS[stage].items():
        v = f.get(k, "")
        if v not in allowed and v != "":
            raise ValueError(f"{k}: invalid value")
        rec[k] = v
    for k in TEXT_FIELDS[stage]:
        rec[k] = str(f.get(k, ""))[:5000]
    for k, allowed in LIST_FIELDS[stage].items():
        rec[k] = [x for x in (f.get(k) or []) if x in allowed]
    rec["evidence"] = clean_evidence(f.get("evidence"), cases[cid]["duration_s"])
    rec["translation_issues"] = str(f.get("translation_issues", ""))[:3000]
    rec["seconds_spent"] = int(f.get("seconds_spent") or 0) if str(f.get("seconds_spent") or "0").isdigit() else 0
    if stage == 1 and not rec["answer"]:
        raise ValueError("stage 1 needs an answer (or cannot_determine)")
    if stage == 1 and rec["answer"] == "cannot_determine" and not rec["cannot_reason"].strip():
        raise ValueError("cannot_determine needs a reason")
    if stage == 4:
        chk = {}
        for k, v in (f.get("checks") or {}).items():
            if str(k).isdigit() and v in ("holds", "fails", "unclear", ""):
                chk[str(k)] = v
        rec["teacher_checks"] = chk
        rec["human_status"] = {"plausible": "human_plausible", "partly_plausible": "human_partly_plausible",
                               "implausible": "human_rejected", "cannot_judge": "human_undecided"}.get(rec["attribution_verdict"], "")
        rec["mechanism_status"] = "candidate_unverified" if rec["candidate_shared_mechanism"].strip() else "none_proposed"
    return rec


def stage_payload(case, n):
    if n == 1:
        return case["stage1"]
    return case[f"stage{n}"]


def merged_export(cases, st):
    out = []
    for cid, c in cases.items():
        s = st.get(cid)
        if not s:
            continue
        row = {"case_id": cid, "video_id": c["stage1"]["video_id"], "sample_stratum": c["stratum"],
               "stages_done": done_stage(st, cid), "evaluation_only": True, "training_eligible": False, "confirmed": False,
               "teacher_status": "teacher_hypothesis"}
        for n, rec in sorted(s["stages"].items()):
            row[f"stage{n}"] = {k: v for k, v in rec.items() if k not in ("case_id", "evaluation_only", "training_eligible", "confirmed")}
        row["notes"] = s["notes"]
        row["reference"] = {"gt": c["stage2"]["gt"], "student_prediction": c["stage3"]["student_prediction"],
                            "teacher_primary": c["stage4"]["primary_category"]}
        out.append(row)
    return out


class H(BaseHTTPRequestHandler):
    data, cases = load_data()

    def log_message(self, fmt, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def j(self, obj, code=200):
        return self.send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        u = urlparse(self.path)
        path, qs = unquote(u.path), parse_qs(u.query)
        if path in STATIC:
            fp = os.path.join(SITE, STATIC[path])
            with open(fp, "rb") as f:
                return self.send(200, f.read(), (mimetypes.guess_type(fp)[0] or "text/plain") + "; charset=utf-8")
        st = state()
        if path == "/api/list":
            return self.j({"meta": self.data["meta"], "enums": {"cats": CATS, "mods": MODS, "interventions": INTERVENTIONS},
                           "cases": [{"case_id": cid, "index": c["index"], "stratum_hidden": True,
                                      "stages_done": done_stage(st, cid)} for cid, c in self.cases.items()]})
        if path == "/api/case":
            cid = (qs.get("id") or [""])[0]
            if cid not in self.cases:
                return self.j({"error": "unknown case"}, 404)
            done = done_stage(st, cid)
            visible = min(4, done + 1)
            c = self.cases[cid]
            s = st.get(cid, {"stages": {}, "notes": []})
            return self.j({"case_id": cid, "stages_done": done, "visible_stage": visible,
                           "material": {str(n): stage_payload(c, n) for n in range(1, visible + 1)},
                           "submitted": {str(n): r for n, r in s["stages"].items()}, "notes": s["notes"]})
        if path == "/api/export.jsonl":
            body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged_export(self.cases, st))
            return self.send(200, body, "application/x-ndjson; charset=utf-8",
                             {"Content-Disposition": "attachment; filename=badcase_review_zh_export.jsonl"})
        m = re.fullmatch(r"/video/([^/]+)", path)
        if m and m.group(1) in self.cases:
            return self.stream(self.cases[m.group(1)]["video_path"])
        return self.j({"error": "not found"}, 404)

    def stream(self, fp):
        size = os.path.getsize(fp)
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            mm = re.match(r"bytes=(\d*)-(\d*)", rng)
            if mm:
                if mm.group(1):
                    start = int(mm.group(1))
                    end = int(mm.group(2)) if mm.group(2) else size - 1
                else:
                    start = max(0, size - int(mm.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        n = end - start + 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(n))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(fp, "rb") as f:
            f.seek(start)
            left = n
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                left -= len(chunk)

    def do_POST(self):
        if urlparse(self.path).path != "/api/submit":
            return self.j({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length", "0"))
        if n > 200_000:
            return self.j({"error": "too large"}, 413)
        with LOCK:
            try:
                rec = clean(self.rfile.read(n).decode("utf-8"), self.cases, state())
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.j({"error": str(e)}, 400)
            with open(REVIEWS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self.j({"ok": True, "saved_at": rec["saved_at"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8773)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"Bad-case zh review: http://127.0.0.1:{a.port}/  (reviews -> {REVIEWS})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

"""Offline end-to-end test of server_calib.py on a temp copy of calib_items.json (no API, real files untouched).
  python -I tools/tqa_review/test_calib.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

SITE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SITE)
import server_calib as SC  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(SITE))
SRC = os.path.join(ROOT, "outputs", "tqa_calib_v1", "calib_items.json")
S1 = {"answer": "B", "basis": "eliminated_some"}
S2 = {"answer": "A", "confidence": "high", "relied_on": ["voice_prosody"]}
S3 = {"answer_correct": "yes", "unique": "yes", "evidence_sufficient": "yes", "modality_dependency": "av_helps", "capability_match": "yes",
      "reasoning": "social_mind", "stem_hint": "none", "distractor_quality": "strong", "show_knowledge": "no", "overall": "keep"}
HIDDEN = ("auto", "hidden", "stage3", "scene")


def main():
    tmp = tempfile.mkdtemp(prefix="tqa_calib_test_")
    shutil.copy(SRC, tmp)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SC.make_handler(SC.Store(tmp)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(p, raw=False, headers=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + p, headers=headers or {})) as r:
                b = r.read()
                return r.status, (b if raw else json.loads(b)), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read()), e.headers

    def post(p, o):
        req = urllib.request.Request(base + p, json.dumps(o, ensure_ascii=False).encode("utf-8"), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    ok = []

    def check(name, cond):
        ok.append(cond); print(("PASS " if cond else "FAIL ") + name)

    L = get("/api/list")[1]; ids = [x["id"] for x in L["items"]]
    check("40 items, none revealed", L["n"] == 40 and not L["all_done"] and all("reveal" not in x for x in L["items"]))
    page = get("/", raw=True)[1].decode("utf-8") + get("/calib.js", raw=True)[1].decode("utf-8")
    check("static pages served", "TQA" in page and "submitStage" in page)
    it = get(f"/api/item?id={ids[0]}")[1]
    check("stage 1 shows only question/options", not any(k in it for k in HIDDEN) and set(it["stage1"]) == {"question", "options"})
    blob = json.dumps(get("/api/list")[1]) + json.dumps(it)
    check("no group/tier/stratum/batch leak before review", not any(w in blob for w in ("T1_targeted", "T2_random", "valid_strict", "reject_shortcut", "batch01", "pilot")))
    check("clip blocked before stage 1", get(f"/clip/{ids[0]}/0")[0] == 404)
    check("missing required -> 400", post("/api/submit", {"id": ids[0], "stage": 1, "reviewer": "t", "fields": {"answer": "A"}})[1]["error"] == "missing:basis")
    check("reviewer required", post("/api/submit", {"id": ids[0], "stage": 1, "fields": S1})[0] == 400)
    check("invalid value rejected", post("/api/submit", {"id": ids[0], "stage": 1, "reviewer": "t", "fields": {**S1, "answer": "E"}})[0] == 400)
    check("stage order enforced", "first" in post("/api/submit", {"id": ids[0], "stage": 2, "reviewer": "t", "fields": S2})[1]["error"])
    post("/api/draft", {"id": ids[0], "stage": 1, "fields": {"answer": "C"}, "seconds": 17})
    it = get(f"/api/item?id={ids[0]}")[1]
    check("draft autosave + resume (fields and timer)", it["drafts"]["1"]["fields"]["answer"] == "C" and it["drafts"]["1"]["seconds"] == 17)
    rv = "高审核员"
    check("stage 1 submit (UTF-8 reviewer)", post("/api/submit", {"id": ids[0], "stage": 1, "reviewer": rv, "fields": S1, "seconds": 30})[0] == 200)
    check("stage 1 locked", post("/api/submit", {"id": ids[0], "stage": 1, "reviewer": rv, "fields": S1})[0] == 400)
    check("draft cleared after submit", "1" not in get(f"/api/item?id={ids[0]}")[1]["drafts"])
    check("draft on locked stage refused", post("/api/draft", {"id": ids[0], "stage": 1, "fields": {}})[0] == 400)
    it = get(f"/api/item?id={ids[0]}")[1]
    check("stage 2 shows scene, not answer/auto", "scene" in it and not any(k in it for k in ("stage3", "auto", "hidden"))
          and "path" not in it["scene"]["clips"][0])
    u = it["scene"]["clips"][0]["utt"]
    st, b, h = get(f"/clip/{ids[0]}/{u}", raw=True, headers={"Range": "bytes=0-999"})
    check("clip range streaming", st == 206 and len(b) == 1000 and h["Content-Type"] == "video/mp4")
    check("bad multi-select rejected", post("/api/submit", {"id": ids[0], "stage": 2, "reviewer": rv, "fields": {**S2, "relied_on": ["x"]}})[0] == 400)
    check("stage 2 submit", post("/api/submit", {"id": ids[0], "stage": 2, "reviewer": rv, "fields": S2})[0] == 200)
    it = get(f"/api/item?id={ids[0]}")[1]
    check("stage 3 shows intended answer, still no auto", "stage3" in it and "answer" in it["stage3"] and "auto" not in it and "hidden" not in it)
    check("reject needs issue or comment", "issues_or_comment" in post("/api/submit", {"id": ids[0], "stage": 3, "reviewer": rv, "fields": {**S3, "overall": "reject"}})[1]["error"])
    check("stage 3 submit", post("/api/submit", {"id": ids[0], "stage": 3, "reviewer": rv, "fields": {**S3, "overall": "reject", "issues": ["stem_reveals_answer"]}})[0] == 200)
    check("auto still hidden after 1/40", "auto" not in get(f"/api/item?id={ids[0]}")[1])
    ex = get("/api/export.jsonl", raw=True)[1].decode("utf-8")
    check("export before finish has no hidden fields", "hidden" not in ex and "auto" not in ex)
    check("note", post("/api/submit", {"id": ids[0], "stage": "note", "reviewer": rv, "note": "测试备注"})[0] == 200)
    for i in ids[1:]:
        for s, f in ((1, S1), (2, S2), (3, S3)):
            assert post("/api/submit", {"id": i, "stage": s, "reviewer": rv, "fields": f})[0] == 200
    L = get("/api/list")[1]; it = get(f"/api/item?id={ids[0]}")[1]
    check("after 40/40: reveal in list and item", L["all_done"] and all("reveal" in x for x in L["items"]) and "auto" in it and "hidden" in it)
    ex = [json.loads(l) for l in get("/api/export.jsonl", raw=True)[1].decode("utf-8").splitlines()]
    check("export 40 rows with hidden + auto", len(ex) == 40 and all("hidden" in r and "auto" in r for r in ex))
    recs = [json.loads(l) for l in open(os.path.join(tmp, "reviews.jsonl"), encoding="utf-8")]
    check("reviews.jsonl UTF-8, reviewer intact", recs[0]["reviewer"] == rv and len(recs) == 121 and all(r["training_eligible"] is False for r in recs))
    srv.shutdown(); shutil.rmtree(tmp)
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()

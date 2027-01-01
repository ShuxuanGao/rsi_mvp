"""Local badcase-guided video retrieval, K=5 feasibility (gemini-4-neon, approved cap $15 list).

Stages (each resumable; Caller cache avoids repeat billing):
  signatures   one video call per shortlisted bad case -> badcase_signatures.jsonl
  synthesis    one text call over the 5 selected signatures (selection is done by select_k5 in this file,
               from signature fields only) -> synthesis.json
  smoke        one multi-clip MIntRec2.0 call, to check the gateway accepts several videos per request
  verify       one multi-clip call per recalled MIntRec2.0 dialogue -> mintrec_verify.jsonl
Reuses tools/teacher_diagnosis_neon.py (NeonBudget, TruncationMeter) and teacher_diagnosis_v2.py (GuardedTeacher).
No QA generation, no Student training, no pipeline change. Every row: evaluation_only / training_eligible=false.

  python tools/local_k5.py signatures
  python tools/local_k5.py synthesis --ids A,B,C,D,E
  python tools/local_k5.py smoke --dialogue 870
  python tools/local_k5.py verify --spec outputs/local_k5_v1/video_retrieval_spec.json --dialogues 1,2,3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import yaml  # noqa: E402

import teacher_diagnosis_v2 as V2  # noqa: E402
import teacher_diagnosis_neon as N  # noqa: E402
from rsi_mvp.cost import GatewayMeter  # noqa: E402
from rsi_mvp.jsonio import append_jsonl, read_json, read_jsonl, write_json  # noqa: E402
from rsi_mvp.media import probe  # noqa: E402
from rsi_mvp.modules import fill, load_prompt  # noqa: E402
from rsi_mvp.schemas import load_schema, schema_errors  # noqa: E402
from rsi_mvp.teacher import CallFailed, Caller, GeminiTeacher, Media, now  # noqa: E402

CFG = ROOT / "configs" / "local_k5.yaml"
PROTOCOL = "local-k5-v1"


class Ctx:
    def __init__(self):
        self.cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
        self.out = ROOT / self.cfg["output_dir"]
        self.out.mkdir(parents=True, exist_ok=True)
        t = self.cfg["teacher"]
        self.key_env, key = V2.resolve_key(t)
        base = os.environ.get(t["base_url_env"], "")
        if not base:
            raise SystemExit(f"env var {t['base_url_env']} is empty")
        rc = {"budget": self.cfg["budget"]}
        self.budget = N.NeonBudget(self.cfg, rc, self.out)
        proxy = self.cfg["network"]["proxy"]
        inner = GeminiTeacher(base_url=base, api_key=key, api_root=t["api_root"], proxy=proxy, timeout_s=float(t["timeout_s"]))
        inner = N.TruncationMeter(inner, self.budget, self.out / "raw_responses.jsonl")
        self.teacher = V2.GuardedTeacher(inner, key, self.out / "raw_responses.jsonl", self.budget, self.cfg)
        self.meter = GatewayMeter(self.out, base, key, proxy)
        self.local = threading.local()

    def caller(self):
        if not hasattr(self.local, "c"):
            t = self.cfg["teacher"]
            self.local.c = Caller(self.teacher, ROOT / self.cfg["shared_cache_dir"], self.out / "errors.jsonl",
                                  self.out / "requests.jsonl", max_attempts=int(t["max_attempts"]), backoff_s=float(t["backoff_s"]))
        return self.local.c

    def req(self, task, item, system, user, media=None, dur=0.0):
        return V2._req(self, task, item, system, user, media, dur)

    def prompt(self, key):
        p = self.cfg["prompts"][key]
        s, u = load_prompt(ROOT / "prompts", p["name"])
        return s, u, load_schema(str(ROOT / "schemas"), p["schema"]), p["version"]


def recs(ctx):
    return {r["case_id"]: r for r in read_jsonl(ROOT / ctx.cfg["input_records"])}


# ------------------------------------------------------------ signatures
def sig_validator(schema, dur, n_opts):
    def check(d):
        errs = schema_errors(schema, d)
        if errs:
            return errs
        ids = {e["id"] for e in d["key_evidence"]}
        for e in d["key_evidence"]:
            if not 0 <= e["start_s"] <= e["end_s"] <= dur + 1.0:
                errs.append(f"evidence {e['id']} time outside video (0-{dur:.1f}s)")
        for s in d["required_reasoning"]:
            bad = set(s["uses_evidence"]) - ids
            if bad:
                errs.append(f"reasoning step {s['step']} cites unknown evidence {sorted(bad)}")
        if not any(e["role"] == "decisive" for e in d["key_evidence"]) and not d["uncertain"]:
            errs.append("no decisive evidence item; set uncertain=true if none can be identified")
        return errs
    return check


def do_signature(ctx, rec, sys_, user_t, schema, ver):
    sr, v = rec["source_record"], rec["video"]
    dur = probe(v["path"]).duration_s
    user = fill(user_t, case_id=rec["case_id"], duration_s=f"{dur:.2f}", question=sr["question"],
                options="\n".join(sr["options"]), student=sr["prediction"], reference=sr["ground_truth"],
                schema=json.dumps(schema, ensure_ascii=False, indent=1))
    r = ctx.caller().call(ctx.req("k5_signature", rec["case_id"], sys_, user, [Media("video", v["path"], "video/mp4")], dur),
                          sig_validator(schema, dur, len(sr["options"])), ver)
    return {"protocol": PROTOCOL, "stage": "signature", "time": now(), "badcase_id": rec["case_id"],
            "video_id": sr["video_id"], "question_type": sr["question_type"], "student_prediction": sr["prediction"],
            "reference": sr["ground_truth"], "duration_s": round(dur, 2), "teacher_model": r.model, "prompt_version": ver,
            "cache_key": r.cache_key, "cached": r.cached, "attempts": r.attempts, "signature": r.data,
            "teacher_status": "teacher_hypothesis", "confirmed": False, "human_review_status": "pending",
            "evaluation_only": True, "training_eligible": False}


def cmd_signatures(ctx, a):
    R = recs(ctx)
    ids = a.ids.split(",") if a.ids else ctx.cfg["shortlist"] + ctx.cfg["controls"]
    out = ctx.out / "signatures_raw.jsonl"
    done = {r["badcase_id"] for r in read_jsonl(out)}
    todo = [i for i in ids if i not in done]
    sys_, user_t, schema, ver = ctx.prompt("signature")
    ctx.meter.snapshot(f"signatures_start:{len(todo)}")
    lock = threading.Lock()

    def work(cid):
        try:
            row = do_signature(ctx, R[cid], sys_, user_t, schema, ver)
        except CallFailed as e:
            with lock:
                append_jsonl(ctx.out / "failed.jsonl", {"time": now(), "stage": "signature", "id": cid, "kind": e.kind, "error": str(e)[:400]})
            print(f"FAIL {cid}: {e.kind}", flush=True)
            return
        with lock:
            append_jsonl(out, row)
        s = row["signature"]
        print(f"ok {cid}: {s['observed_error']['difference_type']} / {s['failed_step']['failure_type']} "
              f"conf={s['confidence']} uncertain={s['uncertain']} key={s['answer_key_check']['reference_supported']}", flush=True)

    with ThreadPoolExecutor(int(ctx.cfg["workers"])) as ex:
        list(ex.map(work, todo))
    ctx.meter.snapshot("signatures_end")
    print("budget", ctx.budget.snapshot(), flush=True)


# ------------------------------------------------------------ synthesis
def cmd_synthesis(ctx, a):
    ids = a.ids.split(",")
    assert len(ids) == 5, "K=5"
    S = {r["badcase_id"]: r for r in read_jsonl(ctx.out / "signatures_raw.jsonl")}
    sys_, user_t, schema, ver = ctx.prompt("synthesis")
    # only the abstract analysis goes in; question text, options and answers stay out of the synthesis prompt
    keep = ("observed_error", "required_reasoning", "failed_step", "hypothesized_error_mechanism", "alternative_explanations",
            "evidence_modality", "transferable_structure", "confidence", "uncertain")
    payload = []
    for i in ids:
        sg = S[i]["signature"]
        d = {k: sg[k] for k in keep}
        d["observed_error"] = {"difference_type": sg["observed_error"]["difference_type"]}
        d["key_evidence_abstract"] = [{"modality": e["modality"], "role": e["role"], "perceivability": e["perceivability"]}
                                      for e in sg["key_evidence"]]
        payload.append({"case_id": i, **d})
    user = fill(user_t, signatures_json=json.dumps(payload, ensure_ascii=False, indent=1),
                schema=json.dumps(schema, ensure_ascii=False, indent=1))
    ids_set = set(ids)

    def check(d):
        errs = schema_errors(schema, d)
        if not errs and {c["case_id"] for c in d["per_case_fit"]} != ids_set:
            errs.append(f"per_case_fit must cover exactly {sorted(ids_set)}")
        return errs
    ctx.meter.snapshot("synthesis_start")
    r = ctx.caller().call(ctx.req("k5_synthesis", "k5:" + "+".join(ids), sys_, user), check, ver)
    ctx.meter.snapshot("synthesis_end")
    write_json(ctx.out / "synthesis.json", {"protocol": PROTOCOL, "time": now(), "case_ids": ids, "teacher_model": r.model,
                                            "prompt_version": ver, "cache_key": r.cache_key, "input_payload": payload,
                                            "synthesis": r.data, "teacher_status": "teacher_hypothesis", "confirmed": False})
    print(json.dumps(r.data, ensure_ascii=False, indent=1)[:4000])
    print("budget", ctx.budget.snapshot(), flush=True)


# ------------------------------------------------------------ MIntRec2.0 verification
def mintrec_rows(ctx):
    import csv
    rows = list(csv.DictReader(open(Path(ctx.cfg["mintrec_audit"]) / "merged_annotations.csv", encoding="utf-8-sig")))
    by = {}
    for r in rows:
        by.setdefault(int(r["Dialogue_id"]), []).append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["Utterance_id"]))
    return by


def window(us, centre_lines, cfg):
    """Contiguous block of lines around the recall hits, within clip/size limits. Returns the selected rows."""
    v = cfg["verify"]
    idx = [i for i, u in enumerate(us) if int(u["Utterance_id"]) in centre_lines] or [0]
    lo, hi = min(idx), max(idx)
    lo, hi = max(0, lo - 3), min(len(us) - 1, hi + 3)

    def size(a, b):
        sel = us[a:b + 1]
        return (len(sel), sum(float(u["video_dur_s"] or 0) for u in sel),
                sum(os.path.getsize(Path("D:/dataset/MIntRec2.0") / u["video_dirs"] / u["video_file"]) for u in sel) / 1e6)
    while True:
        n, s, mb = size(lo, hi)
        if n <= v["max_clips"] and s <= v["max_clip_total_s"] and mb <= v["max_request_mb"]:
            break
        # shrink from the side farther from the hits
        if (min(idx) - lo) >= (hi - max(idx)) and lo < min(idx):
            lo += 1
        elif hi > max(idx):
            hi -= 1
        elif lo < hi:
            hi -= 1
        else:
            break
    return us[lo:hi + 1]


def verify_dialogue(ctx, did, spec, by, sys_, user_t, schema, ver, task="k5_mintrec_verify"):
    us = by[did]
    assert all(u["split"] == "train" for u in us), "train split only"
    hit_lines = set(spec.get("recall_hits", {}).get(str(did), []))
    sel = window(us, hit_lines, ctx.cfg)
    lines, media, prev_end, total = [], [], None, 0.0
    for u in sel:
        s, e = float(u["start_s"] or 0), float(u["end_s"] or 0)
        gap = "" if prev_end is None else f"{s - prev_end:+.2f}s"
        lines.append(f"{u['Utterance_id']} | {u['Start_timestamp']}-{u['End_timestamp']} | {gap} | {u['speaker_name']} | {u['Text']}")
        p = str(Path("D:/dataset/MIntRec2.0") / u["video_dirs"] / u["video_file"])
        media.append(Media("video", p, "video/mp4", label=f"Clip for line {u['Utterance_id']} | speaker {u['speaker_name']} | "
                                                          f"episode {u['Start_timestamp']}-{u['End_timestamp']}"))
        total += float(u["video_dur_s"] or 0)
        prev_end = e
    mech = {k: spec[k] for k in ("mechanism_id", "shared_mechanism", "necessary_scene_conditions", "optional_scene_conditions")}
    user = fill(user_t, mechanism_json=json.dumps(mech, ensure_ascii=False, indent=1), dialogue_id=did, n_clips=len(sel),
                transcript="\n".join(lines), schema=json.dumps(schema, ensure_ascii=False, indent=1))
    cond_ids = {c["id"] for c in spec["necessary_scene_conditions"]}
    line_ids = {int(u["Utterance_id"]) for u in sel}

    def check(d):
        errs = schema_errors(schema, d)
        if errs:
            return errs
        if not cond_ids <= {c["id"] for c in d["conditions"]}:
            errs.append(f"conditions must cover {sorted(cond_ids)}")
        for c in d["conditions"]:
            for ev in c["evidence"]:
                if ev["line"] not in line_ids:
                    errs.append(f"condition {c['id']} cites line {ev['line']} not in the attached clips {sorted(line_ids)}")
        return errs
    r = ctx.caller().call(ctx.req(task, f"mi2_d{did}", sys_, user, media, total), check, ver)
    return {"protocol": PROTOCOL, "stage": "mintrec_verify", "time": now(), "dialogue_id": did, "split": "train",
            "source": sel[0]["Source"], "lines_sent": sorted(line_ids), "n_clips": len(sel), "clip_total_s": round(total, 2),
            "recall_hits": sorted(hit_lines), "mechanism_id": spec["mechanism_id"], "teacher_model": r.model,
            "prompt_version": ver, "cache_key": r.cache_key, "cached": r.cached, "verification": r.data,
            "teacher_status": "teacher_hypothesis", "human_review_status": "pending", "training_eligible": False}


def cmd_smoke(ctx, a):
    spec = read_json(ROOT / a.spec) if a.spec else {"mechanism_id": "smoke", "shared_mechanism": "smoke test: describe each clip",
                                                   "necessary_scene_conditions": [{"id": "N1", "condition": "two or more speakers", "observable_as": "different speakers"}],
                                                   "optional_scene_conditions": [], "recall_hits": {}}
    by = mintrec_rows(ctx)
    sys_, user_t, schema, ver = ctx.prompt("verify")
    ctx.cfg = {**ctx.cfg, "verify": {**ctx.cfg["verify"], "max_clips": 4}}
    ctx.meter.snapshot("smoke_start")
    row = verify_dialogue(ctx, int(a.dialogue), spec, by, sys_, user_t, schema, ver, task="k5_mintrec_smoke")
    ctx.meter.snapshot("smoke_end")
    write_json(ctx.out / "smoke_multiclip.json", row)
    print(json.dumps({k: row[k] for k in ("dialogue_id", "lines_sent", "n_clips", "clip_total_s")}),
          json.dumps(row["verification"]["conditions"], ensure_ascii=False)[:800])
    print("budget", ctx.budget.snapshot(), flush=True)


def cmd_verify(ctx, a):
    spec = read_json(ROOT / a.spec)
    by = mintrec_rows(ctx)
    dids = [int(x) for x in a.dialogues.split(",")][: int(ctx.cfg["verify"]["max_dialogues"])]
    out = ctx.out / "mintrec_verify.jsonl"
    done = {r["dialogue_id"] for r in read_jsonl(out)}
    todo = [d for d in dids if d not in done]
    sys_, user_t, schema, ver = ctx.prompt("verify")
    ctx.meter.snapshot(f"verify_start:{len(todo)}")
    lock = threading.Lock()

    def work(did):
        try:
            row = verify_dialogue(ctx, did, spec, by, sys_, user_t, schema, ver)
        except CallFailed as e:
            with lock:
                append_jsonl(ctx.out / "failed.jsonl", {"time": now(), "stage": "verify", "id": did, "kind": e.kind, "error": str(e)[:400]})
            print(f"FAIL d{did}: {e.kind}", flush=True)
            return
        with lock:
            append_jsonl(out, row)
        v = row["verification"]
        print(f"ok d{did}: match={v['overall_match']} feasible={v['question_feasible']} evidence={v['evidence_complete']['status']} "
              f"outside={v['outside_knowledge_needed']['status']} shortcuts={len(v['text_shortcut_lines'])}", flush=True)

    with ThreadPoolExecutor(int(ctx.cfg["workers"])) as ex:
        list(ex.map(work, todo))
    ctx.meter.snapshot("verify_end")
    print("budget", ctx.budget.snapshot(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["signatures", "synthesis", "smoke", "verify"])
    ap.add_argument("--ids")
    ap.add_argument("--spec")
    ap.add_argument("--dialogue")
    ap.add_argument("--dialogues")
    a = ap.parse_args()
    ctx = Ctx()
    {"signatures": cmd_signatures, "synthesis": cmd_synthesis, "smoke": cmd_smoke, "verify": cmd_verify}[a.cmd](ctx, a)


if __name__ == "__main__":
    main()

"""Social-mind QA V1 (2026-11-28, user-approved, cap $3 list, gemini-3.8-flash).
Evidence card -> question generation with in-scene distractors -> unchanged gdqa verifiers (text Q-only x2,
+transcript x2, AV blind, audit). Writes only outputs/smqa_v1/. Does not touch gdqa / local_m2 outputs.

  python tools/smqa_v1.py dry                   build prompts, no API
  python tools/smqa_v1.py run --approved        API
  python tools/smqa_v1.py score                 offline
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import yaml
import gdqa_pilot as G
from rsi_mvp.jsonio import append_jsonl, read_jsonl, write_json
from rsi_mvp.modules import fill
from rsi_mvp.teacher import CallFailed, now

SC = yaml.safe_load(open(ROOT / "configs" / "smqa_v1.yaml", encoding="utf-8"))
ARM = "smqa"
PROTO = "smqa-v1"
_orig_decide = G.decide


def cfg_v1():
    cfg = G.load_cfg()
    o = SC["teacher_override"]
    cfg["teacher"]["model"] = o["model"]
    cfg["teacher"]["max_output_tokens_by_task"] = {**cfg["teacher"].get("max_output_tokens_by_task", {}),
                                                   **SC["max_output_tokens_by_task"]}
    cfg["pricing_unverified"] = {"price_in_per_m": o["price_in_per_m"], "price_out_per_m": o["price_out_per_m"]}
    cfg["output_dir"], cfg["shared_cache_dir"] = SC["output_dir"], SC["shared_cache_dir"]
    cfg["runs"] = {"v1": {"budget": SC["budget"]}}
    cfg["arms"][ARM] = {"block": None}
    cfg["n_questions_per_arm"] = SC["max_questions_per_dialogue"]
    return cfg


def windowed(cfg):
    by = G.mintrec_rows(cfg)
    return {d["id"]: [u for u in by[d["id"]] if d["lines"][0] <= int(u["Utterance_id"]) <= d["lines"][1]]
            for d in SC["dialogues"]}


def card_validator(sch, D):
    utts = {c["utt"]: c for c in D["clips"]}

    def check(d):
        errs = G.schema_errors(sch, d)
        if errs:
            return errs
        ids = {e["id"] for e in d["entries"]}
        for e in d["entries"]:
            if e["utt"] not in utts:
                errs.append(f"{e['id']}: line {e['utt']} not in scene")
        bad = set(d["candidate_points"]) - ids
        if bad:
            errs.append(f"candidate_points cite unknown ids {sorted(bad)}")
        if d["scene_verdict"] == "usable" and not d["candidate_points"]:
            errs.append("usable scene needs candidate_points")
        return errs
    return check


def make_card(ctx, D, dry=False):
    sys_t, user_t = G.prompt("smqa_card_v1")
    sch = G.schema("smqa_card_v1")
    user = fill(user_t, dialogue_id=D["id"], n_clips=len(D["clips"]), clip_total_s=D["total_s"], transcript=D["transcript"],
                schema=json.dumps(sch, ensure_ascii=False, indent=1))
    if dry:
        return sys_t, user
    r = ctx.caller().call(ctx.req("smqa_card", f"d{D['id']}", sys_t, user, D["media"], D["total_s"]),
                          card_validator(sch, D), "smqa-card-v1")
    return {"protocol": PROTO, "stage": "card", "time": now(), "dialogue_id": D["id"], "teacher_model": r.model,
            "cache_key": r.cache_key, "cached": r.cached, "usage": r.usage, "output": r.data, **G.STATUS}


def gen_check(sch, D, n_q, cfg, card):
    base = G.gen_validator(sch, D, ARM, n_q, cfg)
    cids = {e["id"] for e in card["entries"]}

    def check(d):
        errs = base(d)
        if errs:
            return errs
        for q in d["questions"]:
            bad = set(q["card_entries"]) - cids
            if bad:
                errs.append(f"{q['qid']}: card_entries unknown {sorted(bad)}")
            for o in q["options"]:
                if o["role"] != "correct" and not o["ruled_out_by"].strip():
                    errs.append(f"{q['qid']}: option {o['label']} needs ruled_out_by")
        return errs
    return check


def generate(ctx, D, card, dry=False):
    n_q = int(SC["max_questions_per_dialogue"])
    sys_t, user_t = G.prompt("smqa_generate_v1")
    sch = G.schema("smqa_qa_v1")
    system = fill(sys_t, max_q=n_q)
    user = fill(user_t, dialogue_id=D["id"], n_clips=len(D["clips"]), clip_total_s=D["total_s"], transcript=D["transcript"],
                card=json.dumps(card, ensure_ascii=False, indent=1), max_q=n_q,
                schema=json.dumps(sch, ensure_ascii=False, indent=1))
    if dry:
        return system, user
    r = ctx.caller().call(ctx.req("smqa_generate", f"d{D['id']}", system, user, D["media"], D["total_s"]),
                          gen_check(sch, D, n_q, ctx.cfg, card), "smqa-gen-v1")
    return {"protocol": PROTO, "stage": "generate", "time": now(), "dialogue_id": D["id"], "arm": ARM,
            "teacher_model": r.model, "cache_key": r.cache_key, "cached": r.cached, "attempts": r.attempts,
            "usage": r.usage, "output": r.data, **G.STATUS}


def decide_v1(q, v, D, cfg):
    status, hard, review, m = _orig_decide(q, v, D, cfg)
    tq = v.get("text_qonly") or []
    if "shortcut:question_options_only" in hard:
        if not (tq and all(r["correct"] and r["confidence"] in ("medium", "high") for r in tq)):
            hard.remove("shortcut:question_options_only"); review.append("shortcut:question_options_only_single_run")
    if "tom:single_utterance_inference" in hard:      # user 2026-11-28: not mechanically low quality
        hard.remove("tom:single_utterance_inference"); review.append("tom:single_utterance_inference")
    hard, review = sorted(set(hard)), sorted(set(review))
    status = "auto_rejected" if hard else ("needs_review" if review else "auto_accepted")
    return status, hard, review, m


def cmd_dry(a):
    cfg = cfg_v1(); by = windowed(cfg)
    for d in SC["dialogues"]:
        D = G.dialogue(cfg, by, d["id"])
        s, u = make_card(None, D, dry=True)
        print(f"d{d['id']}: clips={len(D['clips'])} total={D['total_s']}s mb={D['mb']:.1f} card_prompt_chars={len(s)+len(u)}")
    fake = {"entries": [{"id": "c1"}], "candidate_points": ["c1"], "scene_verdict": "usable", "skip_reason": ""}
    s, u = generate(None, D, fake, dry=True); print("gen prompt ok", len(s) + len(u))


def cmd_run(a):
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    cfg = cfg_v1(); by = windowed(cfg)
    ctx = G.Ctx(cfg, "v1")
    card_p, gen_p, ver_p = ctx.out / "cards.jsonl", ctx.out / "generated.jsonl", ctx.out / "verified.jsonl"
    done_c = {r["dialogue_id"]: r for r in read_jsonl(card_p)}
    done_g = {r["dialogue_id"]: r for r in read_jsonl(gen_p)}
    done_v = {r["uid"] for r in read_jsonl(ver_p)}
    ctx.snapshot("run_start:smqa_v1")
    for d in SC["dialogues"]:
        did = d["id"]; D = G.dialogue(cfg, by, did)
        try:
            c = done_c.get(did) or make_card(ctx, D)
        except CallFailed as e:
            append_jsonl(ctx.out / "failed.jsonl", {"time": now(), "stage": "card", "id": did, "kind": e.kind, "error": str(e)[:400]})
            print("FAIL card", did, e.kind, flush=True); continue
        if did not in done_c:
            append_jsonl(card_p, c)
        co = c["output"]
        print(f"card d{did} entries={len(co['entries'])} cand={co['candidate_points']} verdict={co['scene_verdict']}", flush=True)
        if co["scene_verdict"] != "usable":
            continue
        try:
            g = done_g.get(did) or generate(ctx, D, co)
        except CallFailed as e:
            append_jsonl(ctx.out / "failed.jsonl", {"time": now(), "stage": "generate", "id": did, "kind": e.kind, "error": str(e)[:400]})
            print("FAIL gen", did, e.kind, flush=True); continue
        if did not in done_g:
            append_jsonl(gen_p, g)
        print(f"gen d{did} q={len(g['output']['questions'])} skipped={len(g['output']['skipped'])}", flush=True)
        for q in g["output"]["questions"]:
            uid = f"d{did}:{ARM}:{q['qid']}"
            if uid in done_v:
                continue
            v = G.verify_question(ctx, D, ARM, q)
            append_jsonl(ver_p, {"protocol": PROTO, "time": now(), "dialogue_id": did, "arm": ARM, "qid": q["qid"], **v, **G.STATUS})
            print(f"ver {uid} errors={len(v['errors'])}", flush=True)
        ctx.snapshot(f"dialogue_done:{did}")
    ctx.snapshot("run_end:smqa_v1")
    print("budget", ctx.budget.snapshot(), flush=True)
    cmd_score(a)


def cmd_score(a):
    cfg = cfg_v1(); G.decide = decide_v1
    out = ROOT / cfg["output_dir"] / "v1"
    G.summarize = lambda rows, skipped, gens: {"by_arm": {"n": len(rows), "status": dict(__import__("collections").Counter(r["status"] for r in rows))}}
    G.score(cfg, out, windowed(cfg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dry", "run", "score"])
    ap.add_argument("--approved", action="store_true"); a = ap.parse_args()
    {"dry": cmd_dry, "run": cmd_run, "score": cmd_score}[a.cmd](a)

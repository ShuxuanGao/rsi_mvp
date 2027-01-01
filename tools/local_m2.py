"""Local M2 pilot (2026-11-28). Thin wrapper over tools/gdqa_pilot.py: same generator skeleton, same verifiers,
same decide() rules as Global. Only the arm block (prompts/local_m2_arm_v1.md) and the dialogue windows differ.
Optional slots: the model may skip any or all. Records keep arm="global" internally for compatibility with
gdqa_pilot.score(); pipeline="local_m2" marks them.

  python tools/local_m2.py run --approved        (API, cap from configs/local_m2_v1.yaml)
  python tools/local_m2.py score                 offline; also: score-global-smoke
Rescoring rule shared by Local and Global (user instruction 2026-11-28): a question-only text hit in a single run is
not enough to reject; hard reject only if every question-only run is a confident hit, otherwise needs_review.
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))
import yaml
import gdqa_pilot as G
from rsi_mvp.jsonio import append_jsonl, read_jsonl, write_json
from rsi_mvp.teacher import CallFailed, now

LCFG = yaml.safe_load(open(ROOT / "configs" / "local_m2_v1.yaml", encoding="utf-8"))
_orig_decide = G.decide
_orig_load = G.load_cfg


def load_cfg_override():
    """Teacher switch 2026-11-28 (gateway dropped gemini-4-neon). Applies to Local and Global smoke alike."""
    cfg = _orig_load()
    o = LCFG.get("teacher_override") or {}
    if o:
        cfg["teacher"]["model"] = o["model"]
        cfg["pricing_unverified"] = {"price_in_per_m": o["price_in_per_m"], "price_out_per_m": o["price_out_per_m"]}
    return cfg


G.load_cfg = load_cfg_override


def decide_v2(q, v, D, cfg):
    status, hard, review, m = _orig_decide(q, v, D, cfg)
    tq = v.get("text_qonly") or []
    if "shortcut:question_options_only" in hard:
        allc = tq and all(r["correct"] and r["confidence"] in ("medium", "high") for r in tq)
        if not allc:
            hard = [h for h in hard if h != "shortcut:question_options_only"]
            review = sorted(set(review) | {"shortcut:question_options_only_single_run"})
            status = "auto_rejected" if hard else "needs_review"
    return status, hard, review, m


def cfg_local():
    cfg = G.load_cfg()
    cfg["output_dir"], cfg["shared_cache_dir"] = LCFG["output_dir"], LCFG["shared_cache_dir"]
    n = int(LCFG["n_slots"])
    slot = {"category": LCFG["slot_category"], "diagnosis": "M2 (n6-ef_YHeJU_q6_0 and 3 neon hypotheses)",
            "hypothesis": "The student reads a sincere-looking surface at face value and misses the hostile or mocking intent.",
            "rule": "Optional. Only a distinct instance of the M2 structure; see the task text."}
    cfg["arms"]["global"] = {"block": LCFG["arm_block"], "slots": [slot] * n}
    cfg["n_questions_per_arm"] = n
    cfg["runs"] = {"pilot": {"budget": LCFG["budget"]}}
    return cfg


def windowed(cfg):
    by = G.mintrec_rows(cfg)
    return {d["id"]: [u for u in by[d["id"]] if d["lines"][0] <= int(u["Utterance_id"]) <= d["lines"][1]]
            for d in LCFG["dialogues"]}


def cmd_run(a):
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    cfg = cfg_local(); by = windowed(cfg)
    ctx = G.Ctx(cfg, "pilot")
    gen_p, ver_p = ctx.out / "generated.jsonl", ctx.out / "verified.jsonl"
    done_g = {r["dialogue_id"] for r in read_jsonl(gen_p)}; done_v = {r["uid"] for r in read_jsonl(ver_p)}
    ctx.snapshot("run_start:local_m2")
    for d in LCFG["dialogues"]:
        did = d["id"]; D = G.dialogue(cfg, by, did)
        if did in done_g:
            row = next(r for r in read_jsonl(gen_p) if r["dialogue_id"] == did)
        else:
            try:
                row = G.generate(ctx, D, "global")
            except CallFailed as e:
                append_jsonl(ctx.out / "failed.jsonl", {"time": now(), "stage": "generate", "id": did, "kind": e.kind,
                                                        "error": str(e)[:400]}); print("FAIL gen", did, e.kind); continue
            row["pipeline"], row["boundary"] = "local_m2", d.get("boundary")
            append_jsonl(gen_p, row)
        print(f"gen d{did} q={len(row['output']['questions'])} skipped={len(row['output']['skipped'])}", flush=True)
        for q in row["output"]["questions"]:
            uid = f"d{did}:global:{q['qid']}"
            if uid in done_v:
                continue
            v = G.verify_question(ctx, D, "global", q)
            append_jsonl(ver_p, {"protocol": "local-m2-v1", "time": now(), "dialogue_id": did, "arm": "global",
                                 "qid": q["qid"], **v, **G.STATUS})
            print(f"ver {uid} errors={len(v['errors'])}", flush=True)
        ctx.snapshot(f"dialogue_done:{did}")
    ctx.snapshot("run_end:local_m2")
    print("budget", ctx.budget.snapshot(), flush=True)
    cmd_score(a)


def cmd_score(a):
    cfg = cfg_local(); G.decide = decide_v2
    G.score(cfg, ROOT / cfg["output_dir"] / "pilot", windowed(cfg))


def cmd_run_global_smoke(a):
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    cfg = G.load_cfg()
    cfg["output_dir"] = "outputs/gdqa_pilot_v1/smoke_flash38"[: -len("/smoke_flash38")]
    a2 = argparse.Namespace(run="smoke", mock=False, approved=True, dialogues=None)
    G.decide = decide_v2
    G.cmd_run(cfg, a2)


def cmd_score_global_smoke(a):
    cfg = G.load_cfg(); src = ROOT / cfg["output_dir"] / "smoke"; dst = src / "rescored_v2rule"
    dst.mkdir(exist_ok=True)
    for f in ("generated.jsonl", "verified.jsonl"):
        shutil.copy(src / f, dst / f)
    G.decide = decide_v2
    G.score(cfg, dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "score", "run-global-smoke", "score-global-smoke"])
    ap.add_argument("--approved", action="store_true"); a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "score-global-smoke": cmd_score_global_smoke, "run-global-smoke": cmd_run_global_smoke}[a.cmd](a)

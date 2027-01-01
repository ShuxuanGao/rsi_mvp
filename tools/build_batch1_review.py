"""Batch 1 human-review pack. Offline, no API calls. Never writes human_review.jsonl (reviewer-owned).
Outputs in outputs/rsi_v1_batch1/human_review/:
  review_pack.md          every QA (accepted + rejected): question, options, evidence, verifier results, frames,
                          and an assistant pre-label (NOT a verdict) on ToM vs action recognition
  prelabels.jsonl         the pre-labels, machine-readable
  parser_coverage.md      annotation non-walk actions vs parsed object events per video (bottleneck check)
  human_review_template.jsonl  one line per QA for the reviewer to fill (verdict, tom_type, notes)
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "outputs" / "rsi_v1_batch1"
OUT = B / "human_review"; OUT.mkdir(exist_ok=True)
# Pre-labels by the assistant after reading each QA; categories:
#   tom_intention   goal not readable from the current action or the immediately following one
#   action_prediction  "goal" = the next visible action a few seconds later (ordinary action anticipation)
#   action_recognition answer readable from the frame at the target moment (e.g. object already in hand)
PRE = {
 "rsiv1_muma3679_X1_I3_1": ("action_prediction", "Goal = next action 2-4 s later (picks up magazine). Accepted only because both text-only trials picked the 'sit on sofa' lure; same template as 3688, which was rejected."),
 "rsiv1_muma1641_X1_I1_1": ("weak_tom_intention", "Distal goal revealed ~17 s later in another room; needs tracking across rooms, but it is still 'goal = eventual outcome'. Ambiguity risk: option B ('carry it while walking out') is also true."),
 "rsiv1_muma1662_X1_I3_1": ("action_recognition", "She opens the cabinet while holding the wineglass; B is the only option mentioning the wineglass. Rejection looks correct."),
 "rsiv1_muma1850_X1_I3_1": ("action_prediction", "Walk -> opens fridge next. Rejection looks correct."),
 "rsiv1_muma1603_X1_I1_1": ("weak_tom_intention", "Same pattern as 1641 (folder -> desk). Rejected only for timestamp_mismatch: check whether the timestamps are really wrong or the rejection is a false reject."),
 "rsiv1_muma3688_X1_I3_1": ("action_prediction", "Walk into room -> picks up toy next. Rejection looks correct."),
}
rows = {}
for l in open(B / "qa_all.jsonl", encoding="utf-8"):
    r = json.loads(l); rows[r["qa_id"]] = r
md = ["# RSI V1 Batch 1 人工审核材料", "",
      "每题附助手预标注（仅供参考，不是判定）。最终判定写入 `human_review_template.jsonl` 后另存为 `../human_review.jsonl`。", "",
      "预标注类别：`tom_intention` 真正的意图推理；`weak_tom_intention` 目标=最终结果，需跨时段追踪；"
      "`action_prediction` 目标=几秒后的下一个可见动作；`action_recognition` 目标时刻画面即可读出答案。", ""]
pre_rows, tmpl = [], []
for qid in sorted(rows, key=lambda q: (rows[q]["auto_verdict"] != "auto_accepted", q)):
    r = rows[qid]; qc = r["quality_checks"]; lab, why = PRE.get(qid, ("unlabelled", ""))
    md += [f"## {qid}", f"- 视频: `{r['video']['path']}` ({r['video']['duration_s']} s, {r['video']['stratum']})",
           f"- 能力/子类: {r['target_capability']} / {r['subtype']}；自动判定: **{r['auto_verdict']}** {r['reject_reasons']}",
           f"- 目标时刻: {r['episode'].get('target_moment_s')} s；心理状态目标: {r['episode'].get('mental_state_target')}", "",
           f"**Q:** {r['question']}", ""] + [f"- {k}{' ✅' if k == r['answer'] else ''}: {v} ({r['distractor_roles'].get(k, 'answer')})" for k, v in r["options"].items()] + [
           "", "**证据:**"] + [f"- {e['t_start']}–{e['t_end']} s: {e['description']}" for e in r["evidence"]] + [
           "", "**推理链:**"] + [f"{c['step']}. [{c['kind']}] {c['claim']}" for c in r["cot"]] + [
           "", f"**核验:** blind={qc['blind'].get('answer')}（{qc['blind'].get('confidence')}）；text-only={[t.get('mapped_answer') for t in qc['text_only']]}；"
           f"audit={json.dumps(qc.get('audit'), ensure_ascii=False)[:300]}；tom={json.dumps(qc.get('tom'), ensure_ascii=False)[:300]}",
           "", f"**助手预标注:** `{lab}` — {why}", ""] + [f"![{f['path']}](../{f['path']})" for f in r["evidence_frames"]] + ["", "---", ""]
    pre_rows.append({"qa_id": qid, "prelabel": lab, "rationale": why, "by": "assistant", "is_verdict": False})
    tmpl.append({"qa_id": qid, "verdict": None, "tom_type": None, "answer_correct": None, "notes": "",
                 "allowed_verdict": ["accept", "reject", "fix"], "allowed_tom_type": ["tom_intention", "weak_tom_intention", "action_prediction", "action_recognition", "belief_knowledge"]})
(OUT / "review_pack.md").write_text("\n".join(md), encoding="utf-8")
with open(OUT / "prelabels.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in pre_rows)
tp = OUT / "human_review_template.jsonl"
if not tp.exists():
    with open(tp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in tmpl)
# parser coverage
ann = json.loads(Path("D:/dataset/MuMA-ToM/training_set/annotation.json").read_text(encoding="utf-8"))
sel = json.loads((B / "selection.json").read_text(encoding="utf-8"))["videos"]
vids = {}
for l in open(B / "videos.jsonl", encoding="utf-8"):
    v = json.loads(l); vids[v["video_id"]] = v
OBJ = re.compile(r"grab|pick|open|close|put|place", re.I)
pc = ["# 视频解析覆盖率（annotation 只作对照，不作证据）", "",
      "parsed_obj 是用关键词粗算的物体交互事件数，需要人工看帧确认。", "",
      "| video | stratum | 时长 s | annotation 非 walk 动作 | 解析事件数 | 解析出的物体交互 | 结果 |", "|---|---|---|---|---|---|---|"]
ta = tp_ = 0
for v in sel:
    vid = v["video_id"]; seq = [s for s in ann.get(vid) or [] if s and not s.startswith("[walk]")]
    ev = json.loads((B / "videos" / vid / "events.json").read_text(encoding="utf-8"))["events"]
    po = sum(bool(OBJ.search(json.dumps([e.get("action"), e.get("observation")]))) for e in ev)
    ta += len(seq); tp_ += po
    pc.append(f"| {vid} | {v['stratum']} | {v['duration_s']} | {len(seq)}: {'; '.join(seq)} | {len(ev)} | {po} | {vids[vid]['stop']} |")
pc += ["", f"合计：annotation 非 walk 动作 {ta} 个，解析出的物体交互约 {tp_} 个。"]
(OUT / "parser_coverage.md").write_text("\n".join(pc), encoding="utf-8")
print("qa", len(rows), "ann_nonwalk", ta, "parsed_obj", tp_)

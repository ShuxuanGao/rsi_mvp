"""Stratified 30-item human spot-check pack & offline review tool for the historical 117 V2 QAs.

Policy (§4.5):
- Read-only against `outputs/tqa_v2/export/rlvr_train.jsonl` and `audit/*.json`.
- NEVER mechanically flips `training_eligible=false` to `true`.
- Writes all spot-check artifacts under `outputs/tqa_v3/spotcheck_117/`.

Usage:
  python tools/v3_spotcheck.py build
  python tools/v3_spotcheck.py score --results outputs/tqa_v3/spotcheck_117/human_spotcheck_results.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp.jsonio import read_json, read_jsonl, write_json  # noqa: E402
from rsi_mvp.v3.config import load_v3_config, resolve_path  # noqa: E402


def stratified_sample_117(rows: list[dict[str, Any]], *, n_strict: int = 15, n_standard: int = 15, seed: int = 20261208) -> list[dict[str, Any]]:
    """Deterministic stratified sampling across tier, show, run, target_category, and capability."""
    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    used_dids: set[int] = set()

    for tier, quota in (("valid_strict", n_strict), ("valid_standard", n_standard)):
        pool = [r for r in rows if r["quality_tier"] == tier]
        # Group by (show, run, target_category) to guarantee full stratum coverage
        buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            lb = r["labels"]
            buckets[(lb["show"], lb["run"], lb["target_category"])].append(r)
        for xs in buckets.values():
            xs.sort(key=lambda x: x["id"])
            rng.shuffle(xs)

        chosen_tier: list[dict[str, Any]] = []
        # Round-robin across strata, prioritizing non-superstore shows and diverse capabilities
        keys = sorted(buckets.keys(), key=lambda k: (k[0] == "superstore", k[1], k[2]))
        cap_counts: Counter = Counter()
        while len(chosen_tier) < quota and any(buckets.values()):
            progress = False
            for k in keys:
                if len(chosen_tier) >= quota:
                    break
                if not buckets[k]:
                    continue
                # Prefer under-represented capability and unseen dialogue_id
                buckets[k].sort(
                    key=lambda r: (
                        int(r["id"].split("-")[2]) in used_dids,
                        cap_counts[r["labels"]["capability"]],
                        r["id"],
                    )
                )
                item = buckets[k].pop(0)
                chosen_tier.append(item)
                used_dids.add(int(item["id"].split("-")[2]))
                cap_counts[item["labels"]["capability"]] += 1
                progress = True
            if not progress:
                break
        picked.extend(chosen_tier)
    picked.sort(key=lambda r: (r["quality_tier"], r["labels"]["run"], r["id"]))
    return picked


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Track B Historical 117 QA — Stratified 30-Item Human Spot-Check</title>
<style>
body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; max-width: 1100px; background: #f8fafc; color: #0f172a; }
.card { background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px; margin-bottom: 18px; }
.meta { font-size: 13px; color: #475569; margin-bottom: 8px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; margin-right: 6px; background: #e2e8f0; }
.strict { background: #dcfce7; color: #166534; }
.std { background: #fef3c7; color: #92400e; }
.opts div { margin: 4px 0; padding: 6px 10px; border-radius: 6px; background: #f1f5f9; }
.gold { border-left: 4px solid #16a34a; font-weight: 600; }
.controls { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; padding-top: 12px; border-top: 1px solid #e2e8f0; }
label { font-size: 13px; display: flex; flex-direction: column; gap: 4px; }
select, input, textarea { padding: 6px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }
.toolbar { position: sticky; top: 0; background: #0f172a; color: #fff; padding: 12px 16px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; z-index: 10; }
button { background: #2563eb; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
button:hover { background: #1d4ed8; }
</style>
</head>
<body>
<div class="toolbar">
  <div><strong>Historical 117 QA — Stratified 30-Item Spot-Check</strong> &nbsp;|&nbsp; <span id="prog">0/30 reviewed</span></div>
  <div><button onclick="exportJsonl()">Export human_spotcheck_results.jsonl</button></div>
</div>
<p style="font-size:13px;color:#475569;">Note: Watch each local MP4 video directly before revealing/grading gold. This tool never modifies <code>rlvr_train.jsonl</code> automatically.</p>
<div id="root"></div>
<script>
const ITEMS = __ITEMS_JSON__;
const STATE = JSON.parse(localStorage.getItem('v3_spotcheck_117') || '{}');
function save() {
  localStorage.setItem('v3_spotcheck_117', JSON.stringify(STATE));
  const done = ITEMS.filter(x => (STATE[x.id] || {}).gold_correct).length;
  document.getElementById('prog').textContent = `${done}/${ITEMS.length} reviewed`;
}
function upd(id, field, val) {
  STATE[id] = STATE[id] || {id};
  STATE[id][field] = val;
  save();
}
function render() {
  const root = document.getElementById('root');
  root.innerHTML = '';
  ITEMS.forEach((it, idx) => {
    const st = STATE[it.id] || {};
    const div = document.createElement('div');
    div.className = 'card';
    const tierCls = it.quality_tier === 'valid_strict' ? 'strict' : 'std';
    div.innerHTML = `
      <div class="meta">
        <strong>#${idx+1} ${it.id}</strong>
        <span class="badge ${tierCls}">${it.quality_tier}</span>
        <span class="badge">${it.show}</span>
        <span class="badge">${it.run}</span>
        <span class="badge">${it.target_category}</span>
        <span class="badge">${it.capability}</span>
        <span class="badge">clip_cov=${it.clip_coverage}</span>
      </div>
      <div style="margin:6px 0;font-size:13px;"><strong>Video:</strong> <code>${it.video_abs_path}</code> (${it.duration_s}s)</div>
      <div style="font-size:16px;font-weight:600;margin:8px 0;">${it.question}</div>
      <div class="opts">
        ${['A','B','C','D'].map(l => `<div class="${l===it.gold_answer?'gold':''}"><strong>${l}.</strong> ${it.options[l]} ${l===it.gold_answer?'[GOLD]':''}</div>`).join('')}
      </div>
      <div style="font-size:12px;color:#475569;margin-top:8px;">
        Q-only hits: ${it.qonly_hits}/2 | Blind answer: ${it.blind_answer} (anchor=${it.blind_anchor}) | N-gram hits: ${it.ngram_hits.join(', ') || 'none'}
      </div>
      <div class="controls">
        <label>Human Blind Answer
          <select onchange="upd('${it.id}','human_answer',this.value)">
            <option value="">--</option>
            ${['A','B','C','D','cannot_determine'].map(v=>`<option value="${v}" ${st.human_answer===v?'selected':''}>${v}</option>`).join('')}
          </select>
        </label>
        <label>Gold Uniquely Correct?
          <select onchange="upd('${it.id}','gold_correct',this.value)">
            <option value="">--</option>
            ${['yes','no','ambiguous'].map(v=>`<option value="${v}" ${st.gold_correct===v?'selected':''}>${v}</option>`).join('')}
          </select>
        </label>
        <label>Guessable Without Video?
          <select onchange="upd('${it.id}','shortcut_without_video',this.value)">
            <option value="">--</option>
            ${['no','yes_likely','yes_obvious'].map(v=>`<option value="${v}" ${st.shortcut_without_video===v?'selected':''}>${v}</option>`).join('')}
          </select>
        </label>
        <label>Video Locating Clear?
          <select onchange="upd('${it.id}','locating_clear',this.value)">
            <option value="">--</option>
            ${['yes','partial','no'].map(v=>`<option value="${v}" ${st.locating_clear===v?'selected':''}>${v}</option>`).join('')}
          </select>
        </label>
        <label>Blocking Issue
          <input type="text" value="${(st.blocking_issue||'').replace(/"/g,'&quot;')}" onchange="upd('${it.id}','blocking_issue',this.value)" placeholder="none / wrong_gold / shortcut / gap...">
        </label>
        <label>Notes
          <input type="text" value="${(st.notes||'').replace(/"/g,'&quot;')}" onchange="upd('${it.id}','notes',this.value)" placeholder="brief observation">
        </label>
      </div>
    `;
    root.appendChild(div);
  });
  save();
}
function exportJsonl() {
  const lines = ITEMS.map(it => JSON.stringify({id: it.id, quality_tier: it.quality_tier, gold_answer: it.gold_answer, ...(STATE[it.id]||{})}));
  const blob = new Blob([lines.join('\\n') + '\\n'], {type: 'application/jsonl'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'human_spotcheck_results.jsonl';
  a.click();
}
render();
</script>
</body>
</html>
"""


def cmd_build(cfg: dict[str, Any]) -> None:
    exp_path = resolve_path(cfg, cfg["paths"]["history_runs"]["v2_export"])
    audit_dir = exp_path.parent / "audit"
    out_dir = resolve_path(cfg, cfg["paths"]["spotcheck_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(read_jsonl(exp_path))
    sample = stratified_sample_117(rows, n_strict=15, n_standard=15, seed=20261208)

    pack_items: list[dict[str, Any]] = []
    for r in sample:
        rid = r["id"]
        au = read_json(audit_dir / f"{rid}.json")
        ver = au.get("verification") or {}
        tq = ver.get("text_qonly") or []
        sb = ver.get("student_blind") or {}
        vid_abs = str((ROOT / r["media"]["video"]).resolve())
        pack_items.append({
            "id": rid,
            "dialogue_id": int(rid.split("-")[2]),
            "quality_tier": r["quality_tier"],
            "run": r["labels"]["run"],
            "show": r["labels"]["show"],
            "target_category": r["labels"]["target_category"],
            "capability": r["labels"]["capability"],
            "video_rel_path": r["media"]["video"],
            "video_abs_path": vid_abs,
            "duration_s": r["media"]["duration_s"],
            "question": r["prompt"]["question"],
            "options": r["prompt"]["options"],
            "gold_answer": r["answer"],
            "qonly_hits": sum(1 for x in tq if x.get("correct") and x.get("confidence") in ("medium", "high")),
            "blind_answer": sb.get("answer"),
            "blind_anchor": sb.get("anchor"),
            "clip_coverage": r["leak_check"]["clip_coverage"],
            "ngram_hits": r["leak_check"]["intentbench_ngram_hits"],
            "current_training_eligible": r["training_eligible"],
        })

    # Write JSONL
    with (out_dir / "spotcheck_30.jsonl").open("w", encoding="utf-8") as f:
        for it in pack_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # Write CSV template
    csv_cols = [
        "id", "dialogue_id", "quality_tier", "run", "show", "target_category", "capability",
        "video_abs_path", "question", "opt_A", "opt_B", "opt_C", "opt_D", "gold_answer",
        "qonly_hits", "clip_coverage", "human_answer", "gold_correct", "shortcut_without_video",
        "locating_clear", "blocking_issue", "notes",
    ]
    with (out_dir / "spotcheck_30.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for it in pack_items:
            w.writerow({
                "id": it["id"],
                "dialogue_id": it["dialogue_id"],
                "quality_tier": it["quality_tier"],
                "run": it["run"],
                "show": it["show"],
                "target_category": it["target_category"],
                "capability": it["capability"],
                "video_abs_path": it["video_abs_path"],
                "question": it["question"],
                "opt_A": it["options"]["A"],
                "opt_B": it["options"]["B"],
                "opt_C": it["options"]["C"],
                "opt_D": it["options"]["D"],
                "gold_answer": it["gold_answer"],
                "qonly_hits": it["qonly_hits"],
                "clip_coverage": it["clip_coverage"],
                "human_answer": "",
                "gold_correct": "",
                "shortcut_without_video": "",
                "locating_clear": "",
                "blocking_issue": "",
                "notes": "",
            })

    # Write standalone HTML review page
    html = HTML_TEMPLATE.replace("__ITEMS_JSON__", json.dumps(pack_items, ensure_ascii=False))
    (out_dir / "review_117_spotcheck.html").write_text(html, encoding="utf-8")

    summary = {
        "source_total": len(rows),
        "sample_size": len(pack_items),
        "by_tier": dict(Counter(x["quality_tier"] for x in pack_items)),
        "by_run": dict(Counter(x["run"] for x in pack_items)),
        "by_show": dict(Counter(x["show"] for x in pack_items)),
        "by_target": dict(Counter(x["target_category"] for x in pack_items)),
        "by_capability": dict(Counter(x["capability"] for x in pack_items)),
        "unique_dialogues": len({x["dialogue_id"] for x in pack_items}),
        "training_eligible_auto_modified": False,
        "outputs": [
            str(out_dir / "spotcheck_30.jsonl"),
            str(out_dir / "spotcheck_30.csv"),
            str(out_dir / "review_117_spotcheck.html"),
        ],
    }
    write_json(out_dir / "spotcheck_30_manifest.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_score(results_path: Path) -> None:
    rows = list(read_jsonl(results_path))
    reviewed = [r for r in rows if r.get("gold_correct")]
    if not reviewed:
        print(json.dumps({"reviewed": 0, "status": "no_completed_reviews"}, indent=2))
        return
    gold_ok = sum(1 for r in reviewed if r.get("gold_correct") == "yes")
    ans_agree = sum(1 for r in reviewed if r.get("human_answer") == r.get("gold_answer"))
    shortcut_yes = sum(1 for r in reviewed if str(r.get("shortcut_without_video", "")).startswith("yes"))
    by_tier = {}
    for tier in ("valid_strict", "valid_standard"):
        sub = [r for r in reviewed if r.get("quality_tier") == tier]
        if sub:
            by_tier[tier] = {
                "n": len(sub),
                "gold_ok_rate": round(sum(1 for r in sub if r["gold_correct"] == "yes") / len(sub), 3),
                "human_answer_agree_rate": round(sum(1 for r in sub if r.get("human_answer") == r.get("gold_answer")) / len(sub), 3),
                "shortcut_rate": round(sum(1 for r in sub if str(r.get("shortcut_without_video", "")).startswith("yes")) / len(sub), 3),
            }
    gold_rate = round(gold_ok / len(reviewed), 3)
    report = {
        "reviewed": len(reviewed),
        "gold_correct_rate": gold_rate,
        "human_answer_agree_rate": round(ans_agree / len(reviewed), 3),
        "shortcut_without_video_rate": round(shortcut_yes / len(reviewed), 3),
        "by_tier": by_tier,
        "passes_90pct_gold_gate": gold_rate >= 0.90 and len(reviewed) >= 30,
        "note": "Passing human spot-check + 2fps fingerprint coverage >=0.85 + split isolation are ALL required before manually creating a training-eligible export.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p_s = sub.add_parser("score")
    p_s.add_argument("--results", required=True)
    args = ap.parse_args()
    cfg = load_v3_config()
    if args.cmd == "build":
        cmd_build(cfg)
    else:
        cmd_score(Path(args.results))


if __name__ == "__main__":
    main()

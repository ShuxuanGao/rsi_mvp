"""Human-readable per-video and per-QA report from a finished run directory."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .jsonio import read_json, read_jsonl


def build(out_dir: Path) -> str:
    s = read_json(out_dir / "run_summary.json")
    acc = read_jsonl(out_dir / "verified_qa.jsonl")
    rej = read_jsonl(out_dir / "rejected_qa.jsonl")
    L = [f"# Run report: {s['run_name']}{' (MOCK, not data)' if s['mock'] else ''}", "",
         f"Finished {s['finished_at']}. Teacher: `{s['teacher']}`, input mode: `{s['input_mode']}`.", "",
         "## Per video", "",
         "| video | status | events (usable/total) | people | supported targets | generated | passed | reject reasons |",
         "|---|---|---|---|---|---|---|---|"]
    for r in s["videos"]:
        if r["status"] != "ok":
            L.append(f"| {r['video_id']} | {r['status']}: {r.get('reason', '')} | | | | | | |")
            continue
        L.append(f"| {r['video_id']} | ok | {r.get('events_usable', '-')}/{r.get('events_total', '-')} | "
                 f"{r.get('people', '-')} | {', '.join(r.get('supported_targets', [])) or 'none'} | "
                 f"{r.get('qa_generated', 0)} | {r.get('qa_passed', 0)} | "
                 f"{'; '.join(r.get('reject_reasons', [])) or '-'} |")
    L += ["", "## Feasibility by video", "", "| video | event_seq | object_state | info_visibility | belief | social_goal |",
          "|---|---|---|---|---|---|"]
    for r in s["videos"]:
        f = r.get("feasibility")
        if f:
            L.append(f"| {r['video_id']} | " + " | ".join(f[c] for c in ("event_sequence", "object_state_tracking",
                     "information_visibility", "belief_tracking", "social_goal")) + " |")
    rc = Counter(x.split(":")[0] for q in rej for x in q["filter_reasons"])
    L += ["", f"## Totals: {s['totals']['qa_generated']} generated, {s['totals']['qa_passed']} passed, "
              f"{s['totals']['qa_rejected']} rejected", "", "Reject reason counts: " +
          (", ".join(f"{k} {v}" for k, v in rc.most_common()) or "none"), "",
          f"API: {s['api']}", ""]
    for title, rows in (("Passed QA", acc), ("Rejected QA", rej)):
        L += [f"## {title}", ""]
        for q in rows:
            L += [f"### {q['sample_id']} ({q['target_capability']}, {q['difficulty']})", "",
                  f"**Q:** {q['question']}", "",
                  *[f"- {k}) {v}{'  ✅' if k == q['answer'] else ''}" for k, v in q["options"].items()], "",
                  "**CoT:**", *[f"{c['step']}. {c['claim']} (events {', '.join(c['event_ids'])}; t={c['timestamps_s']})"
                                 for c in q["cot"]], "",
                  "**Evidence frames:** " + ", ".join(f"`{f['path']}` (t={f['frame_time_s']}s, {f['event_id']})"
                                                      for f in q.get("evidence_frames", [])), ""]
            v = q["verification"]
            b = v.get("blind", {})
            L.append(f"- Blind verifier: {b.get('answer', b.get('error'))} (conf {b.get('confidence', '-')}, "
                     f"other defensible {b.get('other_defensible_options', '-')}, issues {b.get('issues', '-')})")
            L.append("- Text-only: " + ", ".join(str(t.get("mapped_answer", t.get("error"))) for t in v.get("text_only", [])))
            a = v.get("audit", {})
            if "claims" in a:
                L.append("- Claim audit: " + ", ".join(f"{c['claim_id']}={c['verdict']}" for c in a["claims"]) +
                         f"; identity {a['identity_consistent']}, order {a['temporal_order_correct']}, "
                         f"unique {a['answer_unique']}, unobservable {a['requires_unobservable_info']}")
            if q["filter_reasons"]:
                L.append(f"- **Filter reasons:** {', '.join(q['filter_reasons'])}")
            L.append("")
    return "\n".join(L)

#!/usr/bin/env python3
"""Offline tests for the SIV-Bench Full official-protocol adapter. No GPU, no model, no network.
Usage: python -I -X utf8 tests/test_offline.py <TSV> <HF file list json or origin listing> <official_ref dir>
"""
import ast
import json
import os
import random
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import score_sivfull  # noqa: E402
import sivfull_official_verbatim as V  # noqa: E402
from sivfull_protocol import (build_manifest, build_video_prompt, load_manifest, load_tsv,  # noqa: E402
                              max_new_tokens_for, option_texts, qa_src_from_manifest, rows_for_unit)

TSV, FILELIST, REF = sys.argv[1:4]
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        fails.append(name)


# T1 verbatim official functions
src = open(os.path.join(REF, "evaluate_sivbench.py"), encoding="utf-8").read()
mine = open(os.path.join(HERE, "..", "tools", "sivfull_official_verbatim.py"), encoding="utf-8").read()
get = lambda s, n: ast.get_source_segment(s, next(x for x in ast.parse(s).body if getattr(x, "name", None) == n))
for fn in ("split_answer_string", "parse_model_answers", "is_correct"):
    check(f"T1 verbatim {fn}", get(src, fn) == get(mine, fn))
check("T1 verbatim LETTER_TO_INDEX", "LETTER_TO_INDEX = {" in mine and
      re.search(r"LETTER_TO_INDEX = \{.*?\}", src, re.S).group(0) == re.search(r"LETTER_TO_INDEX = \{.*?\}", mine, re.S).group(0))

# T2 prompt block identical to official siv_bench.py build_prompt
off = open(os.path.join(REF, "siv_bench.py"), encoding="utf-8").read()
check("T2 official question block format in siv_bench.py",
      "prompt += 'Q{}: {}\\n'.format(i + 1, sub.iloc[i]['question'])" in off and
      "prompt += f'    {sub.iloc[i][\"options\"]}\\n'" in off)

# T3 manifest: counts and flags, nothing dropped
d = json.load(open(FILELIST, encoding="utf-8"))
files = {s["rfilename"] for s in d["siblings"]} if isinstance(d, dict) else set(d)
paths = {r["video_path"] for r in load_tsv(TSV)}
avail = {p for p in paths if "origin/" + p in files}
m = build_manifest(TSV, avail)
s = m["summary"]
check("T3 all 8728 rows kept", s["n_rows"] == 8728 and len(m["questions"]) == 8728)
check("T3 evaluable 8247 QA / 1051 videos", s["n_evaluable_qa"] == 8247 and s["n_evaluable_videos"] == 1051,
      f"{s['n_evaluable_qa']}/{s['n_evaluable_videos']}")
check("T3 missing 481 QA / 93 videos", s["n_missing_video_qa"] == 481 and s["n_missing_video_videos"] == 93)
check("T3 gt_letter_not_in_options == 8", s["flags_all"]["gt_letter_not_in_options"] == 8, str(s["flags_all"]))
print("     summary:", json.dumps(s))
with tempfile.TemporaryDirectory() as td:
    mp = os.path.join(td, "m.json")
    json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    check("T3 manifest sha verifies on reload", load_manifest(mp)["manifest_sha256"] == m["manifest_sha256"])
    m2 = build_manifest(TSV, avail)
    check("T3 manifest deterministic", m2["manifest_sha256"] == m["manifest_sha256"])

# T4 prompt / budget
u0 = m["units"][0]
p0 = build_video_prompt(rows_for_unit(m, u0))
check("T4 prompt has Fig.18 header + Q1", p0.startswith("You are evaluating a video") and "\nQ1: " in p0)
budgets = [max_new_tokens_for(rows_for_unit(m, u)) for u in m["units"]]
check("T4 budget <= cap and >= options need", max(budgets) <= 4096 and min(budgets) >= 56,
      f"max={max(budgets)} mean={sum(budgets)/len(budgets):.0f}")

# T5 official parser on synthetic outputs, through score_sivfull (level fix works)
qa_src = qa_src_from_manifest(m)
check("T5 qa_src order == prompt order", all(
    [q["question"] for q in it["QA_pairs"]["qa_pairs"]] == [r["question"] for r in rows_for_unit(m, u)]
    for it, u in zip(qa_src, m["units"])))
random.seed(0)
modes = {"oracle_text": [], "oracle_letter": [], "all_wrong": []}
raw = {k: {} for k in modes}
for u in m["units"]:
    rows = rows_for_unit(m, u)
    lines_t, lines_l, lines_w = [], [], []
    for i, r in enumerate(rows):
        texts = option_texts(r["options"])
        gi = r["correct_answer_index"]
        lines_t.append(f"{i+1}. {r['answer']}")
        lines_l.append(f"{i+1}. {r['gt_letter']}.")
        wrong = next((t for k, t in enumerate(texts) if k != gi and r["answer"].lower() not in t.lower()
                      and not t[:1].upper() == r["gt_letter"]), "zzz")
        lines_w.append(f"{i+1}. {wrong}")
    raw["oracle_text"][u["video_path"]] = {"video_path": u["video_path"], "raw_output": "\n".join(lines_t)}
    raw["oracle_letter"][u["video_path"]] = {"video_path": u["video_path"], "raw_output": "\n".join(lines_l)}
    raw["all_wrong"][u["video_path"]] = {"video_path": u["video_path"], "raw_output": "\n".join(lines_w)}
qmeta = {q["question_id"]: q for q in m["questions"]}
allv = {u["video_path"] for u in m["units"]}
res = {}
import io, contextlib
for k in raw:
    with contextlib.redirect_stdout(io.StringIO()):
        recs = score_sivfull.official_items(m, raw[k], allv)
    res[k] = score_sivfull.summarize(recs, qmeta)
    print(f"     {k}: official={res[k]['official']['overall']} strict={res[k]['strict']['overall']} "
          f"skipped={res[k]['official_skipped']}")
check("T5 level fix: nothing skipped for well-formed output", res["oracle_text"]["official_skipped"] == 0)
check("T5 oracle text ~100% (only known-bad GT rows can fail)", res["oracle_text"]["official"]["overall"]["acc"] >= 99.5)
# Official parser keys answers by question TEXT, so a repeated question inside one video gets the
# later answer. With letter answers this mis-scores only rows flagged duplicate_question_in_video.
with contextlib.redirect_stdout(io.StringIO()):
    recs_l = score_sivfull.official_items(m, raw["oracle_letter"], allv)
wrong_l = [r for r in recs_l if not r["correct"]]
check("T5 oracle letter: every miss is a duplicate_question_in_video row (official text-keyed mapping)",
      all("duplicate_question_in_video" in qmeta[r["question_id"]]["flags"] for r in wrong_l),
      f"misses={len(wrong_l)}")
check("T5 oracle letter on non-duplicate rows == 100%",
      res["oracle_letter"]["official"]["excluding_flagged_items"]["acc"] == 100.0,
      str(res["oracle_letter"]["official"]["excluding_flagged_items"]))
check("T5 strict denominator == 8247", res["oracle_text"]["strict"]["overall"]["total"] == 8247)
check("T5 wrong answers mostly wrong", res["all_wrong"]["official"]["overall"]["acc"] < 15,
      str(res["all_wrong"]["official"]["overall"]))

# T8 Corrected accuracy (position / question_id matching), same three synthetic answer sets
cres = {}
for k in raw:
    with contextlib.redirect_stdout(io.StringIO()):
        crecs = score_sivfull.corrected_items(m, raw[k], allv)
    cres[k] = score_sivfull.summarize(crecs, qmeta)
    print(f"     corrected {k}: official-rule={cres[k]['official']['overall']} strict={cres[k]['strict']['overall']} "
          f"skipped={cres[k]['official_skipped']}")
    check(f"T8 corrected {k}: one record per evaluable question_id",
          len(crecs) == 8247 and len({r['question_id'] for r in crecs}) == 8247)
bad_gt = {q["question_id"] for q in m["questions"] if q["evaluable"] and "gt_letter_not_in_options" in q["flags"]}
with contextlib.redirect_stdout(io.StringIO()):
    c_letter = score_sivfull.corrected_items(m, raw["oracle_letter"], allv)
    c_text = score_sivfull.corrected_items(m, raw["oracle_text"], allv)
miss_l = {r["question_id"] for r in c_letter if not r["correct"]}
miss_t = {r["question_id"] for r in c_text if not r["correct"]}
check("T8 corrected letter: duplicate-question errors gone (misses only on GT-letter-not-in-options rows)",
      miss_l <= bad_gt, f"misses={len(miss_l)} bad_gt={len(bad_gt)}")
check("T8 corrected letter >= 99.9%", cres["oracle_letter"]["official"]["overall"]["acc"] >= 99.9,
      str(cres["oracle_letter"]["official"]["overall"]))
check("T8 corrected text >= official text", cres["oracle_text"]["official"]["overall"]["correct"] >=
      res["oracle_text"]["official"]["overall"]["correct"], f"misses={sorted(miss_t)}")
check("T8 corrected wrong answers mostly wrong", cres["all_wrong"]["official"]["overall"]["acc"] < 15,
      str(cres["all_wrong"]["official"]["overall"]))
check("T8 official numbers unchanged by adding corrected",
      res["oracle_letter"]["official"]["overall"]["acc"] == 95.85, str(res["oracle_letter"]["official"]["overall"]))
# per-question position mapping: a duplicated question pair answered differently is scored independently
dup_unit = next(u for u in m["units"] if any("duplicate_question_in_video" in qmeta[i]["flags"] for i in u["question_ids"]))
rows = rows_for_unit(m, dup_unit)
mixed = "\n".join(f"{i+1}. {r['gt_letter']}." if i % 2 == 0 else f"{i+1}. zzz" for i, r in enumerate(rows))
with contextlib.redirect_stdout(io.StringIO()):
    cm = score_sivfull.corrected_items(m, {dup_unit["video_path"]: {"raw_output": mixed}}, {dup_unit["video_path"]})
exp = [i % 2 == 0 and r["gt_letter"] in "ABCDEFGHIJKLMN" and r["correct_answer_index"] >= 0 for i, r in enumerate(rows)]
check("T8 position mapping exact on a unit with duplicated questions", [r["correct"] for r in cm] == exp,
      dup_unit["video_path"])
# single-question unit without numbering -> official raw-answer rule
single = next(u for u in m["units"] if len(u["question_ids"]) == 1)
r1 = rows_for_unit(m, single)[0]
with contextlib.redirect_stdout(io.StringIO()):
    c1 = score_sivfull.corrected_items(m, {single["video_path"]: {"raw_output": r1["answer"]}}, {single["video_path"]})
    o1 = score_sivfull.official_items(m, {single["video_path"]: {"raw_output": r1["answer"]}}, {single["video_path"]})
check("T8 single-question unnumbered output scored like official", c1[0]["correct"] == o1[0]["correct"] == True)

# T6 unmodified official main() would skip everything (the bug we fix)
item = {"video_path": "x", "QA_pairs": {"qa_pairs": [{"question": "q", "answer": "a", "correct_answer_index": 0}]}}
with contextlib.redirect_stdout(io.StringIO()):
    parsed = V.parse_model_answers([item], {"x": "1. a"})
check("T6 official QA_src has no level -> official main would skip", parsed[0]["QA_pairs"]["qa_pairs"][0].get("level") is None)

# T7 end-to-end run dirs: Base/SFT same set, compare intersection, refuse mismatched manifest
with tempfile.TemporaryDirectory() as td:
    mp = os.path.join(td, "manifest.json")
    json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    proto = m["protocol"]
    for tag, mode, drop in (("base", "oracle_text", 0), ("sft", "all_wrong", 3)):
        rd = os.path.join(td, tag)
        os.makedirs(os.path.join(rd, "shard_0"))
        json.dump({"tag": tag, "model": tag, "protocol": proto, "manifest_sha256": m["manifest_sha256"]},
                  open(os.path.join(rd, "run_config.json"), "w"))
        with open(os.path.join(rd, "shard_0", "raw_predictions.jsonl"), "w", encoding="utf-8") as f:
            for u in m["units"][drop:]:
                f.write(json.dumps(raw[mode][u["video_path"]], ensure_ascii=False) + "\n")
    out = os.path.join(td, "summary.json")
    sys.argv = ["score", "--manifest", mp, "--out", out, os.path.join(td, "base"), os.path.join(td, "sft")]
    with contextlib.redirect_stdout(io.StringIO()):
        score_sivfull.main()
    rep = json.load(open(out, encoding="utf-8"))
    den = rep["denominators"]
    check("T7 common set excludes units missing in either run", den["common_completed_units"] == 1051 - 3,
          json.dumps(den))
    totals = {r["tag"]: r["strict"]["overall"]["total"] for r in rep["runs"].values()}
    check("T7 Base and SFT scored on identical QA set", len(set(totals.values())) == 1, str(totals))
    ctot = {r["tag"]: r["corrected"]["strict"]["overall"]["total"] for r in rep["runs"].values()}
    check("T7 corrected: Base and SFT identical QA set", len(set(ctot.values())) == 1 and set(ctot.values()) == set(totals.values()), str(ctot))
    bad = os.path.join(td, "sft", "run_config.json")
    json.dump({"tag": "sft", "model": "sft", "protocol": proto, "manifest_sha256": "x"}, open(bad, "w"))
    sys.argv = ["score", "--manifest", mp, os.path.join(td, "base"), os.path.join(td, "sft")]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            score_sivfull.main()
        check("T7 refuses mismatched manifest", False)
    except SystemExit as e:
        check("T7 refuses mismatched manifest", "different manifest" in str(e))

print("\nRESULT:", "ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)

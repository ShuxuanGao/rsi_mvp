"""Round-2 recall for K5-M1 (offline). Round 1 drew mostly hostile sarcasm (Taunt/Complain/Doubt labels) and failed
nc2 (playful framing) in 13/14 verified dialogues. Round 2 targets playful framing directly:
  - line labelled Joke or Flaunt, no explicit meta-statement ("just kidding", "sarcastic", ...) within 3 lines
  - another speaker speaks within 3 s after it (a reaction exists in the clips)
  - no gap >= 5 s on either side (decisive reaction is not in a gap)
  - excludes round-1 dialogues and the 10 pilot dialogues; official train split; >= 2 speakers
The mechanism and its conditions are NOT changed. Writes outputs/local_k5_v1/video_retrieval_spec_r2.json
(same mechanism fields as round 1, new recall_hits / selected_for_verification) and recall_candidates_r2.csv.

  python tools/local_k5_recall_r2.py [--n 8]
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import local_k5_recall as R1  # noqa: E402
from rsi_mvp.jsonio import read_json, write_json  # noqa: E402

OUT = ROOT / "outputs" / "local_k5_v1"
LABELS = {"Joke", "Flaunt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    spec1 = read_json(OUT / "video_retrieval_spec_r1.json")
    used = set(spec1["selected_for_verification"]) | R1.PILOT10
    by, dia = R1.load_mintrec()
    cands = []
    for did, us in by.items():
        d = dia[did]
        if did in used or d["splits"] != "train" or int(d["n_speakers"]) < 2:
            continue
        for i, u in enumerate(us):
            if u["Label"] not in LABELS or R1.EXPLICIT.search(u["Text"]):
                continue
            win = us[max(0, i - 3): i + 4]
            if any(R1.EXPLICIT.search(w["Text"]) for w in win):
                continue
            nxt = us[i + 1] if i + 1 < len(us) else None
            prv = us[i - 1] if i > 0 else None
            g_next = (R1.f(nxt["start_s"]) - R1.f(u["end_s"])) if nxt else None
            g_prev = (R1.f(u["start_s"]) - R1.f(prv["end_s"])) if prv else None
            if not (nxt and nxt["speaker_name"] != u["speaker_name"] and g_next is not None and g_next < 3.0):
                continue
            if (g_prev is not None and g_prev >= 5.0) or (g_next is not None and g_next >= 5.0):
                continue
            # prefer lines whose words are plain (no laugh words), named speakers, and a second reacting speaker
            nxt2 = us[i + 2] if i + 2 < len(us) else None
            two_reactors = bool(nxt2 and nxt2["speaker_name"] not in (u["speaker_name"], nxt["speaker_name"]))
            score = 2.0 + (0.5 if "person" not in u["speaker_name"].lower() else 0) + (0.5 if two_reactors else 0) \
                + (0.5 if u["Label"] == "Joke" else 0)
            cands.append({"dialogue_id": did, "source": u["Source"], "utt": int(u["Utterance_id"]), "speaker": u["speaker_name"],
                          "label": u["Label"], "text": u["Text"], "reacting_speaker": nxt["speaker_name"],
                          "reaction_gap_s": round(g_next, 2), "two_reactors": two_reactors, "score": score})
    best = {}
    for c in sorted(cands, key=lambda c: (-c["score"], c["dialogue_id"], c["utt"])):
        best.setdefault(c["dialogue_id"], c)
    ranked = sorted(best.values(), key=lambda c: (-c["score"], c["dialogue_id"]))
    quota = {"superstore": round(a.n * 0.43), "friends": round(a.n * 0.29)}
    quota["bigbang"] = a.n - sum(quota.values())
    pick, per = [], Counter()
    for c in ranked:
        if per[c["source"]] < quota[c["source"]]:
            pick.append(c)
            per[c["source"]] += 1
    with open(OUT / "recall_candidates_r2.csv", "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(cands[0].keys()) + ["selected_for_verification"])
        w.writeheader()
        sel = {(c["dialogue_id"], c["utt"]) for c in pick}
        for c in sorted(cands, key=lambda c: (-c["score"], c["dialogue_id"], c["utt"])):
            w.writerow({**c, "selected_for_verification": (c["dialogue_id"], c["utt"]) in sel})
    spec2 = copy.deepcopy(spec1)
    spec2["recall_round"] = 2
    spec2["recall_rules"] = {"R4_playful_label_with_reaction": "Joke/Flaunt line, no explicit meta-statement within 3 lines, "
                             "another speaker within 3 s, no >=5 s gap on either side; excludes round-1 and pilot-10 dialogues",
                             "why": "round 1 (Taunt/Complain/Doubt proxies) drew hostile sarcasm; nc2 absent in 13/14",
                             "caveat": "text/label proxies are recall aids only, never evidence of non-literal intent"}
    spec2["recall_hits"] = {str(c["dialogue_id"]): [c["utt"]] for c in pick}
    spec2["selected_for_verification"] = [c["dialogue_id"] for c in pick]
    write_json(OUT / "video_retrieval_spec_r2.json", spec2)
    print(f"round-2 lines {len(cands)}, dialogues {len(best)}, picked {len(pick)}")
    for c in pick:
        print(f"  d{c['dialogue_id']} {c['source']} utt{c['utt']} [{c['label']}] -> {c['reacting_speaker']} "
              f"({c['reaction_gap_s']}s) | {c['text'][:90]}")


if __name__ == "__main__":
    main()

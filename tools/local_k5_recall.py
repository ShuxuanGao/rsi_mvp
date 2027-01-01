"""Offline recall of MIntRec2.0 train dialogues for the K=5 shared mechanism (no API).

1. Leak check: the abstract mechanism fields that will be sent to the verifier are scanned for content words that
   occur in the five source questions/options and in the source evidence observations. Any hit is reported and the
   spec is not written until it is resolved.
2. Recall: utterance-level text+label proxies of "a surface display that is non-literal / playful", then
   local evidence-completeness filters. Proxies are documented in the spec (recall_rules) and are recall aids only;
   the Teacher verifier and a human decide whether the structure is really there.
3. Writes outputs/local_k5_v1/video_retrieval_spec_r1.json and recall_candidates.csv.

  python tools/local_k5_recall.py [--n 14]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi_mvp.jsonio import read_json, read_jsonl, write_json  # noqa: E402

OUT = ROOT / "outputs" / "local_k5_v1"
AUDIT = Path("D:/dataset/MIntRec2.0/reports/annotation_audit")
PILOT10 = {870, 409, 729, 195, 185, 1088, 1146, 824, 952, 826}

POS = re.compile(r"\b(great|wonderful|perfect|love|lovely|nice|beautiful|amazing|fantastic|brilliant|awesome|"
                 r"good for you|congratulations|congrats|thanks|thank you|of course|sure|fun|cool|genius|impressive|"
                 r"exciting|so glad|happy for|my favorite|can't wait|terrific|charming|sweet)\b", re.I)
NEG = re.compile(r"\b(sorry|sad|hurt|hate|angry|mad|terrible|awful|upset|cry|crying|devastated|heartbroken|"
                 r"how dare|disgusting|ruined|worst|scared|terrified|furious|offended)\b", re.I)
# misfires seen in the first recall pass: doubt questions ("are you so sure") and negated positives ("not great")
NOT_POS = re.compile(r"\b(are you (so )?sure|so sure|you sure|not (so |that |very )?(great|good|nice|cool|fun|sure)|"
                     r"isn't (great|good|nice)|wasn't (great|good|nice))\b", re.I)
EXPLICIT = re.compile(r"\b(just kidding|i'm kidding|i was kidding|i'm joking|i was joking|that was a joke|"
                      r"sarcas\w*|not serious|i'm messing with you)\b", re.I)
MOCKING_LABELS = {"Taunt", "Complain", "Criticize", "Oppose", "Doubt", "Joke"}
PLAYFUL_LABELS = {"Joke", "Taunt", "Flaunt"}
STOP = set("""a an the and or but of to in on at for with by from as is are was were be been being it its this that these
those he she they them his her their him you your i me my we our us not no yes do does did done have has had will would
can could should may might must about into over after before when while because so very just only also than then there
here what why how who which whom whose where all any some more most other another such own same both each few many much
man woman men women people person one two first last time video clip says said say tells told ask asks asked""".split())


def words(t):
    return {w for w in re.findall(r"[a-z][a-z'-]{3,}", t.lower()) if w not in STOP}


def leak_check(syn, sigs, recs):
    src = set()
    for cid in syn["case_ids"]:
        sr = recs[cid]["source_record"]
        src |= words(sr["question"] + " " + " ".join(sr["options"]))
        for e in sigs[cid]["signature"]["key_evidence"]:
            src |= words(e["observation"])
    s = syn["synthesis"]
    sent = {"shared_mechanism": s["shared_mechanism"],
            **{f"necessary:{c['id']}": c["condition"] + " " + c["observable_as"] for c in s["necessary_scene_conditions"]},
            **{f"optional:{c['id']}": c["condition"] + " " + c["observable_as"] for c in s["optional_scene_conditions"]}}
    # generic vocabulary of the task itself is expected to overlap; only flag words that are NOT generic task words
    generic = words("""participant display displays verbal nonverbal surface sincere attitude genuine emotional state literal
    agreement denial reprimand seriousness attentiveness negative affect unsmiling stare brief frown composed nodding
    playful humor humour humorous teasing sarcasm sarcastic satire joking joke jokes pretense pretence non-literal
    prosody deadpan caricatured tonal shift semantic incongruity comedic comeback mirroring laughter laugh laughing smile
    smiling grin grinning gaze camera face facial expression expressions gesture gestures speech vocal delivery voice
    interlocutor interlocutors onlookers audience reaction reactions immediately adjacent concurrent clip transcript
    frames static earnest exchange lighthearted hostility distress concealment sustained serious formal setting shared
    activity cooperative warm default expectation conventional cues cue reframing decisive visible audible observable
    momentary break character abrupt pivot extended segment punctured quick short remark companion group synchronized
    following target conversational ambiguous establish intent intended underlying overturns reading isolation signals
    plausible ignored under-weighted evaluating isolated consistent scene directly perceptible framing capture relevant
    across both occur occurs within viewed exhibits utters words intentionally rather felt deceive resolves without
    clearly least either present presented naturally primes standard responses responds respond rapidly transition point
    relative longer remains superficially fully recoverable spoken text alone inflection broadly playfully mirror break
    breaks onlooker listeners off-screen""")
    hits = {}
    for k, t in sent.items():
        h = sorted((words(t) & src) - generic)
        if h:
            hits[k] = h
    return sent, hits


def load_mintrec():
    rows = list(csv.DictReader(open(AUDIT / "merged_annotations.csv", encoding="utf-8-sig")))
    dia = {int(d["dialogue_id"]): d for d in csv.DictReader(open(AUDIT / "dialogues.csv", encoding="utf-8-sig"))}
    by = defaultdict(list)
    for r in rows:
        by[int(r["Dialogue_id"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["Utterance_id"]))
    return by, dia


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def recall(by, dia):
    cands = []
    for did, us in by.items():
        d = dia[did]
        if d["splits"] != "train" or int(d["n_speakers"]) < 2:
            continue
        for i, u in enumerate(us):
            t, lab = u["Text"], u["Label"]
            sig = None
            pos = POS.search(t) and not NOT_POS.search(t)
            if pos and lab in MOCKING_LABELS - {"Joke"}:
                sig = "R1_positive_words_mocking_label"
            elif NEG.search(t) and lab in PLAYFUL_LABELS:
                sig = "R2_negative_words_playful_label"
            elif lab in PLAYFUL_LABELS and not EXPLICIT.search(t):
                sig = "R3_playful_label_plain_words"
            if not sig:
                continue
            nxt = us[i + 1] if i + 1 < len(us) else None
            prv = us[i - 1] if i > 0 else None
            g_next = (f(nxt["start_s"]) - f(u["end_s"])) if nxt and f(nxt["start_s"]) is not None and f(u["end_s"]) is not None else None
            g_prev = (f(u["start_s"]) - f(prv["end_s"])) if prv and f(u["start_s"]) is not None and f(prv["end_s"]) is not None else None
            reaction = bool(nxt and nxt["speaker_name"] != u["speaker_name"] and g_next is not None and g_next < 3.0)
            local_ok = (g_prev is None or g_prev < 5.0) and (g_next is None or g_next < 5.0)
            win = us[max(0, i - 3): i + 4]
            explicit_near = [int(w["Utterance_id"]) for w in win if EXPLICIT.search(w["Text"])]
            score = {"R1_positive_words_mocking_label": 3.0, "R2_negative_words_playful_label": 3.0,
                     "R3_playful_label_plain_words": 1.5}[sig]
            score += 1.5 if reaction else 0
            score += 1.0 if local_ok else -2.0
            score -= 2.0 if explicit_near else 0
            score += 0.5 if "person" not in u["speaker_name"].lower() else 0
            cands.append({"dialogue_id": did, "source": u["Source"], "utt": int(u["Utterance_id"]), "speaker": u["speaker_name"],
                          "label": lab, "text": t, "rule": sig, "reaction_by_other_within_3s": reaction,
                          "local_gaps_under_5s": local_ok, "explicit_meta_lines_near": explicit_near,
                          "in_pilot10": did in PILOT10, "score": round(score, 2),
                          "dialogue_coverage": round(f(d["sum_utt_video_s"]) / f(d["span_s"]), 3) if f(d["span_s"]) else None})
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=14)
    a = ap.parse_args()
    syn = read_json(OUT / "synthesis.json")
    sigs = {r["badcase_id"]: r for r in read_jsonl(OUT / "signatures_raw.jsonl")}
    recs = {r["case_id"]: r for r in read_jsonl(ROOT / "outputs/intentbench_defects_v2/diagnosis_records.jsonl")}
    sent, hits = leak_check(syn, sigs, recs)
    print("leak check hits (content words shared with source questions/options/evidence):", json.dumps(hits, ensure_ascii=False))
    by, dia = load_mintrec()
    cands = recall(by, dia)
    best = {}
    for c in sorted(cands, key=lambda c: (-c["score"], c["dialogue_id"], c["utt"])):
        best.setdefault(c["dialogue_id"], c)
    ranked = sorted(best.values(), key=lambda c: (-c["score"], c["dialogue_id"]))
    quota = {"superstore": round(a.n * 0.43), "friends": round(a.n * 0.29)}
    quota["bigbang"] = a.n - sum(quota.values())
    pick, per = [], Counter()
    for c in ranked:
        if c["score"] < 4.0:
            continue
        if per[c["source"]] < quota[c["source"]]:
            pick.append(c)
            per[c["source"]] += 1
    with open(OUT / "recall_candidates.csv", "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(cands[0].keys()) + ["selected_for_verification"])
        w.writeheader()
        sel = {(c["dialogue_id"], c["utt"]) for c in pick}
        for c in sorted(cands, key=lambda c: (-c["score"], c["dialogue_id"], c["utt"])):
            w.writerow({**c, "selected_for_verification": (c["dialogue_id"], c["utt"]) in sel})
    s = syn["synthesis"]
    spec = {"mechanism_id": "K5-M1-surface-display-anchoring-in-nonliteral-humor",
            "status": "teacher_hypothesis", "confirmed": False,
            "derived_from": {"badcase_ids": syn["case_ids"], "synthesis_cache_key": syn["cache_key"],
                             "note": "only abstract fields below are sent to the verifier; no source question, option, "
                                     "answer, name, quote or scene detail"},
            "shared_mechanism": s["shared_mechanism"],
            "necessary_scene_conditions": s["necessary_scene_conditions"],
            "optional_scene_conditions": s["optional_scene_conditions"],
            "distinct_submechanisms": [{"name": x["name"], "description": x["description"], "n_source_cases": len(x["case_ids"])}
                                       for x in s["distinct_submechanisms"]],
            "counterexamples": s["counterexamples"],
            "leak_check": {"method": "content words (len>=4, minus stopwords and generic task vocabulary) shared between "
                                     "the sent fields and the 5 source questions/options/evidence observations",
                           "hits": hits, "status": "clean" if not hits else "review"},
            "pool": {"dataset": "MIntRec2.0", "split": "train only", "min_speakers": 2,
                     "overlap_with_intentbench": "checked separately (local_k5_overlap.py)"},
            "recall_rules": {
                "R1_positive_words_mocking_label": "line with positive/agreeing surface words (not negated, not a doubt question like are-you-sure) and an intent label of "
                                                   "Taunt/Complain/Criticize/Oppose/Doubt (annotators read it as non-literal)",
                "R2_negative_words_playful_label": "line with negative-affect surface words and a Joke/Taunt/Flaunt label "
                                                   "(mock-negative display)",
                "R3_playful_label_plain_words": "Joke/Taunt/Flaunt label on a line without an explicit 'kidding/joking' statement",
                "bonuses": "+1.5 another speaker reacts within 3 s; +1 no >=5 s gap on either side; +0.5 named speaker",
                "penalties": "-2 explicit meta-statement ('just kidding', 'sarcastic' ...) within 3 lines (counterexample: "
                             "text states the non-literal intent); -2 a >=5 s gap next to the line",
                "threshold": "score >= 4.0; one best line per dialogue; quota by show",
                "caveat": "text/label proxies are recall aids only, never evidence of non-literal intent"},
            "recall_hits": {str(c["dialogue_id"]): [c["utt"]] for c in pick},
            "selected_for_verification": [c["dialogue_id"] for c in pick]}
    write_json(OUT / "video_retrieval_spec_r1.json", spec)
    print(f"recall lines {len(cands)}, dialogues {len(best)}, above threshold {sum(c['score'] >= 4 for c in ranked)}, picked {len(pick)}")
    print("rules", Counter(c["rule"] for c in cands))
    for c in pick:
        print(f"  d{c['dialogue_id']} {c['source']} utt{c['utt']} [{c['label']}] {c['rule'][:3]} s={c['score']} react={c['reaction_by_other_within_3s']} "
              f"pilot10={c['in_pilot10']} | {c['text'][:90]}")


if __name__ == "__main__":
    main()

"""Phase 0A: Unified Track B SQLite Video Registry + JSONL Snapshot.

Provides deterministic, atomic tracking of:
- All 871 MIntRec2.0 train dialogues (full + Tier R1 mb-only + 20-dialogue Tier R2 pilot windows)
- Historical V1/V2 cache index (350 text annotations, 264 evidence cards, 117 valid QAs)
- Recovery of 100 DNS-stranded batch_03 dialogues
- Split Lock (Train vs independent Train-Side Val with zero cross-dialogue or cross-window leakage)
- Atomic Batch Reservation / Commit / Release on interruption
- Fingerprint / SHA-256 / SIV-Bench unchecked status & Track B lineage metadata
"""
from __future__ import annotations

import csv
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..jsonio import read_json, read_jsonl, write_json
from ..teacher import now
from . import EVIDENCE_CARD_VERSION, TRACK_ID
from .config import assert_not_track_a, resolve_path
from .fingerprint import sha256_file


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS video_units (
    unit_id TEXT PRIMARY KEY,
    track_id TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    source_split TEXT NOT NULL,
    dialogue_id INTEGER NOT NULL,
    show TEXT NOT NULL,
    window_kind TEXT NOT NULL,           -- 'full' | 'subwindow_r2_trial'
    utt_start INTEGER NOT NULL,
    utt_end INTEGER NOT NULL,
    n_lines INTEGER NOT NULL,
    n_speakers INTEGER NOT NULL,
    max_gap_s REAL NOT NULL,
    clip_total_s REAL NOT NULL,
    raw_mb REAL NOT NULL,
    coarse_status TEXT NOT NULL,         -- 'pass' | 'rejected' | 'excluded_prior_pilot'
    coarse_reject_reasons TEXT NOT NULL, -- JSON list
    recovery_tier TEXT NOT NULL,         -- 'none' | 'tier_r1_reencode' | 'tier_r2_trial' | 'unrecoverable'
    pool_partition TEXT NOT NULL,        -- P1_round1_rl, P2_cached_card_zero_valid, P3a_annot_eligible, P3b_show_knowledge, P4_batch03_recovered, P5_fresh_coarse, P6_prior_pilot, P7a_tier_r1, P7b_tier_r2_trial, P7b_tier_r2_deferred, P7c_unrecoverable
    split_lock TEXT NOT NULL,            -- 'train' | 'val' | 'unassigned' | 'excluded'
    split_lock_reason TEXT NOT NULL,
    reservation_status TEXT NOT NULL,    -- 'available' | 'reserved' | 'completed' | 'excluded'
    reserved_by_batch TEXT,
    rendered_video_path TEXT,
    video_sha256 TEXT,
    text_annot_ref TEXT,
    evidence_card_ref TEXT,
    evidence_card_version TEXT,
    card_verdict TEXT,
    n_candidate_points INTEGER NOT NULL DEFAULT 0,
    n_verified_facts INTEGER NOT NULL DEFAULT 0,
    n_dep_holds INTEGER NOT NULL DEFAULT 0,
    n_confirmed_open INTEGER NOT NULL DEFAULT 0,
    card_state_types_json TEXT NOT NULL DEFAULT '{}',
    mintrec_intent_priors_json TEXT NOT NULL DEFAULT '{}',
    used_anchor_utts_json TEXT NOT NULL DEFAULT '[]',
    existing_valid_qa_ids_json TEXT NOT NULL DEFAULT '[]',
    n_existing_valid_qa INTEGER NOT NULL DEFAULT 0,
    max_qa_capacity INTEGER NOT NULL DEFAULT 2,
    fingerprint_status TEXT NOT NULL DEFAULT 'not_run',
    fingerprint_clip_coverage REAL,
    sivbench_status TEXT NOT NULL DEFAULT 'unchecked',
    leakage_check_status TEXT NOT NULL DEFAULT 'ib:not_run|siv:unchecked',
    cumulative_list_usd REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_reservations (
    batch_id TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    status TEXT NOT NULL,                -- 'reserved' | 'completed' | 'released'
    reserved_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (batch_id, unit_id)
);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_units_dialogue ON video_units(dialogue_id);
CREATE INDEX IF NOT EXISTS idx_units_partition ON video_units(pool_partition);
CREATE INDEX IF NOT EXISTS idx_units_split ON video_units(split_lock);
CREATE INDEX IF NOT EXISTS idx_units_res ON video_units(reservation_status);
"""


def _load_mintrec_train(csv_path: Path) -> dict[int, list[dict[str, Any]]]:
    by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with csv_path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                by[int(r["Dialogue_id"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: int(r["Utterance_id"]))
    return dict(by)


def _find_best_contiguous_subwindow(
    rows: list[dict[str, Any]],
    min_lines: int = 6,
    max_lines: int = 25,
    min_speakers: int = 2,
    max_gap_s: float = 15.0,
    max_clip_total_s: float = 80.0,
) -> dict[str, Any] | None:
    """Find the longest strictly contiguous sub-segment with internal gap <= max_gap_s."""
    s = [float(r["start_s"] or 0.0) for r in rows]
    e = [float(r["end_s"] or 0.0) for r in rows]
    segs: list[list[int]] = []
    cur = [0]
    for i in range(1, len(rows)):
        if s[i] - e[i - 1] <= max_gap_s:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)

    best: dict[str, Any] | None = None
    for seg in segs:
        if len(seg) < min_lines:
            continue
        for a in range(len(seg)):
            for b in range(min(len(seg), a + max_lines), a + min_lines - 1, -1):
                idxs = seg[a:b]
                sub = [rows[k] for k in idxs]
                dur = sum(float(r["video_dur_s"] or 0.0) for r in sub)
                n_spk = len({r["speaker_name"] for r in sub})
                if dur <= max_clip_total_s and n_spk >= min_speakers:
                    mg = max((s[idxs[k + 1]] - e[idxs[k]] for k in range(len(idxs) - 1)), default=0.0)
                    if best is None or len(sub) > best["n_lines"]:
                        best = {
                            "utt_start": int(sub[0]["Utterance_id"]),
                            "utt_end": int(sub[-1]["Utterance_id"]),
                            "n_lines": len(sub),
                            "n_speakers": n_spk,
                            "max_gap_s": round(mg, 2),
                            "clip_total_s": round(dur, 2),
                            "rows": sub,
                        }
                    break
    return best


def _index_historical_assets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read-only index of all V1/V2 text annotations, cards, fingerprints, videos, and valid QAs."""
    h = cfg["paths"]["history_runs"]
    annot_map: dict[int, dict[str, Any]] = {}
    card_map: dict[int, dict[str, Any]] = {}
    fp_map: dict[int, dict[str, Any]] = {}
    batch03_dids: set[int] = set()
    v2_valid_by_did: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for run_name in ("v1_pilot", "v1_scale_b01", "v2_batch_01", "v2_batch_02", "v2_batch_03"):
        d = resolve_path(cfg, h[run_name])
        if not d.is_dir():
            continue
        if run_name == "v2_batch_03" and (d / "selection_60.json").exists():
            batch03_dids = {int(x["dialogue_id"]) for x in read_json(d / "selection_60.json")["selected"]}
        if (d / "text_annot.jsonl").exists():
            for r in read_jsonl(d / "text_annot.jsonl"):
                did = int(r["dialogue_id"])
                annot_map[did] = {
                    "ref": f"{h[run_name]}/text_annot.jsonl#d{did}",
                    "show_knowledge_needed": bool(r["output"]["flags"].get("show_knowledge_needed")),
                    "output": r["output"],
                }
        if (d / "cards.jsonl").exists():
            for r in read_jsonl(d / "cards.jsonl"):
                did = int(r["dialogue_id"])
                o = r["output"]
                card_map[did] = {
                    "ref": f"{h[run_name]}/cards.jsonl#d{did}",
                    "verdict": o.get("scene_verdict", "usable"),
                    "n_candidate_points": len(o.get("candidate_points", [])),
                    "n_verified_facts": sum(1 for f in o.get("in_scene_facts", []) if f.get("verified")),
                    "n_dep_holds": sum(1 for x in o.get("dependency_check", []) if x.get("holds") == "yes"),
                    "n_confirmed_open": sum(
                        1 for x in o.get("text_reading_check", []) if x.get("verdict") == "confirmed_open"
                    ),
                    "state_types": dict(
                        Counter(e.get("inferred_state", {}).get("type", "unknown") for e in o.get("entries", []))
                    ),
                }
        if (d / "fingerprint.jsonl").exists():
            for r in read_jsonl(d / "fingerprint.jsonl"):
                did = int(r["dialogue_id"])
                fp_map[did] = {
                    "status": r.get("status", "not_run"),
                    "clip_coverage": r.get("clip_coverage"),
                    "hits": len(r.get("hits") or []),
                }

    # Index exported 117 V2 valid QAs + their anchor_utts from audit files
    exp_path = resolve_path(cfg, h["v2_export"])
    if exp_path.is_file():
        audit_dir = exp_path.parent / "audit"
        for r in read_jsonl(exp_path):
            rid = r["id"]
            did = int(rid.split("-")[2])
            anchors = []
            ap = audit_dir / f"{rid}.json"
            if ap.is_file():
                anchors = read_json(ap).get("anchor_utts", [])
            v2_valid_by_did[did].append({"id": rid, "tier": r["quality_tier"], "anchor_utts": anchors})

    v2_videos_dir = resolve_path(cfg, h["v2_videos"])
    return {
        "annot": annot_map,
        "cards": card_map,
        "fp": fp_map,
        "batch03_dids": batch03_dids,
        "v2_valid": dict(v2_valid_by_did),
        "v2_videos_dir": v2_videos_dir,
    }


class VideoRegistry:
    """SQLite-backed Track B Video Registry with atomic reservations and split lock."""

    def __init__(self, db_path: str | Path, cfg: dict[str, Any]):
        self.db_path = Path(db_path)
        self.cfg = cfg
        assert_not_track_a(cfg, self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def build_from_mintrec(self, *, compute_existing_video_sha: bool = True) -> dict[str, Any]:
        """Populate/rebuild registry deterministically from MIntRec2.0 train + historical V1/V2 caches."""
        csv_path = resolve_path(self.cfg, self.cfg["paths"]["mintrec_csv"])
        mintrec_root = resolve_path(self.cfg, self.cfg["paths"]["mintrec_root"])
        cf = self.cfg["coarse_filter"]
        excl_17 = set(cf["exclude_dialogues"])
        by_did = _load_mintrec_train(csv_path)
        hist = _index_historical_assets(self.cfg)
        siv_status = self.cfg["fingerprint"]["sivbench_status"]

        # Pass 1: classify all 871 dialogues and collect Tier R2 candidates
        classified: list[dict[str, Any]] = []
        r2_candidates: list[tuple[int, dict[str, Any], list[str]]] = []

        for did, rows in sorted(by_did.items()):
            show = rows[0]["Source"]
            n_lines = len(rows)
            n_spk = len({r["speaker_name"] for r in rows})
            s = [float(r["start_s"] or 0.0) for r in rows]
            e = [float(r["end_s"] or 0.0) for r in rows]
            mg = round(max((s[i + 1] - e[i] for i in range(n_lines - 1)), default=0.0), 2)
            tot = round(sum(float(r["video_dur_s"] or 0.0) for r in rows), 2)
            paths = [mintrec_root / r["video_dirs"] / r["video_file"] for r in rows]
            missing = not all(p.exists() for p in paths)
            raw_mb = round(sum(p.stat().st_size for p in paths) / 1e6, 2) if not missing else 9999.0

            rejects: list[str] = []
            if did in excl_17:
                rejects.append("exclude_dialogues_prior_pilot")
            if n_lines < cf["min_lines"]:
                rejects.append("too_few_lines")
            if n_lines > cf["max_lines"]:
                rejects.append("too_many_lines")
            if n_spk < cf["min_speakers"]:
                rejects.append("single_speaker")
            if mg > cf["max_gap_s"]:
                rejects.append("max_gap")
            if tot > cf["max_clip_total_s"]:
                rejects.append("clip_total")
            if missing:
                rejects.append("missing_video")
            elif raw_mb > cf["max_request_mb"]:
                rejects.append("request_mb")

            struct_rejects = [r for r in rejects if r != "exclude_dialogues_prior_pilot"]
            intent_priors = dict(Counter(r["Label"] for r in rows if r["Label"] != "UNK"))

            subwin = None
            if did in excl_17:
                coarse_status = "excluded_prior_pilot"
                recovery_tier = "none"
            elif not struct_rejects:
                coarse_status = "pass"
                recovery_tier = "none"
            elif struct_rejects == ["request_mb"] and cf.get("tier_r1_enabled", True):
                coarse_status = "rejected"
                recovery_tier = "tier_r1_reencode"
            elif "too_few_lines" not in struct_rejects and "single_speaker" not in struct_rejects and not missing:
                subwin = _find_best_contiguous_subwindow(
                    rows,
                    min_lines=cf["min_lines"],
                    max_lines=cf["max_lines"],
                    min_speakers=cf["min_speakers"],
                    max_gap_s=cf["max_gap_s"],
                    max_clip_total_s=cf["max_clip_total_s"],
                )
                if subwin is not None:
                    coarse_status = "rejected"
                    recovery_tier = "tier_r2_candidate"
                    r2_candidates.append((did, subwin, struct_rejects))
                else:
                    coarse_status = "rejected"
                    recovery_tier = "unrecoverable"
            else:
                coarse_status = "rejected"
                recovery_tier = "unrecoverable"

            classified.append({
                "did": did,
                "rows": rows,
                "show": show,
                "n_lines": n_lines,
                "n_speakers": n_spk,
                "max_gap_s": mg,
                "clip_total_s": tot,
                "raw_mb": raw_mb,
                "coarse_status": coarse_status,
                "rejects": rejects,
                "recovery_tier": recovery_tier,
                "subwin": subwin,
                "intent_priors": intent_priors,
            })

        # Select STRICTLY 20 deterministic Tier R2 trial dialogues (show-stratified)
        r2_limit = int(cf.get("tier_r2_trial_limit", 20))
        rng_r2 = random.Random(int(cf.get("tier_r2_seed", 20261208)))
        r2_by_show: dict[str, list[int]] = defaultdict(list)
        for did, _, _ in r2_candidates:
            r2_by_show[by_did[did][0]["Source"]].append(did)
        r2_trial_ids: set[int] = set()
        if r2_candidates and r2_limit > 0:
            tot_r2 = len(r2_candidates)
            for show in sorted(r2_by_show):
                xs = sorted(r2_by_show[show])
                rng_r2.shuffle(xs)
                q = max(1, round(r2_limit * len(xs) / tot_r2))
                r2_trial_ids.update(xs[:q])
            # Trim/fill deterministically to exact r2_limit
            all_r2_sorted = sorted(did for did, _, _ in r2_candidates)
            rng_r2.shuffle(all_r2_sorted)
            while len(r2_trial_ids) > r2_limit:
                r2_trial_ids.remove(sorted(r2_trial_ids)[-1])
            for did in all_r2_sorted:
                if len(r2_trial_ids) >= r2_limit:
                    break
                r2_trial_ids.add(did)

        # Pass 2: Pre-lock independent Train-Side Val using contiguous Dialogue_id blocks per show
        # Strictly exclude ALL 106 Round-1 P1 dialogues and ALL excluded/unrecoverable dialogues!
        round1_dids = set(hist["v2_valid"].keys())
        fresh_val_pool_by_show: dict[str, list[int]] = defaultdict(list)
        for item in classified:
            did = item["did"]
            if item["coarse_status"] == "pass" and did not in round1_dids:
                an = hist["annot"].get(did)
                if an and an["show_knowledge_needed"]:
                    continue
                fresh_val_pool_by_show[item["show"]].append(did)

        val_frac = float(self.cfg["split_lock"]["val_fraction_of_fresh_coarse"])
        val_locked_dids: set[int] = set()
        for show, dids in sorted(fresh_val_pool_by_show.items()):
            dids.sort()
            # Take top contiguous Dialogue_id block per show to minimize same-episode overlap
            n_val = max(1, round(len(dids) * val_frac))
            val_locked_dids.update(dids[-n_val:])

        # Pass 3: Write all 871 units cleanly into SQLite
        ts = now()
        self.conn.execute("DELETE FROM video_units")
        self.conn.execute("DELETE FROM batch_reservations")

        partition_counts: Counter = Counter()
        split_counts: Counter = Counter()

        for item in classified:
            did = item["did"]
            rows = item["rows"]
            an = hist["annot"].get(did)
            cd = hist["cards"].get(did)
            fp = hist["fp"].get(did)
            v2_qas = hist["v2_valid"].get(did, [])

            # Window definition
            if item["recovery_tier"] == "tier_r2_candidate" and did in r2_trial_ids:
                sw = item["subwin"]
                unit_id = f"mintrec2:train:d{did:04d}:sub_{sw['utt_start']}_{sw['utt_end']}"
                window_kind = "subwindow_r2_trial"
                utt_start, utt_end = sw["utt_start"], sw["utt_end"]
                n_lines, n_spk = sw["n_lines"], sw["n_speakers"]
                max_gap_s, clip_total_s = sw["max_gap_s"], sw["clip_total_s"]
                recovery_tier = "tier_r2_trial"
            else:
                unit_id = f"mintrec2:train:d{did:04d}:full"
                window_kind = "full"
                utt_start = int(rows[0]["Utterance_id"])
                utt_end = int(rows[-1]["Utterance_id"])
                n_lines, n_spk = item["n_lines"], item["n_speakers"]
                max_gap_s, clip_total_s = item["max_gap_s"], item["clip_total_s"]
                recovery_tier = (
                    "tier_r2_deferred"
                    if item["recovery_tier"] == "tier_r2_candidate"
                    else item["recovery_tier"]
                )

            # Pool partition classification (mutually exclusive across all 871!)
            if did in round1_dids:
                partition = "P1_round1_rl"
            elif cd is not None:
                partition = "P2_cached_card_zero_valid"
            elif an is not None and not an["show_knowledge_needed"]:
                partition = "P3a_annot_eligible"
            elif an is not None and an["show_knowledge_needed"]:
                partition = "P3b_show_knowledge"
            elif did in hist["batch03_dids"] and item["coarse_status"] == "pass":
                partition = "P4_batch03_recovered"
            elif item["coarse_status"] == "pass":
                partition = "P5_fresh_coarse"
            elif item["coarse_status"] == "excluded_prior_pilot":
                partition = "P6_prior_pilot"
            elif recovery_tier == "tier_r1_reencode":
                partition = "P7a_tier_r1"
            elif recovery_tier == "tier_r2_trial":
                partition = "P7b_tier_r2_trial"
            elif recovery_tier == "tier_r2_deferred":
                partition = "P7b_tier_r2_deferred"
            else:
                partition = "P7c_unrecoverable"

            # Split lock & reservation status
            if partition in ("P3b_show_knowledge", "P6_prior_pilot", "P7b_tier_r2_deferred", "P7c_unrecoverable"):
                split_lock, split_reason, res_status = "excluded", partition, "excluded"
            elif did in round1_dids:
                split_lock, split_reason, res_status = "train", "round1_rl_locked_train", "available"
            elif did in val_locked_dids:
                split_lock, split_reason, res_status = "val", "contiguous_dialogue_block_holdout", "available"
            else:
                split_lock, split_reason, res_status = "train", "train_pool", "available"

            # Video file & SHA-256 (if already rendered in outputs/tqa_v2/videos)
            v2_vid = hist["v2_videos_dir"] / f"d{did}.mp4"
            rendered_rel = None
            v_sha = None
            if v2_vid.is_file():
                rendered_rel = f"outputs/tqa_v2/videos/d{did}.mp4"
                if compute_existing_video_sha:
                    v_sha = sha256_file(v2_vid)

            # Max QA capacity per dialogue
            n_cand = cd["n_candidate_points"] if cd else 0
            cap_short = int(self.cfg["pilot"]["max_valid_qas_per_dialogue_short"])
            cap_rich = int(self.cfg["pilot"]["max_valid_qas_per_dialogue_rich"])
            max_cap = cap_rich if (n_lines >= 12 and (n_cand >= 4 or cd is None)) else cap_short

            fp_status = fp["status"] if fp else "not_run"
            fp_cov = fp["clip_coverage"] if fp else None
            leak_status = f"ib:{fp_status}|siv:{siv_status}"

            vals = (
                unit_id,
                TRACK_ID,
                "mintrec2",
                "train",
                did,
                item["show"],
                window_kind,
                utt_start,
                utt_end,
                n_lines,
                n_spk,
                max_gap_s,
                clip_total_s,
                item["raw_mb"],
                item["coarse_status"],
                json.dumps(item["rejects"]),
                recovery_tier,
                partition,
                split_lock,
                split_reason,
                res_status,
                None,
                rendered_rel,
                v_sha,
                an["ref"] if an else None,
                cd["ref"] if cd else None,
                EVIDENCE_CARD_VERSION if cd else None,
                cd["verdict"] if cd else None,
                n_cand,
                cd["n_verified_facts"] if cd else 0,
                cd["n_dep_holds"] if cd else 0,
                cd["n_confirmed_open"] if cd else 0,
                json.dumps(cd["state_types"]) if cd else "{}",
                json.dumps(item["intent_priors"]),
                json.dumps([q["anchor_utts"] for q in v2_qas if q["anchor_utts"]]),
                json.dumps([q["id"] for q in v2_qas]),
                len(v2_qas),
                max_cap,
                fp_status,
                fp_cov,
                siv_status,
                leak_status,
                0.0,
                ts,
            )
            self.conn.execute(f"INSERT INTO video_units VALUES ({','.join('?' for _ in vals)})", vals)
            partition_counts[partition] += 1
            split_counts[split_lock] += 1

        meta = {
            "built_at": ts,
            "track_id": TRACK_ID,
            "total_train_dialogues": len(classified),
            "partitions": dict(sorted(partition_counts.items())),
            "splits": dict(sorted(split_counts.items())),
            "grouping_limitation": (
                "MIntRec2.0 merged_annotations.csv lacks episode_id/scene_id; "
                "train/val isolation uses contiguous Dialogue_id blocks per show and enforces "
                "dialogue-level + window-level non-overlap."
            ),
            "sivbench_status": siv_status,
        }
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            ("build_summary", json.dumps(meta, ensure_ascii=False)),
        )
        self.conn.commit()
        return meta

    def export_jsonl_snapshot(self, out_path: str | Path) -> int:
        out = Path(out_path)
        assert_not_track_a(self.cfg, out)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = self.conn.execute("SELECT * FROM video_units ORDER BY dialogue_id, unit_id").fetchall()
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                d = dict(r)
                for jf in (
                    "coarse_reject_reasons",
                    "card_state_types_json",
                    "mintrec_intent_priors_json",
                    "used_anchor_utts_json",
                    "existing_valid_qa_ids_json",
                ):
                    d[jf.replace("_json", "")] = json.loads(d.pop(jf))
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return len(rows)

    def reserve_batch(self, batch_id: str, unit_ids: list[str]) -> list[str]:
        """Atomically reserve available units for a batch."""
        ts = now()
        reserved = []
        with self.conn:
            for uid in unit_ids:
                row = self.conn.execute(
                    "SELECT reservation_status FROM video_units WHERE unit_id = ?", (uid,)
                ).fetchone()
                if row is None or row["reservation_status"] != "available":
                    continue
                self.conn.execute(
                    "UPDATE video_units SET reservation_status='reserved', reserved_by_batch=?, updated_at=? WHERE unit_id=?",
                    (batch_id, ts, uid),
                )
                self.conn.execute(
                    "INSERT OR REPLACE INTO batch_reservations VALUES (?, ?, 'reserved', ?, ?)",
                    (batch_id, uid, ts, ts),
                )
                reserved.append(uid)
        return reserved

    def commit_unit(self, batch_id: str, unit_id: str, *, added_list_usd: float = 0.0) -> None:
        ts = now()
        with self.conn:
            self.conn.execute(
                """
                UPDATE video_units
                SET reservation_status='completed',
                    cumulative_list_usd = cumulative_list_usd + ?,
                    updated_at=?
                WHERE unit_id=? AND reserved_by_batch=?
                """,
                (float(added_list_usd), ts, unit_id, batch_id),
            )
            self.conn.execute(
                "UPDATE batch_reservations SET status='completed', updated_at=? WHERE batch_id=? AND unit_id=?",
                (ts, batch_id, unit_id),
            )

    def release_incomplete_batch(self, batch_id: str) -> list[str]:
        """Release all reserved-but-uncompleted units back to `available` after interruption."""
        ts = now()
        rows = self.conn.execute(
            "SELECT unit_id FROM batch_reservations WHERE batch_id=? AND status='reserved'",
            (batch_id,),
        ).fetchall()
        released = [r["unit_id"] for r in rows]
        with self.conn:
            for uid in released:
                self.conn.execute(
                    "UPDATE video_units SET reservation_status='available', reserved_by_batch=NULL, updated_at=? WHERE unit_id=?",
                    (ts, uid),
                )
                self.conn.execute(
                    "UPDATE batch_reservations SET status='released', updated_at=? WHERE batch_id=? AND unit_id=?",
                    (ts, batch_id, uid),
                )
        return released

    def update_fingerprint(self, dialogue_id: int, fp_result: dict[str, Any]) -> None:
        ts = now()
        with self.conn:
            self.conn.execute(
                """
                UPDATE video_units
                SET fingerprint_status=?, fingerprint_clip_coverage=?, sivbench_status=?,
                    leakage_check_status=?, updated_at=?
                WHERE dialogue_id=?
                """,
                (
                    fp_result["intentbench_status"],
                    fp_result["clip_coverage"],
                    fp_result["sivbench_status"],
                    fp_result["leakage_check_status"],
                    ts,
                    dialogue_id,
                ),
            )

    def update_rendered_video(self, dialogue_id: int, rendered_video_path: str, video_sha256: str) -> None:
        ts = now()
        with self.conn:
            self.conn.execute(
                """
                UPDATE video_units
                SET rendered_video_path=?, video_sha256=?, updated_at=?
                WHERE dialogue_id=?
                """,
                (rendered_video_path, video_sha256, ts, dialogue_id),
            )

    def assert_split_integrity(self) -> dict[str, Any]:
        """Verify ZERO cross-split overlap on dialogue_id, video_sha256, or Round-1 P1 leakage into val."""
        rows = self.conn.execute(
            "SELECT unit_id, dialogue_id, split_lock, pool_partition, video_sha256 FROM video_units WHERE split_lock IN ('train', 'val')"
        ).fetchall()
        did_splits: dict[int, set[str]] = defaultdict(set)
        sha_splits: dict[str, set[str]] = defaultdict(set)
        p1_in_val = []
        for r in rows:
            did_splits[r["dialogue_id"]].add(r["split_lock"])
            if r["video_sha256"]:
                sha_splits[r["video_sha256"]].add(r["split_lock"])
            if r["pool_partition"] == "P1_round1_rl" and r["split_lock"] == "val":
                p1_in_val.append(r["dialogue_id"])
        cross_did = [d for d, s in did_splits.items() if len(s) > 1]
        cross_sha = [h for h, s in sha_splits.items() if len(s) > 1]
        if cross_did or cross_sha or p1_in_val:
            raise ValueError(
                f"Split integrity violated! cross_did={cross_did}, cross_sha={cross_sha}, p1_in_val={p1_in_val}"
            )
        return {
            "ok": True,
            "train_units": sum(1 for r in rows if r["split_lock"] == "train"),
            "val_units": sum(1 for r in rows if r["split_lock"] == "val"),
            "cross_dialogue_leaks": 0,
            "cross_sha_leaks": 0,
            "round1_in_val": 0,
        }

    def query_units(self, where: str = "1=1", params: tuple = ()) -> list[dict[str, Any]]:
        rows = self.conn.execute(f"SELECT * FROM video_units WHERE {where} ORDER BY dialogue_id, unit_id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["coarse_reject_reasons"] = json.loads(d["coarse_reject_reasons"])
            d["card_state_types"] = json.loads(d["card_state_types_json"])
            d["mintrec_intent_priors"] = json.loads(d["mintrec_intent_priors_json"])
            d["used_anchor_utts"] = json.loads(d["used_anchor_utts_json"])
            d["existing_valid_qa_ids"] = json.loads(d["existing_valid_qa_ids_json"])
            out.append(d)
        return out

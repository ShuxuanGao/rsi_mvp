"""Resume TQA V2 batch_02 verification only (2026-11-30, user task A). Production code/config are NOT modified.

Why: batch_02 ended with 34 incomplete_call questions after gateway HTTP 429 "temporarily busy" (10:12-10:37 UTC).
The production retry policy (gdqa_pilot_v1.yaml: 3 attempts, 5 s/10 s backoff, 4 workers) is too aggressive for 429.

What this wrapper changes, in memory only, for this process:
  - teacher.max_attempts 3 -> 6, backoff 30 s * 2^(n-1) (30/60/120/240/480 s) + jitter
  - workers 4 -> 1  (sequential, one request in flight)
Everything else is the production path: tqa_v2.cmd_batch(k=2) skips selection/annotation/cards/generation
(already complete), and run_items/process_item skip every question whose last attempt is decided (valid/rejected).
Same prompts, models, verification checks, decide() rules, repair limits -> quality standard unchanged.
Never starts batch_03.

  python -I tools/tqa_v2_resume_b02.py --approved
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "src"))

import gdqa_pilot as G  # noqa: E402
import rsi_mvp.teacher as TE  # noqa: E402

MAX_ATTEMPTS, BACKOFF_S = 6, 30.0

_orig_load = G.load_cfg


def load_cfg_slow():
    c = _orig_load()
    c["teacher"]["max_attempts"] = MAX_ATTEMPTS
    c["teacher"]["backoff_s"] = BACKOFF_S
    return c


G.load_cfg = load_cfg_slow

_real_sleep = time.sleep


def _jitter_sleep(s):
    _real_sleep(s * random.uniform(1.0, 1.25) if s >= BACKOFF_S else s)


TE.time = type("T", (), {"time": staticmethod(time.time), "sleep": staticmethod(_jitter_sleep)})  # Caller backoff only

import tqa_v2 as V  # noqa: E402

V.VCFG["workers"] = 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--approved", action="store_true")
    a = ap.parse_args()
    if not a.approved:
        raise SystemExit("API run refused without --approved")
    print(f"[resume_b02] max_attempts={MAX_ATTEMPTS} backoff={BACKOFF_S}s exp+jitter workers=1", flush=True)
    try:
        n, c = V.cmd_batch(argparse.Namespace(k=2, approved=True))
        print("[resume_b02] done", n, dict(c), flush=True)
    except V.Stop as e:
        V.append_jsonl(V.OUT / "auto_log.jsonl", {"time": V.now(), "event": "stopped", "cmd": "resume_b02", "reason": str(e)[:300], **V.valid_counts()})
        print("[resume_b02] STOPPED:", e, flush=True); raise SystemExit(2)


if __name__ == "__main__":
    main()

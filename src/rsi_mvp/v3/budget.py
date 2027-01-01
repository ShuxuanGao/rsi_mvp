"""Independent Track B Global Budget Ledger and hard cap enforcement.

Wraps `rsi_mvp.cost.CostLedger` so every single API attempt (and cache hit) is logged
to `outputs/tqa_v3/cost/global_ledger.jsonl` with per-batch and global list-USD limits.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..jsonio import append_jsonl, read_jsonl
from ..teacher import now


class BudgetExceeded(RuntimeError):
    """Raised before dispatching a call that would breach batch or global Track B limits."""


class GlobalBudgetLedger:
    """Thread-safe, append-only Track B budget ledger with batch + global hard stops."""

    def __init__(
        self,
        ledger_path: str | Path,
        batch_id: str,
        *,
        global_max_list_usd: float = 75.0,
        global_max_api_calls: int = 6000,
        batch_max_list_usd: float = 8.0,
        batch_max_api_calls: int = 700,
        price_in_per_m: float = 0.75,
        price_out_per_m: float = 3.75,
        derived_actual_ratio: float = 0.25,
    ):
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_id = batch_id
        self.global_max_list_usd = float(global_max_list_usd)
        self.global_max_api_calls = int(global_max_api_calls)
        self.batch_max_list_usd = float(batch_max_list_usd)
        self.batch_max_api_calls = int(batch_max_api_calls)
        self.price_in_per_m = float(price_in_per_m)
        self.price_out_per_m = float(price_out_per_m)
        self.derived_actual_ratio = float(derived_actual_ratio)
        self._lock = threading.Lock()
        self._global_usd = 0.0
        self._global_calls = 0
        self._batch_usd = 0.0
        self._batch_calls = 0
        self._cache_hits = 0
        self._reload()

    def _reload(self) -> None:
        if not self.path.exists():
            return
        for r in read_jsonl(self.path):
            if r.get("cached"):
                if r.get("batch_id") == self.batch_id:
                    self._cache_hits += 1
                continue
            usd = float(r.get("list_usd") or 0.0)
            self._global_usd += usd
            self._global_calls += 1
            if r.get("batch_id") == self.batch_id:
                self._batch_usd += usd
                self._batch_calls += 1

    def estimate_usd(self, input_tokens: int, output_tokens: int, thinking_tokens: int = 0) -> float:
        return round(
            (input_tokens * self.price_in_per_m + (output_tokens + thinking_tokens) * self.price_out_per_m) / 1e6,
            6,
        )

    def check_before_call(self, est_list_usd: float = 0.0) -> None:
        with self._lock:
            if self._batch_calls + 1 > self.batch_max_api_calls:
                raise BudgetExceeded(
                    f"Batch {self.batch_id} API call cap reached: {self._batch_calls}/{self.batch_max_api_calls}"
                )
            if self._batch_usd + est_list_usd > self.batch_max_list_usd:
                raise BudgetExceeded(
                    f"Batch {self.batch_id} list USD cap reached: ${self._batch_usd:.4f} + ${est_list_usd:.4f} > ${self.batch_max_list_usd:.2f}"
                )
            if self._global_calls + 1 > self.global_max_api_calls:
                raise BudgetExceeded(
                    f"Global Track B API call cap reached: {self._global_calls}/{self.global_max_api_calls}"
                )
            if self._global_usd + est_list_usd > self.global_max_list_usd:
                raise BudgetExceeded(
                    f"Global Track B list USD cap reached: ${self._global_usd:.4f} + ${est_list_usd:.4f} > ${self.global_max_list_usd:.2f}"
                )

    def record(
        self,
        *,
        task: str,
        stage: str,
        unit_id: str,
        qa_id: str | None = None,
        primary_skill: str | None = None,
        model: str = "gemini-3.8-flash",
        cached: bool = False,
        outcome: str = "ok",
        error_kind: str | None = None,
        usage: dict[str, Any] | None = None,
        seconds: float | None = None,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        u = usage or {}
        in_tok = int(u.get("input_tokens") or 0)
        out_tok = int(u.get("output_tokens") or 0)
        think_tok = int(u.get("thinking_tokens") or 0)
        list_usd = 0.0 if cached else self.estimate_usd(in_tok, out_tok, think_tok)
        row = {
            "time": now(),
            "batch_id": self.batch_id,
            "stage": stage,
            "task": task,
            "unit_id": unit_id,
            "qa_id": qa_id,
            "primary_skill": primary_skill,
            "model": model,
            "cached": cached,
            "outcome": outcome,
            "error_kind": error_kind,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "list_usd": list_usd,
            "derived_actual_usd_ref": round(list_usd * self.derived_actual_ratio, 6),
            "seconds": seconds,
            "cache_key": cache_key,
            "billing_note": "list_usd is local token estimate; actual cost subject to gateway billing",
        }
        with self._lock:
            append_jsonl(self.path, row)
            if cached:
                self._cache_hits += 1
            else:
                self._global_usd += list_usd
                self._global_calls += 1
                self._batch_usd += list_usd
                self._batch_calls += 1
        return row

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "batch_id": self.batch_id,
                "batch_calls": self._batch_calls,
                "batch_max_api_calls": self.batch_max_api_calls,
                "batch_list_usd": round(self._batch_usd, 4),
                "batch_max_list_usd": self.batch_max_list_usd,
                "batch_cache_hits": self._cache_hits,
                "global_calls": self._global_calls,
                "global_max_api_calls": self.global_max_api_calls,
                "global_list_usd": round(self._global_usd, 4),
                "global_max_list_usd": self.global_max_list_usd,
            }

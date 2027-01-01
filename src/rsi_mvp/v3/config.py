"""Configuration loader and strict Track B safety latches (API / GPU / Track A isolation)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CFG_PATH = REPO_ROOT / "configs" / "tqa_v3.yaml"


class SafetyBlockedError(RuntimeError):
    """Raised when a paid API call, GPU task, or Track A write is attempted while disabled."""


def load_v3_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CFG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(cfg_path.resolve())
    cfg["_repo_root"] = str(REPO_ROOT)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg["_repo_root"]) / p


def assert_not_track_a(cfg: dict[str, Any], target_path: str | Path) -> None:
    """Hard guard preventing any write inside Track A (D:\\omni_rsi)."""
    forbidden = Path(cfg["track"]["forbidden_track_a_root"]).resolve()
    target = Path(target_path).resolve()
    if target == forbidden or forbidden in target.parents:
        raise SafetyBlockedError(f"Track B is strictly forbidden from writing inside Track A: {target}")


def assert_paid_api_allowed(cfg: dict[str, Any], approved: bool = False) -> None:
    if not approved or not cfg.get("safety", {}).get("enable_paid_api", False):
        raise SafetyBlockedError(
            "Paid API calls are DISABLED in Phase 0. Requires both configs/tqa_v3.yaml "
            "safety.enable_paid_api=true AND explicit CLI --approved."
        )


def assert_gpu_allowed(cfg: dict[str, Any]) -> None:
    if not cfg.get("safety", {}).get("enable_gpu", False):
        raise SafetyBlockedError(
            "GPU inference/training is DISABLED in Phase 0 (safety.enable_gpu=false). "
            "Do not occupy GPU resources shared with Track A."
        )

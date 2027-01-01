"""CLI runner for TQA V3.1 S1 2x2 Controlled Ablation on `rewrite7`.

Usage:
  python tools/run_s1_v31_ablation.py --mode smoke   # 0065 only (A0 reused + A1/A2/A3 = 6 new calls)
  python tools/run_s1_v31_ablation.py --mode full    # All 7 rewrite7 items (resumes from smoke, <=42 new calls total)
  python tools/run_s1_v31_ablation.py --mode analyze # Recompute summary, CSV, and blind review pack offline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi_mvp.teacher import Caller, GeminiTeacher, Request, Response, TeacherError  # noqa: E402
from rsi_mvp.v3.config import load_v3_config  # noqa: E402
from rsi_mvp.v3.s1_v31 import load_raw_records, run_2x2_ablation, write_ablation_outputs  # noqa: E402


class AnthropicMessagesTeacher:
    """Thin adapter for `{base_url}/v1/messages` (text-only S1 ablation fallback when /v1beta Gemini routes 404)."""

    name = "anthropic_messages"

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 120.0, direct: bool = True):
        import httpx

        self._url = base_url.rstrip("/") + "/v1/messages"
        self._key = api_key
        self._httpx = httpx
        self._client = httpx.Client(trust_env=not direct, timeout=timeout_s)

    def complete(self, req: Request) -> Response:
        if req.media:
            raise TeacherError("AnthropicMessagesTeacher supports text-only Q-only requests", retryable=False, kind="config")
        body = {
            "model": req.model,
            "max_tokens": req.max_output_tokens,
            "temperature": req.temperature,
            "system": req.system,
            "messages": [{"role": "user", "content": req.user}],
        }
        headers = {
            "x-api-key": self._key,
            "Authorization": f"Bearer {self._key}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        try:
            r = self._client.post(self._url, headers=headers, json=body)
        except self._httpx.TimeoutException as e:
            raise TeacherError(f"timeout: {e}", retryable=True, kind="timeout") from e
        except self._httpx.TransportError as e:
            raise TeacherError(f"transport: {e}", retryable=True, kind="connection") from e
        if r.status_code != 200:
            retry = r.status_code in (408, 429, 500, 502, 503, 504)
            raise TeacherError(f"HTTP {r.status_code}: {r.text[:500]}", retryable=retry, status=r.status_code)
        data = r.json()
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        u = data.get("usage") or {}
        usage = {
            "input_tokens": u.get("input_tokens"),
            "output_tokens": u.get("output_tokens"),
            "thinking_tokens": 0,
            "total_tokens": (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0),
        }
        return Response(
            text=text,
            model=data.get("model") or req.model,
            finish_reason=data.get("stop_reason"),
            usage=usage,
            raw_usage=u,
            response_id=data.get("id"),
        )


def _resolve_api_key(tcfg: dict) -> str:
    primary = os.environ.get(tcfg.get("api_key_env", ""), "")
    if primary:
        return primary
    fb = tcfg.get("api_key_env_fallback", "")
    return os.environ.get(fb, "") if fb else ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Run TQA V3.1 S1 2x2 ablation on rewrite7")
    ap.add_argument("--mode", choices=["smoke", "full", "analyze"], required=True)
    ap.add_argument(
        "--dataset",
        default=str(ROOT / "outputs/tqa_v3/pilot_val10_rewrite7/verification_results_7.json"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "outputs/tqa_v3/experiments/gate_calibration_v31"),
    )
    ap.add_argument("--base-seed", type=int, default=20261208)
    ap.add_argument("--smoke-qa-id", default="tqa3-val10-0065-q1")
    ap.add_argument("--model", default=None, help="Override teacher model ID (default: configs/tqa_v3.yaml)")
    ap.add_argument("--backend", choices=["gemini", "anthropic"], default="gemini")
    args = ap.parse_args()

    cfg = load_v3_config()
    tcfg = cfg["teacher"]
    bcfg = cfg["budget"]
    model_id = args.model or tcfg["model"]
    out_dir = Path(args.out_dir)
    items = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    if args.mode == "analyze":
        raw = load_raw_records(out_dir / "s1_ablation_raw.jsonl")
        summary = write_ablation_outputs(items, raw, out_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    base_url = os.environ.get(tcfg["base_url_env"], "")
    api_key = _resolve_api_key(tcfg)
    if not base_url or not api_key:
        raise SystemExit(
            f"Missing API credentials: base_url_env={tcfg['base_url_env']} set={bool(base_url)}, "
            f"api_key set={bool(api_key)}"
        )

    if args.backend == "anthropic":
        teacher = AnthropicMessagesTeacher(
            base_url=base_url,
            api_key=api_key,
            timeout_s=float(tcfg.get("timeout_s", 120)),
            direct=(tcfg.get("network_mode") == "direct"),
        )
    else:
        teacher = GeminiTeacher(
            base_url=base_url,
            api_key=api_key,
            api_root=tcfg.get("api_root", "/v1beta"),
            timeout_s=float(tcfg.get("timeout_s", 480)),
        )
        if tcfg.get("network_mode") == "direct":
            import httpx
            teacher._client.close()
            teacher._client = httpx.Client(trust_env=False, timeout=float(tcfg.get("timeout_s", 480)))
    cache_dir = out_dir / "_cache"
    caller = Caller(
        teacher=teacher,
        cache_dir=cache_dir,
        error_log=out_dir / "_errors.jsonl",
        request_log=out_dir / "_requests.jsonl",
        max_attempts=int(tcfg.get("max_attempts", 2)),
        backoff_s=float(tcfg.get("backoff_s", 5.0)),
        use_cache=True,
        max_api_calls=12 if args.mode == "smoke" else 84,  # allows up to 2 attempts/call without infinite retry
    )

    only_ids = {args.smoke_qa_id} if args.mode == "smoke" else None
    max_new = 6 if args.mode == "smoke" else 42

    raw = run_2x2_ablation(
        items,
        caller=caller,
        model=model_id,
        prompts_dir=ROOT / "prompts",
        schemas_dir=ROOT / "schemas",
        out_dir=out_dir,
        base_seed=args.base_seed,
        temperature=float(tcfg.get("temperature", 0.2)),
        max_output_tokens=int(tcfg.get("max_output_tokens_by_task", {}).get("gdqa_text_qonly", 4096)),
        thinking_budget=tcfg.get("thinking_budget_by_task", {}).get("gdqa_text_qonly", 2048),
        price_in_per_m=float(bcfg.get("price_in_per_m", 0.75)),
        price_out_per_m=float(bcfg.get("price_out_per_m", 3.75)),
        only_qa_ids=only_ids,
        arms=("A0", "A1", "A2", "A3"),
        max_new_calls=max_new,
    )
    summary = write_ablation_outputs(items, raw, out_dir)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "caller_stats": caller.stats,
                "total_new_api_calls": summary["total_new_api_calls"],
                "total_est_list_usd": summary["total_est_list_usd"],
                "per_arm_states": {k: v["gate_state_counts"] for k, v in summary["per_arm"].items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

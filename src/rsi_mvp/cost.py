"""Cost tracking: one ledger row per API attempt, per-video ledgers, gateway bill snapshots, reports.

Cost bases (never mixed):
  list_estimate      tokens from the API's usageMetadata x official list price (configs/pricing_gemini.yaml)
  gateway_billed     delta of the tokenkey gateway's own /v1/usage model_stats[].actual_cost between
                     run start and end. Key-level, so concurrent use of the same key/model contaminates it;
                     the report compares the gateway request delta with our attempt count to detect that.
  unknown            attempts that returned no usageMetadata (timeouts, transport errors, HTTP errors);
                     whether they were billed is unknown. They are counted, never priced as fact.
"""
from __future__ import annotations

import json
import math
import random
import threading
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean, median

import yaml

from .jsonio import append_jsonl, read_jsonl, write_json

# task name -> reporting stage
STAGE_OF_TASK = {
    "event_parser": "video_parse", "event_parser_v2": "video_parse", "event_parse_coarse": "video_parse",
    "evidence_extract": "evidence_extraction", "evidence_refine": "evidence_extraction",
    "feasibility": "feasibility", "feasibility_v3": "feasibility",
    "qa_generator": "qa_generation", "qa_generator_targeted": "qa_generation", "qa_generate_v3": "qa_generation",
    "verify_blind": "qa_verification", "verify_text": "qa_verification", "verify_audit": "qa_verification",
    "verify_tom_downgrade": "qa_verification",
    "calibration": "calibration", "smoke": "calibration",
}
STAGES = ["video_parse", "evidence_extraction", "feasibility", "qa_generation", "qa_verification", "calibration", "other"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ pricing
class Pricing:
    def __init__(self, path: str | Path):
        self.cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.path = str(path)

    def resolve(self, model: str) -> str | None:
        m = (model or "").removeprefix("models/")
        if m in self.cfg["models"]:
            return m
        if m in self.cfg.get("aliases", {}):
            return self.cfg["aliases"][m]
        # versioned names such as gemini-3.8-flash-001 -> longest known prefix
        cands = [k for k in self.cfg["models"] if m.startswith(k)]
        return max(cands, key=len) if cands else None

    def tier(self, model: str, on: date) -> dict | None:
        key = self.resolve(model)
        if key is None:
            return None
        for t in self.cfg["models"][key]["tiers"]:
            lo = date.fromisoformat(t["from"]) if "from" in t else date.min
            hi = date.fromisoformat(t["until"]) if "until" in t else date.max
            if lo <= on <= hi:
                return {**t, "price_key": key}
        return None

    def price(self, model: str, tok: dict, on: date) -> dict:
        t = self.tier(model, on)
        if t is None:
            return {"usd": None, "basis": "unknown_model_price", "model_price_key": None}
        prompt = tok.get("prompt_tokens") or 0
        cached = tok.get("cached_tokens") or 0
        audio = tok.get("prompt_audio_tokens") or 0
        out = (tok.get("candidates_tokens") or 0) + (tok.get("thoughts_tokens") or 0)
        tool = tok.get("tool_use_prompt_tokens") or 0
        fresh = max(0, prompt - cached - audio) + tool
        parts = {"input": fresh * t["input"] / 1e6, "input_audio": audio * t["input_audio"] / 1e6,
                 "cached_input": cached * t["cached_input"] / 1e6, "output_incl_thinking": out * t["output"] / 1e6}
        return {"usd": round(sum(parts.values()), 8), "parts": {k: round(v, 8) for k, v in parts.items()},
                "basis": "list_estimate", "model_price_key": t["price_key"],
                "rates_per_m": {k: t[k] for k in ("input", "input_audio", "output", "cached_input")}}


def parse_usage(um: dict | None) -> dict:
    """Flatten Gemini usageMetadata; keep which fields were actually present."""
    um = um or {}
    out = {"prompt_tokens": um.get("promptTokenCount"), "candidates_tokens": um.get("candidatesTokenCount"),
           "thoughts_tokens": um.get("thoughtsTokenCount"), "cached_tokens": um.get("cachedContentTokenCount"),
           "tool_use_prompt_tokens": um.get("toolUsePromptTokenCount"), "total_tokens": um.get("totalTokenCount")}
    for d in um.get("promptTokensDetails") or []:
        out[f"prompt_{d.get('modality', 'UNKNOWN').lower()}_tokens"] = d.get("tokenCount")
    for d in um.get("cacheTokensDetails") or []:
        out[f"cached_{d.get('modality', 'UNKNOWN').lower()}_tokens"] = d.get("tokenCount")
    out["fields_present"] = sorted(um.keys())
    out["modality_breakdown"] = bool(um.get("promptTokensDetails"))
    return out


# ------------------------------------------------------------------ ledger
class CostLedger:
    """Append-only, thread-safe. One row per attempt (API call) and one per cache hit."""

    def __init__(self, out_dir: str | Path, run_id: str, pricing: Pricing):
        self.dir = Path(out_dir) / "cost"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.dir / "calls.jsonl"
        self.run_id, self.pricing = run_id, pricing
        self._lock = threading.Lock()

    def record(self, *, req, attempt: int, outcome: str, seconds: float | None = None,
               raw_usage: dict | None = None, response_model: str | None = None, response_id: str | None = None,
               http_status: int | None = None, error_kind: str | None = None, cached: bool = False,
               cache_key: str | None = None) -> dict:
        tok = parse_usage(raw_usage) if raw_usage is not None else None
        when = datetime.now(timezone.utc)
        if cached:
            cost = {"usd": 0.0, "basis": "cache_hit_no_api_call"}
        elif tok is None:
            cost = {"usd": None, "basis": "unknown_no_usage_metadata",
                    "est_input_tokens_upper": _est_input_tokens(req)}
        else:
            cost = self.pricing.price(response_model or req.model, tok, when.date())
        media = [m.describe() if hasattr(m, "describe") else {"kind": m.kind} for m in req.media]
        row = {"time": when.isoformat(timespec="seconds"), "run_id": self.run_id,
               "video_id": getattr(req, "video_id", None) or req.item_id, "qa_id": getattr(req, "qa_id", None),
               "capability": getattr(req, "capability", None), "task": req.task,
               "stage": getattr(req, "stage", None) or STAGE_OF_TASK.get(req.task, "other"),
               "item_id": req.item_id, "attempt": attempt, "is_retry": attempt > 1, "cached": cached,
               "cache_key": cache_key, "outcome": outcome, "error_kind": error_kind, "http_status": http_status,
               "requested_model": req.model, "response_model": response_model, "response_id": response_id,
               "seconds": seconds, "request_config": {
                   "max_output_tokens": req.max_output_tokens, "temperature": req.temperature,
                   "video_fps": getattr(req, "video_fps", None), "media_resolution": getattr(req, "media_resolution", None),
                   "thinking_budget": getattr(req, "thinking_budget", None)},
               "media": media, "text_chars": len(req.system) + len(req.user),
               "usage_raw": raw_usage, "tokens": tok, "cost": cost}
        with self._lock:
            append_jsonl(self.calls_path, row)
        return row


def _est_input_tokens(req) -> int:
    """Conservative upper bound for unpriced attempts: chars/4 + 300 tok/s of attached video."""
    v = sum((m.describe().get("duration_s") or 0) for m in req.media if m.kind == "video" and hasattr(m, "describe"))
    return int((len(req.system) + len(req.user)) / 4 + 300 * v)


# ------------------------------------------------------------------ gateway bill snapshots
class GatewayMeter:
    def __init__(self, out_dir: str | Path, base_url: str, api_key: str, proxy: str | None):
        import httpx
        self.path = Path(out_dir) / "cost" / "gateway_snapshots.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.url = base_url.rstrip("/") + "/v1/usage"
        self._key = api_key
        self._c = httpx.Client(proxy=proxy, timeout=30) if proxy else httpx.Client(timeout=30)

    def snapshot(self, label: str) -> dict:
        try:
            d = self._c.get(self.url, headers={"Authorization": f"Bearer {self._key}"}).json()
            row = {"time": now(), "label": label, "model_stats": d.get("model_stats"), "quota": d.get("quota"),
                   "usage_total": (d.get("usage") or {}).get("total")}
        except Exception as e:  # never block the run on the meter
            row = {"time": now(), "label": label, "error": f"{type(e).__name__}: {e}"[:300]}
        append_jsonl(self.path, row)
        return row


def gateway_delta(snap_path: Path, model: str) -> dict | None:
    snaps = [s for s in read_jsonl(snap_path) if "model_stats" in s] if snap_path.exists() else []
    if len(snaps) < 2:
        return None
    pick = lambda s: next((m for m in s["model_stats"] or [] if m["model"] == model), {})
    a, b = pick(snaps[0]), pick(snaps[-1])
    keys = ("requests", "input_tokens", "output_tokens", "cache_read_tokens", "cost", "actual_cost")
    return {"from": snaps[0]["time"], "to": snaps[-1]["time"], "model": model,
            **{k: round((b.get(k) or 0) - (a.get(k) or 0), 6) for k in keys},
            "quota_remaining_end": (snaps[-1].get("quota") or {}).get("remaining")}


# ------------------------------------------------------------------ reports
def _agg(rows: list[dict]) -> dict:
    api = [r for r in rows if not r["cached"]]
    priced = [r for r in api if r["cost"].get("usd") is not None]
    t = lambda k: sum((r["tokens"] or {}).get(k) or 0 for r in api)
    return {"api_attempts": len(api), "retries": sum(r["is_retry"] for r in api), "cache_hits": len(rows) - len(api),
            "ok": sum(r["outcome"] == "ok" for r in api),
            "failed_with_usage": sum(r["outcome"] != "ok" and r["tokens"] is not None for r in api),
            "unpriced_no_usage": len(api) - len(priced),
            "prompt_tokens": t("prompt_tokens"), "candidates_tokens": t("candidates_tokens"),
            "thoughts_tokens": t("thoughts_tokens"), "cached_tokens": t("cached_tokens"),
            "list_estimate_usd": round(sum(r["cost"]["usd"] for r in priced), 6),
            "list_estimate_usd_on_failed_attempts": round(sum(r["cost"]["usd"] for r in priced if r["outcome"] != "ok"), 6)}


def build_report(out_dir: str | Path, qa_rows: list[dict] | None = None, gateway_model: str = "gemini-3.8-flash",
                 pool_durations: list[float] | None = None, pricing: Pricing | None = None, seed: int = 0) -> dict:
    """qa_rows: [{qa_id, video_id, target_capability, auto_verdict, human_verdict?}] from the run."""
    out = Path(out_dir)
    calls = read_jsonl(out / "cost" / "calls.jsonl")
    qa_rows = qa_rows or []
    rep: dict = {"generated_at": now(), "cost_bases": {
        "list_estimate": "usageMetadata tokens x official list price; an estimate, not a bill",
        "gateway_billed": "tokenkey /v1/usage actual_cost delta for the model over the run window (key-level)",
        "unknown": "attempts without usageMetadata; billing status unknown, not priced"}}
    rep["total"] = _agg(calls)
    rep["by_stage"] = {s: _agg([r for r in calls if r["stage"] == s]) for s in STAGES if any(r["stage"] == s for r in calls)}
    rep["by_task"] = {t: _agg([r for r in calls if r["task"] == t]) for t in sorted({r["task"] for r in calls})}
    rep["models_seen"] = sorted({f"{r['requested_model']} -> {r['response_model']}" for r in calls if not r["cached"]})
    rep["usage_fields_seen"] = sorted({f for r in calls if r["tokens"] for f in r["tokens"]["fields_present"]})
    rep["modality_breakdown_available"] = any(r["tokens"] and r["tokens"]["modality_breakdown"] for r in calls)

    gd = gateway_delta(out / "cost" / "gateway_snapshots.jsonl", gateway_model)
    if gd:
        ours = sum(1 for r in calls if not r["cached"] and (r["response_model"] or r["requested_model"]).startswith(gateway_model))
        gd["our_attempts_same_model"] = ours
        gd["contamination_suspected"] = gd["requests"] != ours
        gd["actual_over_list_ratio"] = round(gd["actual_cost"] / gd["cost"], 4) if gd["cost"] else None
    rep["gateway_billed"] = gd

    # per-video ledgers
    vids = sorted({r["video_id"] for r in calls if r["stage"] != "calibration"}, key=lambda x: (len(str(x)), str(x)))
    vdir = out / "cost" / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    per_video = {}
    for v in vids:
        rows = [r for r in calls if r["video_id"] == v]
        dur = next((m.get("duration_s") for r in rows for m in r["media"] if m.get("kind") == "video"), None)
        led = {"video_id": v, "duration_s": dur, "total": _agg(rows),
               "by_stage": {s: _agg([r for r in rows if r["stage"] == s]) for s in STAGES if any(r["stage"] == s for r in rows)},
               "n_candidate_qa": sum(q["video_id"] == v for q in qa_rows),
               "n_auto_accepted": sum(q["video_id"] == v and q.get("auto_verdict") == "auto_accepted" for q in qa_rows)}
        write_json(vdir / f"{v}.json", led)
        per_video[v] = led
    total_usd = rep["total"]["list_estimate_usd"]
    n_v = len(per_video)
    n_qa = len(qa_rows)
    n_pass = sum(q.get("auto_verdict") == "auto_accepted" for q in qa_rows)
    human = [q for q in qa_rows if q.get("human_verdict") in ("accept", "reject")]
    n_human_ok = sum(q["human_verdict"] == "accept" for q in human)
    div = lambda a, b: round(a / b, 6) if b else None
    rep["unit_costs_list_estimate"] = {
        "note": "fully loaded = all run cost (incl. videos yielding no QA, retries, failures) / count",
        "videos": n_v, "candidate_qa": n_qa, "auto_accepted_qa": n_pass,
        "human_reviewed_qa": len(human), "human_accepted_qa": n_human_ok,
        "per_video": div(total_usd, n_v), "per_candidate_qa": div(total_usd, n_qa),
        "per_auto_accepted_qa": div(total_usd, n_pass),
        "per_human_accepted_qa": div(total_usd, n_human_ok) if human else "pending_human_review"}
    if gd and gd.get("actual_over_list_ratio"):
        r = gd["actual_over_list_ratio"]
        rep["unit_costs_gateway_scaled"] = {k: (round(v * r, 6) if isinstance(v, float) else v)
                                            for k, v in rep["unit_costs_list_estimate"].items() if k.startswith("per_")}

    # per capability: QA-specific calls + equal share of the video's shared (non-QA) calls
    shared = defaultdict(float)
    for r in calls:
        if r["qa_id"] is None and r["cost"].get("usd") is not None and r["stage"] != "calibration":
            shared[r["video_id"]] += r["cost"]["usd"]
    qa_cost = defaultdict(float)
    for r in calls:
        if r["qa_id"] and r["cost"].get("usd") is not None:
            qa_cost[r["qa_id"]] += r["cost"]["usd"]
    per_vid_n = defaultdict(int)
    for q in qa_rows:
        per_vid_n[q["video_id"]] += 1
    caps = defaultdict(lambda: {"candidate_qa": 0, "auto_accepted": 0, "human_accepted": 0, "allocated_usd": 0.0})
    for q in qa_rows:
        c = caps[q.get("target_capability") or "unknown"]
        c["candidate_qa"] += 1
        c["auto_accepted"] += q.get("auto_verdict") == "auto_accepted"
        c["human_accepted"] += q.get("human_verdict") == "accept"
        c["allocated_usd"] += qa_cost[q["qa_id"]] + shared[q["video_id"]] / per_vid_n[q["video_id"]]
    for c in caps.values():
        c["auto_pass_rate"] = div(c["auto_accepted"], c["candidate_qa"])
        c["allocated_usd"] = round(c["allocated_usd"], 6)
        c["allocated_usd_per_auto_accepted"] = div(c["allocated_usd"], c["auto_accepted"])
    rep["by_capability"] = dict(caps)
    rep["unallocated_usd_videos_without_qa"] = round(sum(u for v, u in shared.items() if per_vid_n[v] == 0), 6)

    rep["token_drivers"] = token_drivers(calls)
    rep["projection"] = project(per_video, rep["token_drivers"], pool_durations, pricing, seed) if per_video else None
    write_json(out / "cost" / "cost_report.json", rep)
    return rep


def _linfit(xs, ys):
    n = len(xs)
    if n < 3 or len(set(xs)) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    ss_tot = sum((y - my) ** 2 for y in ys)
    return {"intercept_tokens": round(a, 1), "tokens_per_video_second": round(b, 2), "n": n,
            "r2": round(1 - sum(e * e for e in res) / ss_tot, 4) if ss_tot else None}


def token_drivers(calls: list[dict]) -> dict:
    """Per task with video: prompt_tokens ~ a + b*duration, grouped by (fps, media_resolution, resolution)."""
    groups = defaultdict(list)
    for r in calls:
        if r["cached"] or not r["tokens"] or r["tokens"].get("prompt_tokens") is None:
            continue
        v = next((m for m in r["media"] if m.get("kind") == "video"), None)
        if not v:
            continue
        cfg = r["request_config"]
        key = (r["task"], cfg.get("video_fps") or "api_default", cfg.get("media_resolution") or "api_default",
               f"{v.get('width')}x{v.get('height')}")
        groups[key].append((v.get("clip_duration_s") or v.get("duration_s") or 0, r["tokens"]["prompt_tokens"],
                            (r["tokens"].get("candidates_tokens") or 0), (r["tokens"].get("thoughts_tokens") or 0)))
    out = {}
    for (task, fps, res, wh), pts in groups.items():
        out[f"{task}|fps={fps}|res={res}|{wh}"] = {
            "fit_prompt_tokens": _linfit([p[0] for p in pts], [p[1] for p in pts]),
            "n": len(pts), "duration_range_s": [min(p[0] for p in pts), max(p[0] for p in pts)],
            "median_output_tokens": median(p[2] for p in pts), "median_thinking_tokens": median(p[3] for p in pts)}
    return out


def project(per_video: dict, drivers: dict, pool_durations: list[float] | None, pricing: Pricing | None,
            seed: int = 0) -> dict:
    """Bootstrap observed per-video cost (same video distribution) and report P10/P50/P90 totals.

    Valid only for videos drawn from the same pool (same duration/resolution mix and the same funnel).
    Cross-pool scenarios (e.g. 150 s real-world clips) must use token_drivers, not this bootstrap.
    """
    costs = [v["total"]["list_estimate_usd"] for v in per_video.values()]
    durs = [v["duration_s"] or 0 for v in per_video.values()]
    rng = random.Random(seed)
    res = {"method": "bootstrap over observed per-video list_estimate cost, 2000 resamples",
           "observed_videos": len(costs), "per_video_usd": {"mean": round(mean(costs), 5), "median": round(median(costs), 5),
                                                             "max": round(max(costs), 5)},
           "observed_duration_s": {"mean": round(mean(durs), 1), "min": min(durs), "max": max(durs)},
           "scales": {}}
    if pool_durations:
        res["pool_duration_s_mean"] = round(mean(pool_durations), 1)
        res["duration_ratio_pool_over_sample"] = round(mean(pool_durations) / mean(durs), 3) if mean(durs) else None
    for n in (100, 500, 1000, 4000):
        sims = sorted(sum(rng.choice(costs) for _ in range(n)) for _ in range(2000))
        res["scales"][n] = {"p10": round(sims[200], 2), "p50": round(sims[1000], 2), "p90": round(sims[1800], 2)}
    res["price_change_note"] = ("gemini-3.8-flash list price doubles on 2027-01-01; multiply by 2.0 for runs after "
                                "that date") if pricing else None
    return res


def write_markdown(rep: dict, path: Path) -> None:
    L = [f"# Cost report ({rep['generated_at']})", "",
         "List estimate = usageMetadata tokens x official Google list price. **It is not a bill.** "
         "Gateway billed = the tokenkey /v1/usage actual_cost delta (key-level).", ""]
    t = rep["total"]
    L += ["## Total", "", "| item | value |", "|---|---:|"]
    for k in ("api_attempts", "retries", "cache_hits", "failed_with_usage", "unpriced_no_usage", "prompt_tokens",
              "candidates_tokens", "thoughts_tokens", "list_estimate_usd", "list_estimate_usd_on_failed_attempts"):
        L.append(f"| {k} | {t[k]} |")
    g = rep.get("gateway_billed")
    L += ["", "## Gateway billed", "", json.dumps(g, ensure_ascii=False) if g else "no before/after snapshots", ""]
    L += ["## By stage", "", "| stage | attempts | retries | prompt | output | thinking | list $ |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s, a in rep["by_stage"].items():
        L.append(f"| {s} | {a['api_attempts']} | {a['retries']} | {a['prompt_tokens']} | {a['candidates_tokens']} | "
                 f"{a['thoughts_tokens']} | {a['list_estimate_usd']:.4f} |")
    L += ["", "## Unit costs (list estimate, fully loaded)", "", "```", json.dumps(rep["unit_costs_list_estimate"], indent=1), "```"]
    if rep.get("unit_costs_gateway_scaled"):
        L += ["", "Gateway-scaled (list x observed actual/list ratio):", "```", json.dumps(rep["unit_costs_gateway_scaled"], indent=1), "```"]
    L += ["", "## By capability", "", "```", json.dumps(rep["by_capability"], indent=1, ensure_ascii=False), "```",
          "", "## Token drivers", "", "```", json.dumps(rep["token_drivers"], indent=1), "```",
          "", "## Projection", "", "```", json.dumps(rep["projection"], indent=1), "```"]
    path.write_text("\n".join(L), encoding="utf-8")

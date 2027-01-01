"""Teacher backends and a cached, retrying, schema-validating caller.

GeminiTeacher speaks the Gemini-native generateContent API exposed by the tokenkey proxy
(`{base_url}/v1beta/models/{model}:generateContent`). Video goes inline as base64 mp4.
The key is read from an environment variable and is never logged or written to disk.

Design follows D:/RSI/src/rsi/teacher/caller.py: cache key = hash of every input that can change
the answer (model, prompt text, media *bytes*, schema, generation config), so a re-run with the
same inputs costs nothing, and every failed attempt goes to errors.jsonl.
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .jsonio import JSONExtractError, append_jsonl, extract_json, read_json, sha256_file, stable_hash, write_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Media:
    kind: str            # "video" | "image"
    path: str
    mime: str
    label: str = ""      # e.g. "Frame 3 | t=12.0s" for images

    def fingerprint(self) -> dict:
        return {"kind": self.kind, "sha256": sha256_file(self.path), "label": self.label}

    def describe(self) -> dict:
        """Size facts for the cost ledger (duration/resolution drive video token use)."""
        d = {"kind": self.kind, "bytes": Path(self.path).stat().st_size}
        if self.kind == "video":
            try:
                from .media import probe
                m = probe(self.path)
                d.update(duration_s=m.duration_s, width=m.width, height=m.height, source_fps=round(m.fps, 3))
            except Exception as e:  # noqa: BLE001 - description must never break a call
                d["probe_error"] = str(e)[:200]
        return d


@dataclass
class Request:
    task: str
    item_id: str
    model: str
    system: str
    user: str
    media: list[Media] = field(default_factory=list)
    temperature: float = 0.2
    max_output_tokens: int = 16384
    media_first: bool = True
    # cost-ledger / request options (None = API default; omitted from the request body)
    video_fps: float | None = None
    media_resolution: str | None = None      # e.g. MEDIA_RESOLUTION_LOW
    thinking_budget: int | None = None
    video_id: str | None = None
    qa_id: str | None = None
    capability: str | None = None
    stage: str | None = None


@dataclass
class Response:
    text: str
    model: str
    finish_reason: str | None
    usage: dict
    raw_usage: dict | None = None
    response_id: str | None = None


class TeacherError(RuntimeError):
    def __init__(self, message: str, retryable: bool, kind: str = "api", status: int | None = None,
                 raw_usage: dict | None = None, model: str | None = None, response_id: str | None = None):
        super().__init__(message)
        self.retryable, self.kind, self.status = retryable, kind, status
        # set when the API answered (and so billed) but the answer was unusable, e.g. MAX_TOKENS
        self.raw_usage, self.model, self.response_id = raw_usage, model, response_id


class GeminiTeacher:
    name = "gemini"

    def __init__(self, base_url: str, api_key: str, api_root: str = "/v1beta",
                 proxy: str | None = None, timeout_s: float = 300):
        import httpx  # local import so mock runs/tests need no network stack

        if not api_key:
            raise TeacherError("API key env var is empty", retryable=False, kind="config")
        self._url = base_url.rstrip("/") + api_root
        self._key = api_key
        self._client = httpx.Client(proxy=proxy, timeout=timeout_s) if proxy else httpx.Client(timeout=timeout_s)
        self._httpx = httpx

    def _parts(self, req: Request) -> list[dict]:
        media_parts: list[dict] = []
        for m in req.media:
            if m.label:
                media_parts.append({"text": m.label})
            data = base64.standard_b64encode(Path(m.path).read_bytes()).decode("ascii")
            part = {"inline_data": {"mime_type": m.mime, "data": data}}
            if m.kind == "video" and req.video_fps is not None:
                part["video_metadata"] = {"fps": req.video_fps}
            media_parts.append(part)
        text_part = [{"text": req.user}]
        return media_parts + text_part if req.media_first else text_part + media_parts

    def complete(self, req: Request) -> Response:
        body = {
            "system_instruction": {"parts": [{"text": req.system}]},
            "contents": [{"role": "user", "parts": self._parts(req)}],
            "generationConfig": {"temperature": req.temperature, "maxOutputTokens": req.max_output_tokens,
                                 "responseMimeType": "application/json"},
        }
        if req.media_resolution:
            body["generationConfig"]["mediaResolution"] = req.media_resolution
        if req.thinking_budget is not None:
            body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": req.thinking_budget}
        headers = {"x-goog-api-key": self._key, "Authorization": f"Bearer {self._key}",
                   "Content-Type": "application/json"}
        url = f"{self._url}/models/{req.model}:generateContent"
        try:
            r = self._client.post(url, headers=headers, json=body)
        except self._httpx.TimeoutException as e:
            raise TeacherError(f"timeout: {e}", retryable=True, kind="timeout") from e
        except self._httpx.TransportError as e:
            raise TeacherError(f"transport: {e}", retryable=True, kind="connection") from e
        if r.status_code != 200:
            retry = r.status_code in (408, 429, 500, 502, 503, 504)
            raise TeacherError(f"HTTP {r.status_code}: {r.text[:500]}", retryable=retry, status=r.status_code)
        data = r.json()
        um = data.get("usageMetadata")
        meta = {"raw_usage": um, "model": data.get("modelVersion"), "response_id": data.get("responseId")}
        cands = data.get("candidates") or []
        if not cands:
            fb = data.get("promptFeedback", {})
            raise TeacherError(f"no candidates (promptFeedback={fb})", retryable=False, kind="blocked", **meta)
        cand = cands[0]
        finish = cand.get("finishReason")
        # gateway can return content.parts = null (seen 2026-11-23 with gemini-4-neon); treat as an empty reply,
        # which then fails JSON extraction and is retried by Caller instead of crashing with TypeError
        text = "".join(p.get("text", "") for p in ((cand.get("content") or {}).get("parts") or [])
                       if not p.get("thought"))
        if finish == "MAX_TOKENS":
            raise TeacherError("output truncated (MAX_TOKENS)", retryable=True, kind="max_tokens", **meta)
        if finish in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"):
            raise TeacherError(f"blocked: finishReason={finish}", retryable=False, kind="blocked", **meta)
        um = um or {}
        usage = {"input_tokens": um.get("promptTokenCount"), "output_tokens": um.get("candidatesTokenCount"),
                 "thinking_tokens": um.get("thoughtsTokenCount"), "total_tokens": um.get("totalTokenCount"),
                 "prompt_details": um.get("promptTokensDetails")}
        return Response(text=text, model=data.get("modelVersion") or req.model, finish_reason=finish, usage=usage,
                        raw_usage=meta["raw_usage"], response_id=meta["response_id"])


class MockTeacher:
    """Deterministic offline backend. `responder(req) -> dict` builds a schema-valid reply."""
    name = "mock"

    def __init__(self, responder: Callable[[Request], Any]):
        self.responder = responder
        self.calls: list[Request] = []

    def complete(self, req: Request) -> Response:
        self.calls.append(req)
        out = self.responder(req)
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        return Response(text=text, model="mock", finish_reason="STOP", usage={"input_tokens": 0, "output_tokens": 0})


Validator = Callable[[Any], list[str]]


class CallFailed(RuntimeError):
    def __init__(self, message: str, kind: str, attempts: int):
        super().__init__(message)
        self.kind, self.attempts = kind, attempts


@dataclass
class CallResult:
    data: Any
    raw_text: str
    model: str
    usage: dict
    cached: bool
    attempts: int
    cache_key: str


class Caller:
    def __init__(self, teacher, cache_dir: Path, error_log: Path, request_log: Path,
                 max_attempts: int = 3, backoff_s: float = 3.0, use_cache: bool = True,
                 max_api_calls: int | None = None, ledger=None):
        self.teacher, self.cache_dir, self.error_log, self.request_log = teacher, cache_dir, error_log, request_log
        self.max_attempts, self.backoff_s, self.use_cache = max(1, max_attempts), backoff_s, use_cache
        self.max_api_calls = max_api_calls
        self.ledger = ledger   # rsi_mvp.cost.CostLedger or None
        self.stats = {"api_calls": 0, "cache_hits": 0, "failures": 0,
                      "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}

    def call(self, req: Request, validator: Validator, schema_version: str) -> CallResult:
        key = stable_hash(self.teacher.name, req.model, req.task, req.system, req.user,
                          [m.fingerprint() for m in req.media], req.temperature, req.max_output_tokens,
                          req.media_first, schema_version,
                          *([{"fps": req.video_fps, "res": req.media_resolution, "think": req.thinking_budget}]
                            if (req.video_fps, req.media_resolution, req.thinking_budget) != (None, None, None) else []))
        cpath = self.cache_dir / req.task / f"{key}.json"
        if self.use_cache and cpath.exists():
            c = read_json(cpath)
            if validator(c["data"]):
                raise CallFailed("cached response fails current evidence/schema rules", "validation", 0)
            self.stats["cache_hits"] += 1
            if self.ledger:
                self.ledger.record(req=req, attempt=0, outcome="ok", cached=True, cache_key=key,
                                   response_model=c.get("model"))
            return CallResult(c["data"], c["raw_text"], c["model"], c.get("usage", {}), True, 0, key)
        last_err, last_kind, attempt = "", "unknown", 0
        for attempt in range(1, self.max_attempts + 1):
            if self.max_api_calls is not None and self.stats["api_calls"] >= self.max_api_calls:
                raise CallFailed(f"API call budget {self.max_api_calls} exhausted", "budget", attempt - 1)
            self.stats["api_calls"] += 1
            t0 = time.time()
            resp = None
            try:
                resp = self.teacher.complete(req)
                for k in ("input_tokens", "output_tokens", "thinking_tokens"):
                    self.stats[k] += resp.usage.get(k) or 0
                append_jsonl(self.request_log, {"time": now(), "task": req.task, "item_id": req.item_id,
                                                "model": resp.model, "attempt": attempt, "cache_key": key,
                                                "seconds": round(time.time() - t0, 2), "usage": resp.usage,
                                                "finish_reason": resp.finish_reason,
                                                "media": [m.fingerprint() for m in req.media]})
                data = extract_json(resp.text)
                problems = validator(data)
                if problems:
                    raise _SchemaError("; ".join(problems[:8]))
                self._ledger(req, attempt, "ok", t0, resp=resp, key=key)
                write_json(cpath, {"task": req.task, "item_id": req.item_id, "model": resp.model,
                                   "usage": resp.usage, "created_at": now(), "cache_key": key,
                                   "raw_text": resp.text, "data": data})
                return CallResult(data, resp.text, resp.model, resp.usage, False, attempt, key)
            except TeacherError as e:
                last_err, last_kind = str(e), e.kind
                self._log(req, attempt, e.kind, str(e), e.status)
                self._ledger(req, attempt, f"error:{e.kind}", t0, err=e, key=key)
                if not e.retryable:
                    break
            except (JSONExtractError, _SchemaError) as e:
                last_kind = "invalid_json" if isinstance(e, JSONExtractError) else "schema"
                last_err = str(e)
                self._log(req, attempt, last_kind, last_err, None)
                self._ledger(req, attempt, f"error:{last_kind}", t0, resp=resp, key=key)
            if attempt < self.max_attempts and self.backoff_s:
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
        self.stats["failures"] += 1
        raise CallFailed(f"{req.task}/{req.item_id}: {last_err}", last_kind, attempt)

    def _ledger(self, req, attempt, outcome, t0, resp=None, err=None, key=None) -> None:
        if not self.ledger:
            return
        if resp is not None:
            raw, model, rid, status = getattr(resp, "raw_usage", None), resp.model, getattr(resp, "response_id", None), 200
        elif err is not None:
            raw, model, rid, status = getattr(err, "raw_usage", None), getattr(err, "model", None),                 getattr(err, "response_id", None), getattr(err, "status", None)
        else:
            raw = model = rid = status = None
        self.ledger.record(req=req, attempt=attempt, outcome=outcome, seconds=round(time.time() - t0, 2),
                           raw_usage=raw, response_model=model, response_id=rid, http_status=status,
                           error_kind=getattr(err, "kind", None), cache_key=key)

    def _log(self, req: Request, attempt: int, kind: str, msg: str, status: int | None) -> None:
        append_jsonl(self.error_log, {"time": now(), "task": req.task, "item_id": req.item_id, "attempt": attempt,
                                      "kind": kind, "status": status, "message": msg[:2000], "model": req.model})


class _SchemaError(ValueError):
    pass


def make_teacher(cfg: dict, mock_responder: Callable | None = None):
    t = cfg["teacher"]
    if t["provider"] == "mock" or mock_responder is not None:
        if mock_responder is None:
            from .mock import default_responder
            mock_responder = default_responder
        return MockTeacher(mock_responder)
    if t["provider"] != "gemini":
        raise ValueError(f"unknown teacher provider {t['provider']!r}")
    return GeminiTeacher(base_url=os.environ.get(t["base_url_env"], ""), api_key=os.environ.get(t["api_key_env"], ""),
                         api_root=t.get("api_root", "/v1beta"), proxy=(cfg.get("network") or {}).get("proxy"),
                         timeout_s=float(t.get("timeout_s", 300)))

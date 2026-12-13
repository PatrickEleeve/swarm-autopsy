"""OpenAI-compatible HTTP client for SubQ Savant (`subq-savant-1.4` at `https://api.subq.ai/v1`)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"

# SubQ Savant pricing (USD per 1M tokens)
PRICE_INPUT_PER_M = 0.10
PRICE_CACHED_INPUT_PER_M = 0.01
PRICE_OUTPUT_PER_M = 0.50


def load_dotenv(env_path: Path | None = None) -> None:
    """Minimal .env loader (does not overwrite existing environment variables)."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for p in candidates:
        if p and p.is_file():
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            return


@dataclass
class SavantResponse:
    content: str
    reasoning_content: str | None
    finish_reason: str | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int
    elapsed_s: float
    estimated_cost_usd: float
    raw_response: dict[str, Any]


class SavantAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"SubQ Savant API error (HTTP {status_code}): {message}")
        self.status_code = status_code
        self.body = body


class SavantClient:
    """Zero-dependency OpenAI-compatible client for SubQ Savant."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: int = 600,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.environ.get("SUBQ_API_KEY", "").strip()
        self.base_url = (base_url or os.environ.get("SUBQ_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("SUBQ_MODEL") or DEFAULT_MODEL
        self.timeout_s = timeout_s

    def _require_key(self) -> str:
        if not self.api_key:
            raise SavantAPIError(
                401,
                "SUBQ_API_KEY is not set. Export SUBQ_API_KEY or add it to your local .env file.",
            )
        return self.api_key

    def list_models(self) -> list[dict[str, Any]]:
        key = self._require_key()
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return list(data.get("data", []))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise SavantAPIError(e.code, body[:300], body) from e

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = 32768,
        reasoning_effort: str | None = "low",
        max_retries: int = 2,
    ) -> SavantResponse:
        """Call chat/completions requesting structured JSON output (temperature fixed at 1 on Savant)."""
        key = self._require_key()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if json_schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": json_schema}

        url = f"{self.base_url}/chat/completions"
        last_err: Exception | None = None

        for attempt in range(max_retries + 1):
            t0 = time.time()
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.time() - t0, 2)
                choice = (raw.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "")
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                usage = raw.get("usage") or {}
                prompt_toks = int(usage.get("prompt_tokens") or 0)
                comp_toks = int(usage.get("completion_tokens") or 0)
                total_toks = int(usage.get("total_tokens") or (prompt_toks + comp_toks))
                details = usage.get("prompt_tokens_details") or {}
                cached_toks = int(details.get("cached_tokens") or 0)
                uncached = max(0, prompt_toks - cached_toks)
                est_cost = (
                    (uncached / 1_000_000.0) * PRICE_INPUT_PER_M
                    + (cached_toks / 1_000_000.0) * PRICE_CACHED_INPUT_PER_M
                    + (comp_toks / 1_000_000.0) * PRICE_OUTPUT_PER_M
                )
                return SavantResponse(
                    content=content,
                    reasoning_content=str(reasoning) if reasoning is not None else None,
                    finish_reason=str(choice.get("finish_reason")) if choice.get("finish_reason") is not None else None,
                    model=str(raw.get("model") or self.model),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    total_tokens=total_toks,
                    cached_tokens=cached_toks,
                    elapsed_s=elapsed,
                    estimated_cost_usd=round(est_cost, 6),
                    raw_response=raw,
                )
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                # If json_schema is unsupported, gracefully fall back to json_object once
                if e.code == 400 and "response_format" in payload and payload["response_format"].get("type") == "json_schema":
                    payload["response_format"] = {"type": "json_object"}
                    continue
                if e.code == 429 and attempt < max_retries:
                    time.sleep(15 * (attempt + 1))
                    last_err = SavantAPIError(e.code, body[:300], body)
                    continue
                raise SavantAPIError(e.code, body[:300], body) from e
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise

        assert last_err is not None
        raise last_err

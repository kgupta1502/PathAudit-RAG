from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.MULTILINE)


def strip_think_and_fences(text: str) -> str:
    cleaned = _THINK_RE.sub("", text or "").strip()
    return _FENCE_RE.sub("", cleaned).strip()


@dataclass
class LLMResponse:
    content: str
    cached: bool
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    used_schema: bool
    error: str | None = None


class LocalLLMClient:
    """OpenAI-compatible llama.cpp client with crash-safe JSONL disk caching."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "auto",
        cache_path: str | Path = "artifacts/evaluation/llm_cache.jsonl",
        timeout_s: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        self.calls_live = 0
        self.calls_cached = 0
        self.total_completion_tokens = 0
        self._load_cache()
        self.model = self._resolve_model() if model == "auto" else model

    def _resolve_model(self) -> str:
        resp = requests.get(f"{self.base_url}/v1/models", timeout=10)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return str(data[0]["id"]) if data else "local"

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if "key" in rec:
                        self._cache[rec["key"]] = rec
                except json.JSONDecodeError:
                    continue

    def _make_key(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        schema: dict[str, Any] | None,
        extra_key: str,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "system": system_prompt,
                "user": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "schema": schema,
                "extra_key": extra_key,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _save_cache_entry(self, entry: dict[str, Any]) -> None:
        self._cache[entry["key"]] = entry
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()

    def chat(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 768,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "output",
        extra_key: str = "",
        retries: int = 2,
    ) -> LLMResponse:
        key = self._make_key(system_prompt, user_prompt, temperature, max_tokens, json_schema, extra_key)
        if key in self._cache:
            rec = self._cache[key]
            self.calls_cached += 1
            return LLMResponse(
                content=str(rec["content"]),
                cached=True,
                latency_s=0.0,
                prompt_tokens=int(rec.get("prompt_tokens", 0)),
                completion_tokens=int(rec.get("completion_tokens", 0)),
                finish_reason=str(rec.get("finish_reason", "cached")),
                used_schema=bool(rec.get("used_schema", False)),
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        use_schema = json_schema is not None
        last_err: str | None = None

        for attempt in range(retries + 1):
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if use_schema and json_schema is not None:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                }

            t0 = time.perf_counter()
            try:
                resp = requests.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=body,
                    timeout=self.timeout_s,
                )
                if resp.status_code in (400, 422) and use_schema:
                    use_schema = False
                    last_err = f"schema_rejected_{resp.status_code}: {resp.text[:200]}"
                    continue
                resp.raise_for_status()
                dt = time.perf_counter() - t0
                data = resp.json()
                choice = data["choices"][0]
                content = strip_think_and_fences(choice["message"].get("content", "") or "")
                usage = data.get("usage", {})
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                finish = str(choice.get("finish_reason", ""))

                self.calls_live += 1
                self.total_completion_tokens += c_tok
                self._save_cache_entry(
                    {
                        "key": key,
                        "model": self.model,
                        "content": content,
                        "latency_s": round(dt, 4),
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "finish_reason": finish,
                        "used_schema": use_schema,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                return LLMResponse(
                    content=content,
                    cached=False,
                    latency_s=dt,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    finish_reason=finish,
                    used_schema=use_schema,
                )
            except Exception as exc:
                last_err = f"attempt_{attempt}: {exc}"
                time.sleep(0.5 * (attempt + 1))

        return LLMResponse(
            content="",
            cached=False,
            latency_s=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason="error",
            used_schema=use_schema,
            error=last_err,
        )
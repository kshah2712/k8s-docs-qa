"""Minimal client for any OpenAI-compatible chat API (Groq, Gemini, OpenAI, Ollama...)."""
import time

import httpx

from app.config import Settings


class LLMError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class LLMClient:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.settings = settings
        self.client = client or httpx.Client(timeout=settings.llm_timeout)

    def complete(self, system: str, user: str) -> str:
        s = self.settings
        if not s.llm_api_key:
            raise LLMError("LLM_API_KEY is not set", 503)
        body = {
            "model": s.llm_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        for attempt in range(3):
            try:
                response = self.client.post(
                    f"{s.llm_base_url.rstrip('/')}/chat/completions",
                    json=body,
                    headers={"Authorization": f"Bearer {s.llm_api_key}"},
                )
            except httpx.TimeoutException as exc:
                raise LLMError("the LLM request timed out", 504) from exc
            except httpx.HTTPError as exc:
                raise LLMError(f"could not reach the LLM: {type(exc).__name__}") from exc

            if response.status_code == 200:
                try:
                    return response.json()["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    raise LLMError("the LLM returned an unexpected response") from exc
            retryable = response.status_code == 429 or response.status_code >= 500
            if not retryable or attempt == 2:
                break
            try:
                wait = float(response.headers.get("retry-after", 2**attempt))
            except ValueError:
                wait = 2**attempt
            time.sleep(min(wait, 5))
        if response.status_code == 429:
            raise LLMError("the LLM is rate limiting requests, try again shortly", 503)
        raise LLMError(f"the LLM returned HTTP {response.status_code}")

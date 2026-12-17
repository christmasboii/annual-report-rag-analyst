"""Gemini call with a disk cache (same prompt + model = no second API call) and retry/fallback."""
from __future__ import annotations

import hashlib
import json
import os
import time
from functools import lru_cache

from src.config import CACHE_DIR, GEMINI_API_KEY, GEMINI_MODEL

FALLBACKS = [m for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.7-flash").split(",") if m]
STATS = {"calls": 0, "cache_hits": 0, "in_tokens": 0, "out_tokens": 0}


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _client():
    from google import genai
    if not GEMINI_API_KEY:
        raise LLMError("GEMINI_API_KEY is not set")
    from google.genai import types
    # a hung HTTP call must not stall a long eval: time out and retry instead
    timeout_ms = int(os.getenv("LLM_TIMEOUT_MS", "240000"))
    return genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=timeout_ms))


def generate_json(prompt: str, model: str | None = None, retries: int = 4) -> dict:
    models = [model or GEMINI_MODEL] + [m for m in FALLBACKS if m != (model or GEMINI_MODEL)]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    last = None
    for m in models:
        key = hashlib.sha256(f"{m}\n{prompt}".encode()).hexdigest()[:32]
        path = CACHE_DIR / f"{key}.json"
        if path.exists():
            STATS["cache_hits"] += 1
            return json.loads(path.read_text(encoding="utf-8"))
        for attempt in range(retries):
            try:
                from google.genai import types
                t = time.perf_counter()
                r = _client().models.generate_content(
                    model=m, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
                out = json.loads(r.text)
                u = r.usage_metadata
                rec = {"model": m, "latency_s": round(time.perf_counter() - t, 2),
                       "in_tokens": getattr(u, "prompt_token_count", 0) or 0,
                       "out_tokens": getattr(u, "candidates_token_count", 0) or 0, "output": out}
                STATS["calls"] += 1
                STATS["in_tokens"] += rec["in_tokens"]
                STATS["out_tokens"] += rec["out_tokens"]
                path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
            except Exception as e:  # 429/503 or bad JSON: back off, then fall back to the next model
                last = e
                msg = str(e)
                print(f"  retry {m} attempt {attempt + 1}: {msg[:100]}", flush=True)
                if "404" in msg or "exceeded your current quota" in msg:
                    break
                time.sleep(min(60, 8 * (attempt + 1)))
    raise LLMError(f"LLM call failed: {str(last)[:200]}")

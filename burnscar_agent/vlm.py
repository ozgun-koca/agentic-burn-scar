"""A thin, cached and budget-limited client for the VLM (Gemini through the google-genai SDK)."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import cv2

MODEL = "gemini-3.8-flash"
THINKING = "low"
PRICE_IN, PRICE_OUT = 0.75, 3.75     # USD per 1M tokens for gemini-3.8-flash until 31 Dec 2026 (before tax)


class BudgetExceeded(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    """Raised by `cache_only_backend` when a question is not in the cache."""


def cache_only_backend(prompt, pngs, want_json):
    """A backend that never sends anything: every question must already be in the cache (replay)."""
    raise CacheMiss("not in the cache (nothing was sent to the API)")


def to_png(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def parse_json(text):
    """Reads the first JSON object in a reply; returns {} if there is none."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        try:
            return json.loads(text[a:b + 1]) if a >= 0 and b > a else {}
        except json.JSONDecodeError:
            return {}


def gemini_backend(api_key=None, model=MODEL, thinking=THINKING, verbose=False):
    """Returns backend(prompt, pngs, want_json) -> (text, input_tokens, output_tokens) that calls Gemini.
    Rate-limit and server errors are retried with a growing wait."""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])

    def config(want_json):
        kw = {}
        if want_json:
            kw["response_mime_type"] = "application/json"
        if thinking:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=thinking)
        return types.GenerateContentConfig(**kw) if kw else None

    def backend(prompt, pngs, want_json):
        contents = [types.Part.from_bytes(data=p, mime_type="image/png") for p in pngs] + [prompt]
        t0 = time.time()
        for attempt in range(8):
            try:
                resp = client.models.generate_content(model=model, contents=contents, config=config(want_json))
                break
            except Exception as e:
                msg = str(e)
                retryable = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL"))
                if attempt == 7 or not retryable:
                    raise
                wait = 10 * (attempt + 1)
                print(f"[retry {attempt + 1}] {type(e).__name__}: {msg[:200]} -> waiting {wait}s")
                time.sleep(wait)
        um = resp.usage_metadata
        tokens_in = getattr(um, "prompt_token_count", 0) or 0
        tokens_out = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
        if verbose:
            print(f"  call ok in {time.time() - t0:.0f}s ({tokens_in} in, {tokens_out} out tokens)")
        return resp.text, tokens_in, tokens_out

    return backend


class VLM:
    """Asks one question about zero or more images and caches every answer on disk.

    The cache key covers the model, thinking level, prompt and image bytes, so a rerun with the same
    settings costs nothing and gives the same answers. New calls stop once the estimated spend of this
    session passes `max_usd`. `log` keeps one line per question (cache key, tag, token counts, cached or new),
    so the cost of a run can be computed afterwards, also when every answer came from the cache.
    """

    def __init__(self, backend, cache_dir, model=MODEL, thinking=THINKING, max_usd=3.0):
        self.backend, self.model, self.thinking, self.max_usd = backend, model, thinking, max_usd
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.usage = {"api_calls": 0, "cache_hits": 0, "tokens_in": 0, "tokens_out": 0}
        self.log = []

    def spent(self):
        return (self.usage["tokens_in"] * PRICE_IN + self.usage["tokens_out"] * PRICE_OUT) / 1e6

    def __call__(self, prompt, images=(), want_json=True, tag=""):
        pngs = [to_png(im) for im in images]
        key = hashlib.sha256(json.dumps([self.model, self.thinking, prompt, want_json]).encode() + b"".join(pngs)).hexdigest()[:24]
        f = self.cache_dir / f"{key}.json"
        cached = f.exists()
        if cached:
            rec = json.loads(f.read_text())
            with self.lock:
                self.usage["cache_hits"] += 1
        else:
            with self.lock:
                if self.spent() > self.max_usd:
                    raise BudgetExceeded(f"estimated spend ${self.spent():.2f} is above max_usd = {self.max_usd}")
            text, tin, tout = self.backend(prompt, pngs, want_json)
            rec = {"model": self.model, "thinking": self.thinking, "tag": tag, "prompt": prompt,
                   "text": text, "tokens_in": tin, "tokens_out": tout}
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, f)
            with self.lock:
                self.usage["api_calls"] += 1
                self.usage["tokens_in"] += tin
                self.usage["tokens_out"] += tout
        with self.lock:
            self.log.append({"key": key, "tag": tag, "cached": cached,
                             "tokens_in": rec.get("tokens_in") or 0, "tokens_out": rec.get("tokens_out") or 0})
        return parse_json(rec["text"]) if want_json else rec["text"]

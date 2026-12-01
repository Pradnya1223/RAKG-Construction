import os
import time
import json
import sqlite3
import hashlib
import threading

try:
    from ollama import Client as _OllamaClient
except Exception as e:
    raise SystemExit(
        "The `ollama` python package is required (pip install ollama). "
        f"Import failed: {e}"
    )

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "bge-m3")
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
LLM_MIN_INTERVAL = float(os.environ.get("LLM_MIN_INTERVAL", "0.5"))
LLM_CACHE_PATH = os.environ.get("LLM_CACHE_PATH", ".llm_cache.sqlite")
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "3"))

_last_call_ts = 0.0
_lock = threading.Lock()


class DailyQuotaExhausted(RuntimeError):
    """Kept for API compatibility with the Gemini version of this file.
    Local Ollama has no quota, so this is only raised on repeated connection
    failure (server down)."""


# ----------------------------------------------------------------- cache
def _cache_conn():
    conn = sqlite3.connect(LLM_CACHE_PATH, check_same_thread=False)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS resp ("
        "  k TEXT PRIMARY KEY, model TEXT, prompt TEXT, reply TEXT, ts REAL)"
    )
    conn.commit()
    return conn


_cache = None


def _cache_get(model, prompt):
    global _cache
    if _cache is None:
        _cache = _cache_conn()
    k = hashlib.sha256(f"{model}::{prompt}".encode("utf-8")).hexdigest()
    row = _cache.execute("SELECT reply FROM resp WHERE k=?", (k,)).fetchone()
    return row[0] if row else None, k


def _cache_put(k, model, prompt, reply):
    global _cache
    if _cache is None:
        _cache = _cache_conn()
    _cache.execute(
        "INSERT OR REPLACE INTO resp(k,model,prompt,reply,ts) VALUES(?,?,?,?,?)",
        (k, model, prompt, reply, time.time()),
    )
    _cache.commit()


# --------------------------------------------------------------- wrappers
class _OllamaChat:
    """Minimal .invoke(prompt)->str wrapper, cache + throttle."""

    def __init__(self, model=None):
        self.model = model or OLLAMA_MODEL
        self.client = _OllamaClient(host=OLLAMA_BASE_URL)

    def invoke(self, prompt, **kwargs):
        return safe_invoke(self, prompt)

    # the real call (used by safe_invoke)
    def _raw_invoke(self, prompt):
        cached, k = _cache_get(self.model, prompt)
        if cached is not None:
            return cached
        with _lock:
            global _last_call_ts
            wait = LLM_MIN_INTERVAL - (time.time() - _last_call_ts)
            if wait > 0:
                time.sleep(wait)
            _last_call_ts = time.time()

        last_err = None
        for attempt in range(LLM_MAX_RETRIES):
            try:
                r = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"num_ctx": OLLAMA_NUM_CTX, "temperature": 0.0},
                )
                reply = r["message"]["content"] if isinstance(r, dict) else \
                    r.message.content
                _cache_put(k, self.model, prompt, reply)
                return reply
            except Exception as e:
                last_err = e
                # connection errors -> backoff, then give up (no infinite loop)
                time.sleep(2 ** attempt)
        raise DailyQuotaExhausted(
            f"Ollama call failed {LLM_MAX_RETRIES} times for model "
            f"{self.model}. Is `ollama serve` running at {OLLAMA_BASE_URL}? "
            f"Last error: {last_err}"
        )


class _OllamaEmbed:
    """embed_documents / embed_query over Ollama embeddings endpoint."""

    def __init__(self, model=None):
        self.model = model or OLLAMA_EMBED_MODEL
        self.client = _OllamaClient(host=OLLAMA_BASE_URL)

    def _embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            r = self.client.embeddings(model=self.model, prompt=t)
            out.append(list(r["embedding"]) if isinstance(r, dict) else list(r.embedding))
        return out

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed(text)[0]

    # alias so kgAgent can call emb(texts) too
    def __call__(self, texts):
        return self._embed(texts)


# ----------------------------------------------------------------- public
_llm_singleton = None
_emb_singleton = None


def get_llm(model=None):
    global _llm_singleton
    if _llm_singleton is None or model is not None:
        _llm_singleton = _OllamaChat(model=model)
    return _llm_singleton


def get_embeddings(model=None):
    global _emb_singleton
    if _emb_singleton is None or model is not None:
        _emb_singleton = _OllamaEmbed(model=model)
    return _emb_singleton


def safe_invoke(model, prompt):

    if isinstance(model, _OllamaChat):
        return model._raw_invoke(prompt)

    cached, k = _cache_get(getattr(model, "model", str(model)), prompt)
    if cached is not None:
        return cached

    with _lock:
        global _last_call_ts
        wait = LLM_MIN_INTERVAL - (time.time() - _last_call_ts)
        if wait > 0:
            time.sleep(wait)
        _last_call_ts = time.time()

    resp = model.invoke(prompt)
    reply = resp if isinstance(resp, str) else getattr(resp, "content", str(resp))
    _cache_put(k, getattr(model, "model", str(model)), prompt, reply)
    return reply

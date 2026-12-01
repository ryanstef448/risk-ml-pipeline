"""LLM provider abstraction.

``MockLLM``    deterministic, offline, free. Produces structured outputs by template /
               extraction from the context it is given. Used by tests, CI and evals.
``GeminiLLM``  Google Gemini via the ``google-genai`` SDK. The same class talks to either
               the Gemini Developer API (``GEMINI_API_KEY``, free tier) or Vertex AI
               (``provider: vertex`` + Application Default Credentials).

Every call is timed and its token usage captured so it can be logged to ``llm_calls``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class LLMResponse:
    text: str
    parsed: BaseModel | None
    provider: str
    model: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMClient(Protocol):
    provider: str
    model: str
    embedding_model: str

    def generate(self, prompt: str, *, system: str, schema: type[BaseModel],
                 temperature: float = 0.2, mock_payload: dict | None = None) -> LLMResponse: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class MockLLM:
    """Offline stand-in. Callers pass ``mock_payload`` -- the deterministic output a template
    or extractive step produced -- and the mock returns it through the same parsing path a
    real model response takes, so schemas, guardrails and logging are exercised identically."""

    provider = "mock"
    model = "mock-template-v1"
    embedding_model = "tfidf-corpus-v1"

    def __init__(self):
        self._vec: TfidfVectorizer | None = None

    def fit_corpus(self, texts: list[str]) -> None:
        """Offline embeddings are TF-IDF vectors fitted on the document corpus (IDF-weighted
        unigrams + bigrams). Real providers ignore this hook."""
        self._vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True,
                                    norm="l2").fit(texts)

    def generate(self, prompt: str, *, system: str, schema: type[BaseModel],
                 temperature: float = 0.2, mock_payload: dict | None = None) -> LLMResponse:
        t0 = time.perf_counter()
        if mock_payload is None:
            raise ValueError("MockLLM requires mock_payload")
        text = json.dumps(mock_payload)
        parsed = schema.model_validate_json(text)
        return LLMResponse(text, parsed, self.provider, self.model, (time.perf_counter() - t0) * 1000,
                           input_tokens=len(prompt.split()), output_tokens=len(text.split()))

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("MockLLM.fit_corpus must be called before embed (VectorIndex does this)")
        return self._vec.transform(texts).toarray().astype(np.float32)


class GeminiLLM:
    """Gemini Developer API or Vertex AI through the unified google-genai SDK."""

    def __init__(self, model: str, embedding_model: str, *, vertex: bool = False,
                 location: str = "us-central1", client: Any = None):
        self.provider = "vertex" if vertex else "gemini"
        self.model = model
        self.embedding_model = embedding_model
        if client is not None:  # injected (tests)
            self._client = client
            return
        from google import genai  # optional dependency: pip install riskpipe[genai]

        if vertex:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise RuntimeError("provider 'vertex' needs GOOGLE_CLOUD_PROJECT and ADC "
                                   "(gcloud auth application-default login)")
            self._client = genai.Client(vertexai=True, project=project, location=location)
        else:
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("provider 'gemini' needs GEMINI_API_KEY (free key: "
                                   "https://aistudio.google.com/apikey) -- or use provider 'mock'")
            self._client = genai.Client(api_key=key)

    def generate(self, prompt: str, *, system: str, schema: type[BaseModel],
                 temperature: float = 0.2, mock_payload: dict | None = None) -> LLMResponse:
        from google.genai import types

        t0 = time.perf_counter()
        resp = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        latency = (time.perf_counter() - t0) * 1000
        text = resp.text or ""
        try:
            parsed = schema.model_validate_json(text)
        except Exception:
            parsed = None  # surfaced to the caller as a schema violation
        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(text, parsed, self.provider, self.model, latency,
                           getattr(usage, "prompt_token_count", None),
                           getattr(usage, "candidates_token_count", None))

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.models.embed_content(model=self.embedding_model, contents=texts)
        mat = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        return mat / np.linalg.norm(mat, axis=1, keepdims=True).clip(min=1e-12)


def get_client(llm_cfg, provider: str | None = None) -> LLMClient:
    provider = provider or os.environ.get("RISKPIPE_LLM_PROVIDER") or llm_cfg.provider
    if provider == "mock":
        return MockLLM()
    if provider in ("gemini", "vertex"):
        return GeminiLLM(llm_cfg.model, llm_cfg.embedding_model, vertex=provider == "vertex",
                         location=llm_cfg.vertex_location)
    raise ValueError(f"unknown LLM provider {provider!r} (expected mock | gemini | vertex)")

"""Embedding backends.

The default backend is a dependency-free hashing embedder.  It is not a
replacement for a trained model, but it gives the demo real dense vectors and
keeps the whole system runnable without a GPU, API key or model download.

Production can switch to BGE-M3 (local FlagEmbedding / sentence-transformers) or
an OpenAI-compatible embedding endpoint via ``EMBEDDING_PROVIDER``.
"""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from langchain_core.embeddings import Embeddings

from ..config import get_settings

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-zA-Z]+|\d+(?:\.\d+)?")
_STOP = {
    "的",
    "了",
    "吗",
    "呢",
    "啊",
    "呀",
    "吧",
    "哦",
    "嗯",
    "我",
    "你",
    "您",
    "他",
    "她",
    "它",
    "是",
    "在",
    "有",
    "和",
    "与",
    "就",
    "都",
    "也",
    "很",
    "请",
    "问",
    "请问",
    "怎么",
    "如何",
    "什么",
    "这个",
    "那个",
}


def tokenize(text: str, *, keep_stop: bool = False) -> list[str]:
    """Tokenise Chinese + English text without a dictionary dependency.

    Chinese is represented by characters, bigrams and (for longer runs) the full
    phrase.  Bigrams are the workhorse for BM25 and dense hashing; single
    characters keep recall for short queries such as "退款".
    """

    text = (text or "").lower()
    tokens: list[str] = []

    for run in _CJK.findall(text):
        if len(run) <= 4:
            tokens.append(run)
        for ch in run:
            if keep_stop or ch not in _STOP:
                tokens.append(ch)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if keep_stop or bg not in _STOP:
                tokens.append(bg)
        if len(run) >= 3:
            for i in range(len(run) - 2):
                tokens.append(run[i : i + 3])

    for word in _WORD.findall(text):
        w = word.lower()
        if keep_stop or w not in _STOP:
            tokens.append(w)

    return tokens or [text.strip().lower() or "empty"]


def _hash(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    index = value % dim
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return index, sign


class LocalHashEmbeddings(Embeddings):
    """Deterministic signed feature hashing over Chinese n-grams."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            index, sign = _hash(token, self.dim)
            # Sublinear term frequency; bigrams matter more than single chars.
            weight = (1.0 + math.log(count)) * (1.0 if len(token) >= 2 else 0.45)
            vector[index] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class HTTPEmbeddings(Embeddings):
    """OpenAI-compatible ``/embeddings`` endpoint (also works with TEI gateways)."""

    def __init__(self, url: str, api_key: str = "", model: str = "bge-m3") -> None:
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def _request(self, texts: list[str]) -> list[list[float]]:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"input": texts, "model": self.model}
        with httpx.Client(timeout=60) as client:
            response = client.post(self.url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        if isinstance(data, dict) and "data" in data:
            return [item["embedding"] for item in data["data"]]
        if isinstance(data, dict) and "embeddings" in data:
            return data["embeddings"]
        if isinstance(data, list):
            return data
        raise RuntimeError("Unsupported embedding response format")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._request(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._request([text])[0]


class SentenceTransformerEmbeddings(Embeddings):
    """Lazy local BGE-M3 adapter (requires ``sentence-transformers``)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "EMBEDDING_PROVIDER=bge_m3 需要安装 sentence-transformers："
                "pip install sentence-transformers"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode([text], normalize_embeddings=True)[0]
        return np.asarray(vector, dtype=np.float32).tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    settings = get_settings()
    provider = settings.embedding_provider.lower().strip()

    if provider in {"openai", "http", "tei"}:
        if not settings.embedding_api_url:
            raise RuntimeError("EMBEDDING_API_URL 未配置")
        return HTTPEmbeddings(
            settings.embedding_api_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
        )
    if provider in {"bge_m3", "bge-m3", "sentence_transformers"}:
        return SentenceTransformerEmbeddings(settings.embedding_model)
    return LocalHashEmbeddings(dim=settings.embedding_dim)


def mean_vector(vectors: Iterable[Sequence[float]]) -> np.ndarray:
    array = np.asarray(list(vectors), dtype=np.float32)
    if array.size == 0:
        return np.zeros(0, dtype=np.float32)
    return array.mean(axis=0)

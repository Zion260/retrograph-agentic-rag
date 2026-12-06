"""Hybrid dense + BM25 retrieval with RRF fusion and a light reranker."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ..config import get_settings
from .chunker import KnowledgeBase
from .embeddings import get_embeddings, tokenize


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.n = len(corpus)
        self.doc_len = [len(tokens) for tokens in corpus]
        self.avgdl = sum(self.doc_len) / max(self.n, 1)
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for tokens in corpus:
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self.tf.append(counts)
            for token in counts:
                df[token] = df.get(token, 0) + 1
        self.idf = {
            token: math.log(1 + (self.n - count + 0.5) / (count + 0.5))
            for token, count in df.items()
        }

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        result = np.zeros(self.n, dtype=np.float32)
        for i in range(self.n):
            counts = self.tf[i]
            dl = self.doc_len[i] or 1
            score = 0.0
            for token in query_tokens:
                freq = counts.get(token)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                score += self.idf.get(token, 0.0) * freq * (self.k1 + 1) / denom
            result[i] = score
        return result


@dataclass
class RetrievalHit:
    document: Document
    score: float
    dense_score: float
    sparse_score: float
    rrf_score: float
    matched_queries: list[str]

    @property
    def metadata(self) -> dict[str, Any]:
        return self.document.metadata

    @property
    def parent_id(self) -> str:
        return str(self.metadata.get("parent_id", ""))

    @property
    def snippet(self) -> str:
        return _snippet(self.document.page_content, " ".join(self.matched_queries))

    def citation(self, rank: int) -> dict[str, Any]:
        meta = self.metadata
        return {
            "id": meta.get("chunk_id"),
            "doc_id": meta.get("doc_id"),
            "title": meta.get("title"),
            "section": meta.get("section"),
            "snippet": self.snippet,
            "content": str(meta.get("parent_text", ""))[:1200],
            "score": round(float(self.score), 4),
            "dense_score": round(float(self.dense_score), 4),
            "sparse_score": round(float(self.sparse_score), 4),
            "source": meta.get("source"),
            "category": meta.get("category"),
            "rank": rank,
        }


def _snippet(text: str, query: str, limit: int = 190) -> str:
    query_tokens = set(tokenize(query))
    sentences = [s.strip() for s in text.replace("\n", " ").split("。") if s.strip()]
    if not sentences:
        return text[:limit]
    best = max(
        sentences,
        key=lambda s: len(query_tokens & set(tokenize(s))) * 2 + (1 if len(s) < 160 else 0),
    )
    snippet = best.strip()
    if not snippet.endswith(("。", "！", "？")):
        snippet += "。"
    return snippet[:limit]


SYNONYMS: dict[str, str] = {
    "清洗": "清洁 保养 维护",
    "清洁": "清洗 保养",
    "续航": "电池 充电 使用时间",
    "退款": "退货 售后 原路退回",
    "退货": "退款 售后",
    "发票": "开票 抬头 税号",
    "开票": "发票 抬头 税号",
    "降噪": "主动降噪 通透模式",
    "防水": "IPX 游泳 淋雨",
    "安装": "组装 调试 安装",
    "连接": "配对 蓝牙 多点连接",
    "价格": "售价 原价 优惠",
    "库存": "现货 有货 缺货",
    "保修": "质保 维修 售后",
    "运费": "快递费 包邮",
    "改地址": "修改地址 改派 拦截",
}


def _expand_synonyms(query: str) -> str:
    additions: list[str] = []
    for word, expansion in SYNONYMS.items():
        if word in query:
            additions.append(expansion)
    return query + (" " + " ".join(additions) if additions else "")


def _coverage(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    return len(query_tokens & set(tokenize(text))) / len(query_tokens)


def _exact_phrase(query: str, text: str) -> float:
    normalized_query = re.sub(r"[\s，。！？、,.!?]", "", query)
    normalized_text = re.sub(r"[\s，。！？、,.!?]", "", text)
    if len(normalized_query) < 3:
        return 0.0
    if normalized_query in normalized_text:
        return 1.0
    for size in (6, 5, 4):
        if len(normalized_query) >= size:
            for index in range(len(normalized_query) - size + 1):
                if normalized_query[index : index + size] in normalized_text:
                    return 0.35
    return 0.0


class HybridRetriever:
    def __init__(
        self,
        kb: KnowledgeBase,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.kb = kb
        self.embeddings = embeddings or get_embeddings()
        self.chunks = kb.chunks
        self.corpus_tokens = [tokenize(chunk.page_content) for chunk in self.chunks]
        self.bm25 = BM25(self.corpus_tokens)
        self.vectors = np.asarray(
            self.embeddings.embed_documents([chunk.page_content for chunk in self.chunks]),
            dtype=np.float32,
        )
        if self.vectors.ndim == 1:
            self.vectors = self.vectors.reshape(1, -1)
        self.chunk_ids = [str(chunk.metadata["chunk_id"]) for chunk in self.chunks]
        self.id_to_index = {chunk_id: i for i, chunk_id in enumerate(self.chunk_ids)}
        self.settings = get_settings()

    # ------------------------------------------------------------------ core
    def _rank_candidates(self, query: str, limit: int):
        query = _expand_synonyms(query)
        query_tokens = tokenize(query)
        sparse = self.bm25.scores(query_tokens)
        query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        dense = self.vectors @ query_vector

        dense_order_all = [int(index) for index in np.argsort(-dense)]
        sparse_order_all = [int(index) for index in np.argsort(-sparse)]

        candidates: list[int] = []
        seen: set[int] = set()
        for index in dense_order_all[:limit] + sparse_order_all[:limit]:
            if index not in seen:
                candidates.append(index)
                seen.add(index)

        dense_rank = {index: rank + 1 for rank, index in enumerate(dense_order_all)}
        sparse_rank = {index: rank + 1 for rank, index in enumerate(sparse_order_all)}
        return candidates, dense, sparse, dense_rank, sparse_rank

    def _fuse_one(self, query: str, weight: float = 1.0) -> dict[int, float]:
        candidates, dense, sparse, dense_rank, sparse_rank = self._rank_candidates(
            query, self.settings.retrieval_candidate_k
        )
        query_tokens = set(tokenize(_expand_synonyms(query)))
        fused: dict[int, float] = {}
        for index in candidates:
            text = self.chunks[index].page_content
            meta = self.chunks[index].metadata
            title_text = str(meta.get("title", "")) + " " + str(meta.get("section", ""))
            coverage = _coverage(query_tokens, text)
            title_coverage = _coverage(query_tokens, title_text)
            phrase = _exact_phrase(query, text)
            priority = float(meta.get("priority", 50)) / 100.0
            rrf = (
                self.settings.dense_weight / (self.settings.rrf_k + dense_rank[index])
                + self.settings.sparse_weight / (self.settings.rrf_k + sparse_rank[index])
            )
            fused[index] = weight * (
                rrf
                + 0.0018 * coverage
                + 0.0022 * title_coverage
                + 0.0028 * phrase
                + 0.0006 * priority
            )
        return fused

    def search_many(
        self,
        queries: Iterable[str],
        *,
        top_k: int | None = None,
        product_id: str | None = None,
    ) -> list[RetrievalHit]:
        query_list = [q.strip() for q in queries if q and q.strip()]
        if not query_list:
            return []
        top_k = top_k or self.settings.retrieval_top_k

        score_map: dict[int, float] = {}
        matched: dict[int, list[str]] = {}
        for position, query in enumerate(query_list[:6]):
            weight = 1.25 if position == 0 else 1.0
            for index, score in self._fuse_one(query, weight=weight).items():
                score_map[index] = score_map.get(index, 0.0) + score
                matched.setdefault(index, []).append(query)

        if not score_map:
            return []

        max_score = max(score_map.values()) or 1.0
        query_tokens = set(tokenize(_expand_synonyms(query_list[0])))
        ranked = sorted(score_map.items(), key=lambda item: item[1], reverse=True)

        hits: list[RetrievalHit] = []
        for index, fused_score in ranked:
            chunk = self.chunks[index]
            meta = chunk.metadata
            text = chunk.page_content
            combined_query = " ".join(matched.get(index, []))
            coverage = _coverage(query_tokens, text)
            title_coverage = _coverage(
                query_tokens, str(meta.get("title", "")) + " " + str(meta.get("section", ""))
            )
            section = str(meta.get("section", ""))
            section_coverage = _coverage(query_tokens, section)
            section_hit = 1.0 if any(
                len(token) >= 2 and token in section for token in query_tokens
            ) else 0.0
            phrase = _exact_phrase(query_list[0], text)
            product_bonus = 0.05 if product_id and product_id in (meta.get("product_ids") or []) else 0.0
            priority = float(meta.get("priority", 50)) / 100.0
            normalized = fused_score / max_score
            final = min(
                1.0,
                0.40 * normalized
                + 0.15 * coverage
                + 0.15 * title_coverage
                + 0.15 * section_coverage
                + 0.10 * section_hit
                + 0.03 * phrase
                + 0.02 * priority
                + product_bonus,
            )
            dense_score, sparse_score = self._scores_for(index, combined_query)
            hits.append(
                RetrievalHit(
                    document=chunk,
                    score=final,
                    dense_score=dense_score,
                    sparse_score=sparse_score,
                    rrf_score=fused_score,
                    matched_queries=matched.get(index, []),
                )
            )

        hits.sort(key=lambda hit: hit.score, reverse=True)

        # A product-scoped question must stay inside that product's guide.
        # Without this guard, generic words such as "质保" can surface a chair
        # manual for a watch question.
        if product_id:
            product_hits = [
                hit for hit in hits if product_id in (hit.metadata.get("product_ids") or [])
            ]
            if product_hits:
                hits = product_hits

        # Parent-aware diversification: keep at most two children per section.
        diversified: list[RetrievalHit] = []
        per_parent: dict[str, int] = {}
        for hit in hits:
            if per_parent.get(hit.parent_id, 0) >= 2:
                continue
            per_parent[hit.parent_id] = per_parent.get(hit.parent_id, 0) + 1
            diversified.append(hit)
            if len(diversified) >= top_k:
                break
        return diversified

    def _scores_for(self, index: int, query: str) -> tuple[float, float]:
        query_tokens = tokenize(query)
        sparse = float(self.bm25.scores(query_tokens)[index])
        query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        dense = float(self.vectors[index] @ query_vector)
        sparse_norm = 1.0 / (1.0 + math.exp(-sparse / 2.0))
        dense_norm = max(0.0, min(1.0, (dense + 1) / 2))
        return dense_norm, sparse_norm

    def search(self, query: str, *, top_k: int | None = None, product_id: str | None = None) -> list[RetrievalHit]:
        return self.search_many([query], top_k=top_k, product_id=product_id)

    def stats(self) -> dict[str, Any]:
        return {
            **self.kb.stats(),
            "dimension": int(self.vectors.shape[1]) if self.vectors.size else 0,
            "backend": self.embeddings.__class__.__name__,
        }

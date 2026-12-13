"""Retrievers over the chunks of one book: BM25 alone, or BM25 fused with embedding similarity.

Lexical search finds the exact words of a question (names, numbers, rare terms); embeddings find
the same meaning in other words. Reciprocal rank fusion merges the two rankings without having to
compare their scores, which live on different scales."""

import logging
import math
import re
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from fastembed import TextEmbedding

from ready_agent.rag.contracts import Chunk, RetrieverStrategy

TOP_K: Final = 4
RRF_K: Final = 60  # the constant of reciprocal rank fusion: damps the weight of the very top ranks
DEPTH: Final = 20  # how many results of each ranking are fused
BM25_K1: Final = 1.5  # how fast repeating a word stops adding to a chunk's score
BM25_B: Final = 0.75  # how much a long chunk is penalised for its length
# chunks embedded at a time: 16 full chunks take about 0.3 s on a laptop's CPU (32 take twice as
# long, for no more chunks per second), so an index no longer wanted stops that soon; a whole book
# takes minutes
EMBED_BATCH: Final = 16
_WORD: Final = re.compile(r"\w+")

type Vectors = npt.NDArray[np.float32]

_log = logging.getLogger(__name__)


class Embedder(Protocol):
    """Turns texts into vectors, one row per text. The rows need not be unit length: the
    retriever checks and normalises them."""

    def embed(self, texts: list[str]) -> Vectors: ...


class EmbeddingModelError(RuntimeError):
    """The embedding model cannot be loaded. The message is shown to the user."""


class IndexingAbandoned(Exception):
    """An index was left unfinished: it is no longer wanted (a newer book, or READy is stopping)."""


def raise_if_abandoned(cancelled: threading.Event | None) -> None:
    """Raise IndexingAbandoned once `cancelled` is set."""
    if cancelled is not None and cancelled.is_set():
        raise IndexingAbandoned("the index is no longer wanted")


class FastEmbedEmbedder:
    """A fastembed model, created on first use, so READy starts without waiting for it.
    `locate_model` returns the model's directory with every file verified
    (models.ensure_embedding_model, which downloads what is missing): fastembed itself never
    downloads anything. Safe to share between threads."""

    def __init__(self, model_name: str, locate_model: Callable[[], Path]) -> None:
        self._model_name = model_name
        self._locate_model = locate_model
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> Vectors:
        return np.asarray(list(self._loaded().embed(texts)), dtype=np.float32)

    def _loaded(self) -> TextEmbedding:
        with self._lock:  # two first uses at once must not load the model twice
            if self._model is None:
                _log.info("loading the embedding model %s", self._model_name)
                try:
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        specific_model_path=str(self._locate_model()),
                        local_files_only=True,
                    )
                except Exception as exc:  # the download, the files, ONNX Runtime: each fails its own way
                    raise EmbeddingModelError(
                        f"the embedding model {self._model_name} could not be loaded: connect to the internet "
                        "once to download it, or set READY_RETRIEVER=bm25."
                    ) from exc
            return self._model


class BM25Index:
    """Okapi BM25 over tokenised chunks, with the idf of Lucene: log(1 + (N - n + 0.5) / (n + 0.5))
    for a word found in n of the N chunks. That idf stays positive, so on a book of one or two
    chunks a word still counts (the classic log((N - n + 0.5) / (n + 0.5)) is zero or negative for
    a word in half the chunks or more). A chunk scores only through the query words it contains:
    one without any of them scores 0.

    Each word keeps the list of the chunks that contain it, with its term-frequency weight, so a
    query costs the postings of its words rather than a pass over every chunk."""

    def __init__(self, corpus: list[list[str]], *, k1: float = BM25_K1, b: float = BM25_B) -> None:
        total = sum(len(tokens) for tokens in corpus)
        if not total:
            raise ValueError("BM25 needs at least one word in the corpus")
        average = total / len(corpus)
        postings: dict[str, list[tuple[int, float]]] = {}
        for position, tokens in enumerate(corpus):
            norm = k1 * (1 - b + b * len(tokens) / average)
            for word, tf in Counter(tokens).items():
                postings.setdefault(word, []).append((position, tf * (k1 + 1) / (tf + norm)))
        self._idf = {
            word: math.log(1 + (len(corpus) - len(hits) + 0.5) / (len(hits) + 0.5)) for word, hits in postings.items()
        }
        self._postings = postings

    def scores(self, query: list[str]) -> dict[int, float]:
        """The score of every chunk that contains a word of `query`, by position; a repeated query
        word counts each time, as in BM25."""
        scores: dict[int, float] = {}
        for word in query:
            idf = self._idf.get(word)
            if idf is None:
                continue
            for position, weight in self._postings[word]:
                scores[position] = scores.get(position, 0.0) + idf * weight
        return scores


class BM25Retriever(RetrieverStrategy):
    """Lexical retrieval with BM25 over lower-case word tokens. Only the chunks that contain a word
    of the query are returned: a chunk without any of them does not match, however small the book."""

    def __init__(self, chunks: list[Chunk]) -> None:
        super().__init__(chunks)
        self._index: BM25Index | None = None
        self._fit()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _WORD.findall(text.lower())

    def _fit(self) -> BM25Index | None:
        """The BM25 index, built once; None when no chunk has a word (BM25 divides by the average
        chunk length)."""
        if self._index is None:
            corpus = [self._tokenize(chunk.text) for chunk in self.chunks]
            if any(corpus):
                self._index = BM25Index(corpus)
        return self._index

    def ranked(self, query: str) -> list[int]:
        """Positions of the matching chunks, best first; equal scores keep the reading order."""
        tokens = self._tokenize(query)
        index = self._fit()
        if not tokens or index is None:
            return []
        scores = index.scores(tokens)
        return sorted(scores, key=lambda i: (-scores[i], i))

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[Chunk]:
        return [self.chunks[i] for i in self.ranked(query)[:top_k]]


class HybridRRFRetriever(RetrieverStrategy):
    """BM25 and cosine similarity of embeddings, fused by reciprocal rank fusion: each chunk scores
    the sum of 1 / (rrf_k + rank) over the top `depth` of both rankings. The chunks are embedded
    once, when the retriever is made, EMBED_BATCH at a time: setting `cancelled` stops that
    between two batches, and the retriever is not made (IndexingAbandoned)."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        *,
        rrf_k: int = RRF_K,
        depth: int = DEPTH,
        cancelled: threading.Event | None = None,
    ) -> None:
        super().__init__(chunks)
        if rrf_k < 1 or depth < 1:
            raise ValueError("rrf_k and depth must be positive")
        self._embedder = embedder
        self.rrf_k = rrf_k
        self.depth = depth
        self._cancelled = cancelled  # only while the chunks are embedded, never for a query
        self._lexical = BM25Retriever(chunks)
        self._matrix: Vectors | None = None
        self._fit()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return BM25Retriever._tokenize(text)

    def _fit(self) -> Vectors:
        """The unit-length embeddings of the chunks, one row each, computed once."""
        if self._matrix is None:
            texts = [chunk.text for chunk in self.chunks]
            batches: list[Vectors] = []
            for start in range(0, len(texts), EMBED_BATCH):
                raise_if_abandoned(self._cancelled)
                batch = texts[start : start + EMBED_BATCH]
                batches.append(_unit_rows(self._embedder.embed(batch), rows=len(batch)))
            if len({vectors.shape[1] for vectors in batches}) > 1:
                raise ValueError("the embedder returned vectors of different sizes")
            self._matrix = np.concatenate(batches) if batches else _no_vectors()
        return self._matrix

    def dense_ranked(self, query: str) -> list[int]:
        """Positions of every chunk, most similar to `query` first; ties keep the reading order."""
        matrix = self._fit()
        if not len(matrix):
            return []
        (vector,) = _unit_rows(self._embedder.embed([query]), rows=1)
        if vector.shape != matrix.shape[1:]:
            raise ValueError(f"the query has {vector.size} dimensions, the chunks {matrix.shape[1]}")
        similarity = matrix @ vector
        return sorted(range(len(self.chunks)), key=lambda i: (-float(similarity[i]), i))

    def ranked(self, query: str) -> list[int]:
        """Positions of the chunks in either top `depth`, by fused score; a tie goes to the better
        lexical rank, then to the reading order."""
        if not self._tokenize(query):
            return []
        lexical = self._lexical.ranked(query)[: self.depth]
        dense = self.dense_ranked(query)[: self.depth]
        fused: dict[int, float] = {}
        for ranking in (lexical, dense):
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        lexical_rank = {i: rank for rank, i in enumerate(lexical)}
        return sorted(fused, key=lambda i: (-fused[i], lexical_rank.get(i, len(lexical)), i))

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[Chunk]:
        return [self.chunks[i] for i in self.ranked(query)[:top_k]]


def _no_vectors() -> Vectors:
    return np.zeros((0, 0), dtype=np.float32)


def _unit_rows(vectors: object, *, rows: int) -> Vectors:
    """`vectors` checked (a finite matrix with one row per text) and scaled to unit length. An
    all-zero row stays zero: it is similar to nothing."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] == 0:
        raise ValueError(f"the embedder returned an array of shape {matrix.shape} for {rows} texts")
    if not np.isfinite(matrix).all():
        raise ValueError("the embedder returned a vector that is not finite")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)

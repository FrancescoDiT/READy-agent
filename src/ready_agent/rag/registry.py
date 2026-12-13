"""Name -> strategy registry for chunkers and retrievers, as in rag_tool: the settings name a
strategy, and this module makes it. The names here are the ones settings.CHUNKERS and
settings.RETRIEVERS accept."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

from ready_agent.rag.chunking import SentenceWindowChunker
from ready_agent.rag.contracts import Chunk, ChunkingStrategy, RetrieverStrategy
from ready_agent.rag.retrieval import BM25Retriever, Embedder, HybridRRFRetriever

type ChunkerFactory = Callable[[], ChunkingStrategy]
# the embedder comes as a getter, so a retriever that needs none never creates one
type RetrieverFactory = Callable[[list[Chunk], Callable[[], Embedder]], RetrieverStrategy]

CHUNKERS: Final[Mapping[str, ChunkerFactory]] = MappingProxyType(
    {
        "sentence_window": lambda: SentenceWindowChunker(window_words=250, overlap_words=50),
    }
)
RETRIEVERS: Final[Mapping[str, RetrieverFactory]] = MappingProxyType(
    {
        "hybrid_rrf": lambda chunks, embedder: HybridRRFRetriever(chunks, embedder(), rrf_k=60, depth=20),
        "bm25": lambda chunks, _embedder: BM25Retriever(chunks),
    }
)
EMBEDDING_RETRIEVERS: Final = frozenset({"hybrid_rrf"})  # the retrievers that load an embedding model


def _check(name: str, valid: Mapping[str, object]) -> None:
    if name not in valid:
        raise ValueError(f"Unknown strategy {name!r}. Valid names: {', '.join(valid)}")


def get_chunker(name: str) -> ChunkingStrategy:
    _check(name, CHUNKERS)
    return CHUNKERS[name]()


def get_retriever(name: str, chunks: list[Chunk], embedder: Callable[[], Embedder]) -> RetrieverStrategy:
    """The retriever `name` fitted on `chunks` (blocking: a dense retriever embeds them all)."""
    _check(name, RETRIEVERS)
    return RETRIEVERS[name](chunks, embedder)


def uses_embedder(name: str) -> bool:
    _check(name, RETRIEVERS)
    return name in EMBEDDING_RETRIEVERS

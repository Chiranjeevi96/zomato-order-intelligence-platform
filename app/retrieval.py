"""Help-centre retrieval: chunking, the Chroma index and four retrievers (Part D tasks 2 and 3).

Retrievers, each returning up to 10 (doc_id, score) pairs, best first:
    dense   - cosine similarity of normalised sentence embeddings, from the Chroma index
    bm25    - BM25 keyword search on a letters-and-digits tokeniser with stopwords removed
    hybrid  - reciprocal-rank fusion of the dense and BM25 top 10, score = sum of 1 / (60 + rank)
    rerank  - the hybrid top 10 re-ordered by a cross-encoder that reads question and policy together
"""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "help_center.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_store"
COLLECTION_NAME = "help_center"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_N = 10
RRF_K = 60

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "does", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "its", "my", "of", "on", "or", "s", "say", "so",
    "that", "the", "there", "this", "to", "was", "what", "when", "where", "which", "who", "will", "with", "you",
}

_cache = {}


# ------------------------------------------------------------ corpus and chunking

def load_corpus() -> list[dict]:
    """The 18 help-centre policies as dicts with doc_id and text."""
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
               separators: tuple = ("\n\n", "\n", ". ", " ", "")) -> list[str]:
    """Recursive character splitter: split on the largest separator that leaves pieces under chunk_size,
    then merge neighbouring pieces back up to chunk_size, carrying `overlap` characters between chunks."""
    if len(text) <= chunk_size:
        return [text]
    sep = next(s for s in separators if s == "" or s in text)
    pieces = list(text) if sep == "" else [p + sep for p in text.split(sep)[:-1]] + [text.split(sep)[-1]]
    chunks, current = [], ""
    for piece in pieces:
        if len(piece) > chunk_size:                       # still too long: recurse with smaller separators
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_text(piece, chunk_size, overlap, separators[separators.index(sep) + 1:]))
        elif len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            chunks.append(current)
            carried = current[-overlap:] if overlap else ""
            current = carried + piece if len(carried) + len(piece) <= chunk_size else piece
    if current:
        chunks.append(current)
    return chunks


def category_of(doc_id: str) -> str:
    """Metadata category: the letters after ZPOL-, e.g. ZPOL-RF-01 -> RF."""
    return re.match(r"ZPOL-([A-Z]+)-", doc_id).group(1)


def make_chunks(docs: list[dict]) -> list[dict]:
    """Chunks that keep their doc_id; the indexed string is '<doc_id>: <text>' so policy IDs are searchable."""
    chunks = []
    for doc in docs:
        for k, piece in enumerate(split_text(doc["text"])):
            chunks.append({"chunk_id": f"{doc['doc_id']}#{k}", "doc_id": doc["doc_id"], "text": piece,
                           "indexed": f"{doc['doc_id']}: {piece}", "category": category_of(doc["doc_id"])})
    return chunks


# ------------------------------------------------------------ models and the Chroma index

def embedder():
    """Sentence-embedding model, loaded once; the same model embeds documents and questions."""
    if "embedder" not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache["embedder"] = SentenceTransformer(EMBED_MODEL)
    return _cache["embedder"]


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length embeddings, so cosine similarity is a plain dot product."""
    return embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def chroma_client():
    import chromadb
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build_index() -> dict:
    """Chunk the corpus, embed it, check the vectors and write a fresh cosine collection to chroma_store/."""
    docs = load_corpus()
    chunks = make_chunks(docs)
    vectors = embed([c["indexed"] for c in chunks])
    dimension = embedder().get_embedding_dimension()
    assert vectors.shape == (len(chunks), dimension), "every chunk needs one vector of the model's dimension"
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6), "embeddings must be unit length"

    client = chroma_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    collection.add(ids=[c["chunk_id"] for c in chunks], embeddings=vectors.tolist(),
                   documents=[c["indexed"] for c in chunks],
                   metadatas=[{"doc_id": c["doc_id"], "category": c["category"]} for c in chunks])
    _cache.pop("collection", None)
    return {"docs": docs, "chunks": chunks, "dimension": dimension, "collection": collection}


def collection():
    """The persisted collection; run scripts/partD_build_index.py first if it does not exist."""
    if "collection" not in _cache:
        _cache["collection"] = chroma_client().get_collection(COLLECTION_NAME)
    return _cache["collection"]


# ------------------------------------------------------------ the four retrievers

def dense_search(query: str, n: int = TOP_N, where: dict | None = None) -> list[tuple[str, float]]:
    """Cosine similarity from Chroma: similarity = 1 - distance."""
    result = collection().query(query_embeddings=embed([query]).tolist(), n_results=n, where=where)
    return [(meta["doc_id"], 1 - dist) for meta, dist in zip(result["metadatas"][0], result["distances"][0])]


def tokenize(text: str) -> list[str]:
    """Lower-case letters-and-digits tokens with stopwords removed; ZPOL-GC-04 becomes zpol, gc, 04."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def bm25_index():
    """BM25 (term frequency, inverse document frequency, length normalisation) over the indexed strings."""
    if "bm25" not in _cache:
        chunks = make_chunks(load_corpus())
        _cache["bm25"] = (BM25Okapi([tokenize(c["indexed"]) for c in chunks]), [c["doc_id"] for c in chunks])
    return _cache["bm25"]


def bm25_search(query: str, n: int = TOP_N) -> list[tuple[str, float]]:
    """Top documents by BM25 score; only positive scores count as candidates. Ties go to the smaller doc_id."""
    bm25, doc_ids = bm25_index()
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(((d, float(s)) for d, s in zip(doc_ids, scores) if s > 0), key=lambda x: (-x[1], x[0]))
    return ranked[:n]


def hybrid_search(query: str, n: int = TOP_N) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion of the dense and BM25 top 10: score = sum over lists of 1 / (60 + rank), rank from 1."""
    fused = {}
    for results in (dense_search(query, TOP_N), bm25_search(query, TOP_N)):
        for rank, (doc_id, _) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:n]


def reranker():
    if "reranker" not in _cache:
        from sentence_transformers import CrossEncoder
        _cache["reranker"] = CrossEncoder(RERANK_MODEL)
    return _cache["reranker"]


def rerank_search(query: str, n: int = TOP_N) -> list[tuple[str, float]]:
    """The hybrid top 10, re-scored by a cross-encoder that reads the question and each policy together."""
    candidates = [doc_id for doc_id, _ in hybrid_search(query, TOP_N)]
    text = {c["doc_id"]: c["indexed"] for c in make_chunks(load_corpus())}
    scores = reranker().predict([(query, text[d]) for d in candidates])
    return sorted(zip(candidates, map(float, scores)), key=lambda x: (-x[1], x[0]))[:n]


RETRIEVERS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": rerank_search}

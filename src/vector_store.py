"""Session-isolated persistent ChromaDB indexing and retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.chunking import chunk_pages
from src.config import settings
from src.embeddings import get_embedding_model
from src.pdf_processor import extract_pdf_pages


class BM25Scorer:
    """In-memory BM25 ranker for session chunks."""

    def __init__(self, corpus: Sequence[str]) -> None:
        self.corpus_size = len(corpus)
        self.avgdl = (
            sum(len(d.split()) for d in corpus) / max(1, self.corpus_size)
        )
        self.nd: dict[str, int] = {}
        for doc in corpus:
            words = set(re.findall(r"[a-z0-9]+", doc.lower()))
            for w in words:
                self.nd[w] = self.nd.get(w, 0) + 1
        self.idf = {
            w: math.log(
                (self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0
            )
            for w, freq in self.nd.items()
        }

    def score(self, query: str, doc: str) -> float:
        words = re.findall(r"[a-z0-9]+", query.lower())
        doc_words = re.findall(r"[a-z0-9]+", doc.lower())
        doc_len = len(doc_words)
        freqs: dict[str, int] = {}
        for w in doc_words:
            freqs[w] = freqs.get(w, 0) + 1
        s = 0.0
        for w in words:
            if w not in freqs:
                continue
            tf = freqs[w]
            idf = self.idf.get(w, 0.0)
            s += idf * (tf * 2.2) / (
                tf + 1.2 * (0.25 + 0.75 * doc_len / max(1.0, self.avgdl))
            )
        return s


class VectorStoreError(RuntimeError):
    """Raised when indexing or retrieval cannot be completed."""


def _session_directory(root: Path, session_id: str) -> Path:
    if not session_id.strip():
        raise ValueError("session_id must not be empty.")
    session_key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return root / session_key


def _file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SessionVectorStore:
    """Persistent vector index scoped to one application session."""

    collection_name = "newspaper_document"

    def __init__(
        self,
        session_id: str,
        persist_dir: Path = settings.chroma_persist_dir,
        embed_model: BaseEmbedding | None = None,
        embedding_model_name: str = settings.embedding_model_name,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        top_k: int = settings.retrieval_top_k,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        self._session_dir = _session_directory(Path(persist_dir), session_id)
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._session_dir))
        self._collection = self._client.get_or_create_collection(
            self.collection_name
        )
        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)
        self._embed_model = embed_model
        self._embedding_model_name = embedding_model_name
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._top_k = top_k

    def _get_embed_model(self) -> BaseEmbedding:
        if self._embed_model is None:
            self._embed_model = get_embedding_model(self._embedding_model_name)
        return self._embed_model

    def index_pdf(self, pdf_path: str | Path) -> bool:
        """Index a PDF, returning False when it is already indexed unchanged."""
        path = Path(pdf_path)
        pages = extract_pdf_pages(path)
        fingerprint = _file_fingerprint(path)
        nodes = [
            node
            for page in pages
            for node in chunk_pages(
                [page],
                chunk_size=self._chunk_size,
                chunk_overlap=self._chunk_overlap,
                source_name=path.name,
            )
        ]
        if not nodes:
            raise VectorStoreError("The PDF produced no indexable text chunks.")
        for node in nodes:
            node.metadata["document_fingerprint"] = fingerprint

        current_ids = self._collection.get()["ids"]
        if current_ids:
            matching_ids = self._collection.get(
                where={"document_fingerprint": fingerprint}
            )["ids"]
            if len(matching_ids) == len(nodes) and len(current_ids) == len(nodes):
                return False
            self._collection.delete(ids=current_ids)

        try:
            storage_context = StorageContext.from_defaults(
                vector_store=self._vector_store
            )
            VectorStoreIndex(
                nodes,
                storage_context=storage_context,
                embed_model=self._get_embed_model(),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self.reset()
            raise VectorStoreError("The PDF could not be indexed in ChromaDB.") from exc
        return True

    def retrieve(
        self, query: str, top_k: int | None = None
    ) -> list[NodeWithScore]:
        """Retrieve relevant chunks using hybrid semantic and lexical search."""
        result_limit = self._top_k if top_k is None else top_k
        if result_limit <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not query.strip() or self._collection.count() == 0:
            return []

        try:
            index = VectorStoreIndex.from_vector_store(
                vector_store=self._vector_store,
                embed_model=self._get_embed_model(),
            )
            dense_limit = min(
                self._collection.count(), max(result_limit * 3, 16)
            )
            dense_retriever = index.as_retriever(similarity_top_k=dense_limit)
            dense_results = dense_retriever.retrieve(query)

            all_records = self._collection.get(
                include=["documents", "metadatas"]
            )
            all_ids = all_records.get("ids", [])
            all_docs = all_records.get("documents", [])
            all_metas = all_records.get("metadatas", [])

            if not all_ids or not all_docs:
                return dense_results[:result_limit]

            # Lexical BM25 ranking
            scorer = BM25Scorer(all_docs)
            bm25_scores = [
                (scorer.score(query, doc), idx)
                for idx, doc in enumerate(all_docs)
            ]
            bm25_scores.sort(key=lambda x: x[0], reverse=True)
            bm25_top_ids = [
                all_ids[idx]
                for score, idx in bm25_scores[:dense_limit]
                if score > 0
            ]

            # Reciprocal Rank Fusion (RRF)
            dense_node_map = {res.node.node_id: res for res in dense_results}
            rrf_scores: dict[str, float] = {}
            for rank, res in enumerate(dense_results):
                node_id = res.node.node_id
                rrf_scores[node_id] = rrf_scores.get(node_id, 0.0) + 1.0 / (
                    60.0 + rank
                )
            for rank, node_id in enumerate(bm25_top_ids):
                rrf_scores[node_id] = rrf_scores.get(node_id, 0.0) + 1.0 / (
                    60.0 + rank
                )

            sorted_node_ids = sorted(
                rrf_scores.keys(),
                key=lambda nid: rrf_scores[nid],
                reverse=True,
            )
            selected_ids = sorted_node_ids[:result_limit]

            # Multi-page article continuity: check if page p+1 continues the topic
            selected_indices = [
                all_ids.index(nid) for nid in selected_ids if nid in all_ids
            ]
            selected_pages = {
                int(all_metas[idx].get("page_number", 0))
                for idx in selected_indices
                if all_metas[idx].get("page_number")
            }
            max_page = max(
                (
                    int(m.get("page_number", 0))
                    for m in all_metas
                    if m.get("page_number")
                ),
                default=1,
            )
            for p in list(selected_pages):
                next_p = p + 1
                if next_p not in selected_pages and next_p <= max_page:
                    next_p_indices = [
                        idx
                        for idx, m in enumerate(all_metas)
                        if int(m.get("page_number", 0)) == next_p
                    ]
                    for npi in next_p_indices:
                        if (
                            scorer.score(query, all_docs[npi]) > 2.0
                            and all_ids[npi] not in selected_ids
                        ):
                            selected_ids.append(all_ids[npi])
                            selected_pages.add(next_p)
                            break

            results: list[NodeWithScore] = []
            for node_id in selected_ids[: result_limit + 2]:
                if node_id in dense_node_map:
                    item = dense_node_map[node_id]
                    results.append(
                        NodeWithScore(
                            node=item.node,
                            score=rrf_scores.get(node_id, item.score or 0.5),
                        )
                    )
                elif node_id in all_ids:
                    idx = all_ids.index(node_id)
                    results.append(
                        NodeWithScore(
                            node=TextNode(
                                text=all_docs[idx],
                                metadata=all_metas[idx],
                                id_=node_id,
                            ),
                            score=rrf_scores.get(node_id, 0.5),
                        )
                    )
            return results or dense_results[:result_limit]
        except (OSError, RuntimeError, ValueError) as exc:
            raise VectorStoreError("ChromaDB retrieval failed.") from exc

    def reset(self) -> None:
        """Delete this session's collection and recreate an empty one."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            self.collection_name
        )
        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)

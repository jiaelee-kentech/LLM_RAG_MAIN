"""
retrieval.py

Performs dense (FAISS) and sparse (Elasticsearch) retrieval.
"""

import faiss
import numpy as np
import torch
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from src.config.settings import Settings
from src.config.model_paths import ModelPaths


class Retriever:
    def __init__(
        self, faiss_index_path="faiss.index", es_index=None, use_elasticsearch=False
    ):
        """
        faiss_index_path: Path to a pre-built FAISS index file
        es_index: Elasticsearch index name to query. If None, uses Settings.
        use_elasticsearch: Whether to enable Elasticsearch (default: False)
        """
        # Set device for GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Retriever] Using device: {self.device}")

        # Sentence-BERT for embedding with GPU support
        self.sbert_model = SentenceTransformer(
            ModelPaths.SBERT_MODEL_PATH, device=self.device
        )

        # FAISS
        self.faiss_index_path = faiss_index_path
        self.faiss_index = self._load_faiss_index(self.faiss_index_path)

        # Elasticsearch (optional)
        self.use_elasticsearch = use_elasticsearch
        self.es = None
        self.es_available = False
        self.es_warning_shown = False

        if self.use_elasticsearch:
            try:
                self.es = Elasticsearch(Settings.ES_HOST)
                self.es_index = es_index if es_index else Settings.ES_INDEX
                if self.es.ping():
                    self.es_available = True
                    print("[Retriever] Elasticsearch connected successfully.")
                else:
                    print(
                        "[Retriever] Warning: Elasticsearch not available. Using FAISS only."
                    )
            except Exception as e:
                print(
                    f"[Retriever] Warning: Could not connect to Elasticsearch: {e}. Using FAISS only."
                )

    def _load_faiss_index(self, index_path: str):
        try:
            index = faiss.read_index(index_path)
            print(f"[Retriever] FAISS index loaded successfully from {index_path}")
            return index
        except Exception as e:
            print(
                f"[Retriever] Warning: Could not load FAISS index from {index_path}. Error: {e}"
            )
            return None

    def dense_search(self, query: str, top_k: int = 5) -> list:
        """
        Dense retrieval using FAISS approximate nearest neighbor search.
        Returns list of (doc_id, score).
        """
        if not self.faiss_index:
            return []

        query_emb = self.sbert_model.encode([query]).astype("float32")

        # L2 normalize for cosine similarity (required for IndexFlatIP)
        faiss.normalize_L2(query_emb)

        distances, indices = self.faiss_index.search(query_emb, top_k)

        results = []
        for i in range(len(indices[0])):
            doc_id = indices[0][i]
            score = distances[0][
                i
            ]  # For IndexFlatIP, this is already the cosine similarity
            results.append((doc_id, float(score)))

        return results

    def sparse_search(self, query: str, top_k: int = 5) -> list:
        """
        Sparse retrieval using Elasticsearch BM25.
        Returns list of (doc_id, score).
        """
        if not self.use_elasticsearch or not self.es_available:
            if not self.es_warning_shown and self.use_elasticsearch:
                print(
                    "[Retriever] Elasticsearch not available, skipping sparse search."
                )
                self.es_warning_shown = True
            return []

        try:
            resp = self.es.search(
                index=self.es_index,
                body={"query": {"match": {"text": query}}, "size": top_k},
            )
            hits = resp["hits"]["hits"]
            results = []
            for h in hits:
                doc_id = int(h["_id"])  # assuming _id is an integer
                score = float(h["_score"])
                results.append((doc_id, score))
            return results
        except Exception as e:
            if not self.es_warning_shown:
                print(f"[Retriever] Elasticsearch search failed: {e}")
                self.es_warning_shown = True
            return []

    def retrieve(
        self, query: str, top_k: int = 5, use_dense=True, use_sparse=None
    ) -> list:
        """
        Simple interface for retrieving documents for a single query.
        Returns list of dictionaries with doc_id and score.

        Args:
            query: Search query
            top_k: Number of results to return
            use_dense: Whether to use FAISS dense search (default: True)
            use_sparse: Whether to use Elasticsearch sparse search (default: None, uses self.use_elasticsearch)
        """
        if use_sparse is None:
            use_sparse = self.use_elasticsearch and self.es_available

        combined = []

        if use_dense:
            dense_results = self.dense_search(query, top_k)
            for doc_id, score in dense_results:
                combined.append({"doc_id": doc_id, "score": score, "source": "dense"})

        if use_sparse:
            sparse_results = self.sparse_search(query, top_k)
            for doc_id, score in sparse_results:
                combined.append({"doc_id": doc_id, "score": score, "source": "sparse"})

        # Sort by score (descending) and return top_k
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]

    def run(
        self, queries: list, top_k: int = 5, use_dense=True, use_sparse=None
    ) -> dict:
        """
        Given a list of queries, runs dense and/or sparse retrieval for each.
        Returns a dictionary: { query_string: [(doc_id, score), ...], ... }
        """
        if use_sparse is None:
            use_sparse = self.use_elasticsearch and self.es_available

        final_results = {}

        for q in queries:
            combined = []
            if use_dense:
                combined += self.dense_search(q, top_k)
            if use_sparse:
                combined += self.sparse_search(q, top_k)

            # (Optional) You can unify or re-sort these combined results
            # For now, let's just store them as a list
            final_results[q] = combined

        return final_results

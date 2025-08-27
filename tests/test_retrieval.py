# tests/test_retrieval.py

import pytest
from unittest.mock import patch

from src.modules.retrieval import Retriever

@pytest.mark.parametrize("use_dense,use_sparse", [
    (True, False),
    (False, True),
    (True, True),
])
def test_retrieval_combinations(use_dense, use_sparse):
    """
    Tests that retrieval doesn't crash with various combinations.
    (Dense-only, Sparse-only, or Both).
    """
    retriever = Retriever(faiss_index_path="data/faiss_indexes/squad_index.faiss", es_index="squad_index")
    queries = ["What is AI?", "Who discovered relativity?"]
    results = retriever.run(queries, top_k=3, use_dense=use_dense, use_sparse=use_sparse)

    assert isinstance(results, dict), "Expected a dict with queries as keys"
    for q in queries:
        assert q in results, "Missing results for query"
        # Even if no results were found, ensure we have a list
        assert isinstance(results[q], list)

@patch("elasticsearch.Elasticsearch.search")
def test_mocked_es_search(mock_es):
    """
    Example of mocking ES to ensure we don't rely on a real instance.
    """
    mock_es.return_value = {
        "hits": {
            "hits": [
                {"_id": "1", "_score": 10.0},
                {"_id": "2", "_score": 8.5},
            ]
        }
    }

    retriever = Retriever(faiss_index_path=None, es_index="test_index")
    queries = ["Sample query"]
    results = retriever.run(queries, top_k=2, use_dense=False, use_sparse=True)
    
    # Check we got a list of doc IDs
    assert len(results["Sample query"]) == 2
    assert results["Sample query"][0][0] == 1  # doc_id
    assert results["Sample query"][0][1] == 10.0  # score

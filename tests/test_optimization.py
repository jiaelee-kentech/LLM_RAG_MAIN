# tests/test_optimization.py

import pytest
from unittest.mock import patch

from src.modules.optimization import Optimizer

def test_optimizer_cache():
    optimizer = Optimizer()
    query = "Test query"
    answer = "Test answer"

    # Cache
    optimizer.cache_result(query, answer)
    # Retrieve
    cached = optimizer.get_cached_result(query)
    assert cached == answer, "Cached answer not retrieved correctly"

@patch("sentence_transformers.SentenceTransformer.encode")
def test_prune_documents(mock_encode, data_loader):
    """
    We'll mock the encoder to produce a stable similarity result.
    """
    # Suppose encode always returns a vector [1,1,1], so similarity is always 1
    mock_encode.return_value = [[1,1,1]]
    
    optimizer = Optimizer()
    doc_ids = [0,1,2]
    query = "Test query"

    pruned = optimizer.prune_documents(query, doc_ids, data_loader)
    # If similarity is always 1, no doc is pruned.
    assert pruned == doc_ids, "All docs should remain if similarity is maximum"

def test_adaptive_top_k():
    optimizer = Optimizer()
    # Suppose current_score < 0.3 -> top_k doubled
    new_top_k = optimizer.adaptive_top_k(current_score=0.2, default_top_k=5)
    assert new_top_k == 10

    # Suppose current_score >= 0.3 -> top_k remains
    new_top_k = optimizer.adaptive_top_k(current_score=0.5, default_top_k=5)
    assert new_top_k == 5

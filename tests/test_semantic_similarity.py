# tests/test_semantic_similarity.py

import pytest
from src.modules.semantic_similarity import SemanticSimilarityFilter

def test_filter_by_query(data_loader):
    """
    data_loader is provided by conftest. 
    It might contain a few test docs with IDs 0,1,2,... 
    """
    sim_filter = SemanticSimilarityFilter(data_loader=data_loader, threshold=0.5)

    # Suppose doc_ids [0,1,2] exist
    doc_ids = [0, 1, 2]
    query = "Testing semantic filtering"

    filtered = sim_filter.filter_by_query(doc_ids, query)
    # We can't predict exact results unless we know the doc content,
    # but we can at least check that it doesn't crash and returns a list.
    assert isinstance(filtered, list), "Should return a list of doc IDs"

# tests/test_rerank.py

import pytest
from unittest.mock import patch
from src.modules.rerank import Reranker

def test_rerank_basic(data_loader):
    reranker = Reranker(data_loader=data_loader, top_k=2)
    query = "Sample question"
    # Suppose doc IDs [0,1,2] exist with some text in data_loader
    doc_ids = [0,1,2]

    # Running rerank could be slow if loading T5. Usually we'd mock it in real tests.
    ranked = reranker.rerank(query, doc_ids)
    # Check we only got top_k docs
    assert len(ranked) == 2, "Reranker didn't limit docs to top_k"

@patch("transformers.T5ForConditionalGeneration.generate")
def test_mocked_rerank(mock_generate, data_loader):
    """
    Mocks T5 generation to avoid heavy model calls. 
    We'll pretend T5 always outputs 'true'.
    """
    # Setup mock
    mock_generate.return_value = [[1,2,3]]  # some dummy token IDs

    reranker = Reranker(data_loader=data_loader, top_k=2)
    doc_ids = [0,1,2]
    query = "Mock question"

    result = reranker.rerank(query, doc_ids)
    # Since we say T5 is 'true' for everything, they might all have the same score
    assert len(result) == 2

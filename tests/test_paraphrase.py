# tests/test_paraphrase.py

import pytest
from unittest.mock import patch, MagicMock

from src.modules.paraphrase import Paraphraser

@pytest.mark.parametrize("query", [
    "What is the capital of France?",
    "Explain quantum computing in simple terms."
])
def test_paraphrase_generation(query):
    """
    Basic test to ensure paraphraser doesn't crash and returns some results.
    """
    paraphraser = Paraphraser(num_paraphrases=3, duplication_threshold=0.8)
    results = paraphraser.run(query)
    assert len(results) > 0, "Paraphraser returned no results"

@patch("src.modules.paraphrase.OpenAI")
def test_mocked_paraphrase(mock_openai_class):
    """
    Mocks OpenAI calls to ensure consistent, fast testing.
    """
    # Setup mock
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client
    
    # Mock the response
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content="Paraphrase 1\nParaphrase 2\nParaphrase 3"))
        ]
    mock_client.chat.completions.create.return_value = mock_response

    paraphraser = Paraphraser(num_paraphrases=3, duplication_threshold=0.8)
    query = "Mock test query"
    results = paraphraser.run(query)
    
    # We expect 3 lines, minus any duplicates
    assert len(results) == 3, "Should have exactly 3 unique paraphrases after mock"
    assert "Paraphrase 1" in results

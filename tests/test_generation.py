# tests/test_generation.py

import pytest
from unittest.mock import patch
from src.modules.generation import RAGGenerator

@patch("openai.ChatCompletion.create")
def test_generation(mock_openai):
    mock_openai.return_value = type("obj", (object,), {
        "choices": [
            type("obj2", (object,), {
                "message": {"content": "This is a mocked answer."}
            })
        ]
    })

    generator = RAGGenerator()
    query = "What is the meaning of life?"
    doc_texts = ["Document 1 content", "Document 2 content"]
    answer = generator.generate_answer(query, doc_texts)

    assert "mocked answer" in answer.lower(), "Expected the mock answer to appear"

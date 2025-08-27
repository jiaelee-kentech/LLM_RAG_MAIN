# tests/test_evaluation.py

import pytest
from unittest.mock import patch

from src.modules.evaluation import Evaluator

@patch("datasets.load_dataset")
def test_evaluator_basic(mock_load_dataset):
    """
    Mocks load_dataset to ensure the evaluator doesn't depend on external network calls.
    """
    # Create a fake dataset
    fake_data = [
        {
            "question": "What is Python?",
            "answers": {"text": ["A programming language"]}
        },
        {
            "question": "Capital of France?",
            "answers": {"text": ["Paris"]}
        }
    ]
    mock_load_dataset.return_value = fake_data

    evaluator = Evaluator(dataset_name="fake_dataset", split="validation")

    # Define a dummy pipeline that always returns "Paris"
    def dummy_pipeline(q):
        return "Paris"

    scores = evaluator.evaluate(rag_pipeline=dummy_pipeline, max_samples=2, metrics=["EM", "F1"])
    # One question has gold answer "A programming language", we return "Paris" => EM=0, F1=0
    # The other question "Capital of France?" => "Paris" => EM=1, F1=1
    # So overall EM=0.5, F1=0.5
    assert 0.49 < scores["EM"] < 0.51
    assert 0.49 < scores["F1"] < 0.51

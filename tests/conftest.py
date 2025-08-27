# tests/conftest.py
import pytest
import os
from unittest.mock import patch

from src.modules.data_loader import DataLoader
from src.config.settings import Settings

@pytest.fixture(scope="session")
def data_loader():
    """
    A session-scoped fixture to provide a DataLoader
    with a minimal test document set.
    """
    loader = DataLoader(data_dir="src/data")
    # Assume you have a small test file for docs: "test_documents.json"
    # that you specifically created for testing
    test_file_path = "test_documents.json"

    # If we have a minimal doc set for testing, load it
    if os.path.exists(os.path.join("src/data", test_file_path)):
        loader.load_documents(test_file_path)
    else:
        # fallback or create docs in memory, if necessary
        pass

    return loader

@pytest.fixture
def mock_openai():
    """
    Example fixture to mock OpenAI API calls to avoid hitting real endpoints.
    This can be used in test files with `@patch("openai.ChatCompletion.create")`.
    """
    # No direct implementation here, but demonstrates you can
    # set up a context manager or patch calls globally.
    pass

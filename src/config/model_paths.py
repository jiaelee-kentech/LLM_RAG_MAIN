"""
model_paths.py

Maintains references to the model names or paths required in various RAG modules.
This includes Sentence-BERT for embeddings, T5 or ColBERT for reranking, and
any generation models like GPT or FiD-based architectures.

Usage:
    from src.config.model_paths import ModelPaths
    print(ModelPaths.SBERT_MODEL_PATH)
"""


class ModelPaths:
    # Sentence-BERT (Dense Retrieval / Similarity)
    SBERT_MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"

    # T5-based Reranker
    T5_RERANKER_PATH = "castorini/monot5-base-msmarco"

    # (Optional) FiD-based model or other specialized models
    FID_MODEL_PATH = "facebook/dpr-question_encoder-single-nq-base"
    # Example only; use your actual FiD or DPR model

    # Additional Models
    # e.g. local paths, custom Hugging Face repos, or OpenAI model identifiers.
    # GPT_MODEL_NAME = "gpt-4"  # For OpenAI ChatCompletion usage

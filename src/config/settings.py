"""
settings.py

This file contains environment-specific configurations for the RAG project.
For instance, API keys, service hosts (Elasticsearch, Redis), or other
global parameters can be defined here.

Usage:
    from src.config.settings import Settings
    print(Settings.OPENAI_API_KEY)
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings:
    # OpenAI API Key
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # Google Gemini API Key
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    
    # Anthropic Claude API Key
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    
    # HuggingFace API Token (for Llama models)
    HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

    # Elasticsearch
    ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
    ES_INDEX = os.getenv("ES_INDEX", "documents")

    # Redis
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

    # Other Potential Settings
    # e.g. whether to run in debug mode, authentication tokens, etc.
    DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")
    
    # Default LLM models for each provider
    DEFAULT_MODELS = {
        "openai": "gpt-4",
        "openai_turbo": "gpt-3.5-turbo", 
        "gemini": "gemini-pro",
        "gemini_flash": "gemini-1.5-flash",
        "claude": "claude-3-opus-20240229",
        "llama": "meta-llama/Llama-3-70b-chat-hf",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2"
    }

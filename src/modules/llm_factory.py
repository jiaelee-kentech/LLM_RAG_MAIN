"""
llm_factory.py

Factory pattern for managing multiple LLM providers.
Supports OpenAI, Google Gemini, Anthropic Claude, and HuggingFace models.
"""

from typing import Dict, List, Optional, Any
import os
import json
from abc import ABC, abstractmethod

# Import necessary libraries (install as needed)
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

from src.config.settings import Settings


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def generate_paraphrases(self, query: str, num_paraphrases: int = 3) -> List[str]:
        """Generate paraphrases of the query."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT models provider."""
    
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        if OpenAI is None:
            raise ImportError("OpenAI library not installed. Run: pip install openai")
        
        self.model = model
        self.client = OpenAI(api_key=api_key or Settings.OPENAI_API_KEY)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate text using OpenAI models."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"OpenAI generation error: {e}")
            return ""
    
    def generate_paraphrases(self, query: str, num_paraphrases: int = 3) -> List[str]:
        """Generate paraphrases using OpenAI."""
        prompt = f"""Generate {num_paraphrases} different paraphrases of the following question.
                Each paraphrase should be a different way of asking the same thing.
                Return ONLY the paraphrases, one per line, without numbering or bullets.

                Original question: {query}

                Paraphrases:"""
        
        try:
            response = self.generate(prompt, temperature=0.8, max_tokens=200)
            
            # Debug output
            if os.getenv("DEBUG_PARAPHRASE", "").lower() == "true":
                print(f"[DEBUG] Prompt: {prompt}")
                print(f"[DEBUG] Response: {response}")
            
            # Parse response
            paraphrases = []
            for line in response.split('\n'):
                line = line.strip()
                # Skip empty lines and the original query
                if line and line.lower() != query.lower():
                    # Remove common prefixes
                    for prefix in ['1.', '2.', '3.', '4.', '5.', '-', '•', '*']:
                        if line.startswith(prefix):
                            line = line[len(prefix):].strip()
                            break
                    if line and line not in paraphrases:
                        paraphrases.append(line)
            
            # If we don't have enough paraphrases, add the original
            if not paraphrases:
                paraphrases = [query]
            
            return paraphrases[:num_paraphrases]
            
        except Exception as e:
            print(f"OpenAI paraphrase generation error: {e}")
            return [query]  # Return original query as fallback


class GeminiProvider(LLMProvider):
    """Google Gemini models provider."""
    
    def __init__(self, model: str = "gemini-pro", api_key: Optional[str] = None):
        if genai is None:
            raise ImportError("Google GenerativeAI library not installed. Run: pip install google-generativeai")
        
        self.model_name = model
        genai.configure(api_key=api_key or Settings.GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(model)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate text using Gemini models."""
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text.strip()
        except Exception as e:
            print(f"Gemini generation error: {e}")
            return ""
    
    def generate_paraphrases(self, query: str, num_paraphrases: int = 3) -> List[str]:
        """Generate paraphrases using Gemini."""
        prompt = f"""Generate {num_paraphrases} different paraphrases of the following question. 
Return each paraphrase on a new line without numbering:

Question: {query}

Paraphrases:"""
        response = self.generate(prompt, temperature=0.8)
        return [line.strip() for line in response.split('\n') if line.strip()][:num_paraphrases]


class ClaudeProvider(LLMProvider):
    """Anthropic Claude models provider."""
    
    def __init__(self, model: str = "claude-3-haiku-20240307", api_key: Optional[str] = None):
        if anthropic is None:
            raise ImportError("Anthropic library not installed. Run: pip install anthropic")
        
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key or Settings.ANTHROPIC_API_KEY)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate text using Claude models."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text.strip()
        except Exception as e:
            print(f"Claude generation error: {e}")
            return ""
    
    def generate_paraphrases(self, query: str, num_paraphrases: int = 3) -> List[str]:
        """Generate paraphrases using Claude."""
        prompt = f"""Generate {num_paraphrases} different paraphrases of the following question. 
Return ONLY the paraphrases, each on a new line, without numbering or any other text:

Question: {query}"""
        response = self.generate(prompt, temperature=0.8)
        paraphrases = [line.strip() for line in response.split('\n') if line.strip()]
        # Include original if not enough paraphrases
        if len(paraphrases) < num_paraphrases and query not in paraphrases:
            paraphrases.insert(0, query)
        return paraphrases[:num_paraphrases]


class HuggingFaceProvider(LLMProvider):
    """HuggingFace models provider (Llama, Mistral, etc.)."""
    
    def __init__(self, model: str = "meta-llama/Llama-3-8b-chat-hf", use_api: bool = True):
        self.model_name = model
        self.use_api = use_api
        
        if use_api:
            # Use HuggingFace Inference API
            import requests
            self.api_url = f"https://api-inference.huggingface.co/models/{model}"
            self.headers = {"Authorization": f"Bearer {Settings.HUGGINGFACE_API_TOKEN}"}
        else:
            # Use local transformers
            if pipeline is None:
                raise ImportError("Transformers library not installed. Run: pip install transformers")
            self.pipeline = pipeline("text-generation", model=model)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate text using HuggingFace models."""
        if self.use_api:
            try:
                import requests
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "temperature": temperature,
                        "max_new_tokens": max_tokens,
                        "do_sample": True,
                        "top_p": 0.9
                    }
                }
                response = requests.post(self.api_url, headers=self.headers, json=payload)
                return response.json()[0]["generated_text"][len(prompt):].strip()
            except Exception as e:
                print(f"HuggingFace API error: {e}")
                return ""
        else:
            # Local generation
            result = self.pipeline(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9
            )
            return result[0]["generated_text"][len(prompt):].strip()
    
    def generate_paraphrases(self, query: str, num_paraphrases: int = 3) -> List[str]:
        """Generate paraphrases using HuggingFace models."""
        prompt = f"""[INST] Generate {num_paraphrases} different ways to ask this question:
"{query}"

List the paraphrases: [/INST]"""
        response = self.generate(prompt, temperature=0.8)
        # Parse response
        lines = response.split('\n')
        paraphrases = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith('[') and len(paraphrases) < num_paraphrases:
                # Clean up common prefixes
                for prefix in ['1.', '2.', '3.', '-', '*', '•']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                        break
                if line:
                    paraphrases.append(line)
        return paraphrases[:num_paraphrases]


class LLMFactory:
    """Factory class for creating LLM providers."""
    
    _providers = {
        "openai": OpenAIProvider,
        "gemini": GeminiProvider,
        "claude": ClaudeProvider,
        "huggingface": HuggingFaceProvider,
    }
    
    @classmethod
    def create_provider(cls, provider_type: str, model: Optional[str] = None, **kwargs) -> LLMProvider:
        """
        Create an LLM provider instance.
        
        Args:
            provider_type: Type of provider ('openai', 'gemini', 'claude', 'huggingface')
            model: Specific model name (optional, uses default if not provided)
            **kwargs: Additional arguments for the provider
        
        Returns:
            LLMProvider instance
        """
        provider_type = provider_type.lower()
        
        if provider_type not in cls._providers:
            raise ValueError(f"Unknown provider type: {provider_type}. Available: {list(cls._providers.keys())}")
        
        # Get default model if not specified
        if model is None:
            if provider_type == "openai":
                model = Settings.DEFAULT_MODELS.get("openai", "gpt-4")
            elif provider_type == "gemini":
                model = Settings.DEFAULT_MODELS.get("gemini_flash", "gemini-1.5-flash")
            elif provider_type == "claude":
                model = Settings.DEFAULT_MODELS.get("claude", "claude-3-haiku-20240307")
            elif provider_type == "huggingface":
                model = Settings.DEFAULT_MODELS.get("llama", "meta-llama/Llama-3-8b-chat-hf")
        
        provider_class = cls._providers[provider_type]
        return provider_class(model=model, **kwargs)
    
    @classmethod
    def list_providers(cls) -> List[str]:
        """List available provider types."""
        return list(cls._providers.keys())
    
    @classmethod
    def list_models(cls) -> Dict[str, List[str]]:
        """List available models for each provider."""
        return {
            "openai": ["gpt-4", "gpt-3.5-turbo", "gpt-4-turbo"],
            "gemini": ["gemini-1.5-flash", "gemini-1.5-pro"],
            "claude": ["claude-3-haiku-20240307", "claude-3-sonnet-20240229", "claude-3-opus-20240229"],
            "huggingface": [
                "meta-llama/Llama-3-70b-chat-hf",
                "meta-llama/Llama-3-8b-chat-hf",
                "mistralai/Mistral-7B-Instruct-v0.2",
                "mistralai/Mixtral-8x7B-Instruct-v0.1"
            ]
        } 
"""
LLM Factory with safe imports for Linux compatibility
"""

import os
from typing import Optional, Dict, Any, Union
from abc import ABC, abstractmethod

# Safe imports with fallback
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: OpenAI not available")

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: Google Gemini not available")

try:
    import anthropic
    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False
    print("Warning: Anthropic Claude not available")


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 150) -> str:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def get_info(self) -> Dict[str, Any]:
        """Get provider information."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package not available. Install with: pip install openai")
        
        self.model_name = model_name
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        openai.api_key = api_key
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 150) -> str:
        """Generate text using OpenAI API."""
        try:
            if self.model_name.startswith("gpt-3.5") or self.model_name.startswith("gpt-4"):
                # Chat models
                response = openai.ChatCompletion.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content.strip()
            else:
                # Completion models
                response = openai.Completion.create(
                    model=self.model_name,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].text.strip()
        except Exception as e:
            print(f"Error in OpenAI generation: {e}")
            return f"Error: {str(e)}"
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "provider": "OpenAI",
            "model": self.model_name,
            "available": OPENAI_AVAILABLE
        }


class GeminiProvider(LLMProvider):
    """Google Gemini provider with safe import."""
    
    def __init__(self, model_name: str = "gemini-pro"):
        if not GEMINI_AVAILABLE:
            raise ImportError("Google Gemini not available. Install with: pip install google-generativeai")
        
        self.model_name = model_name
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 150) -> str:
        """Generate text using Gemini API."""
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens
            )
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text.strip()
        except Exception as e:
            print(f"Error in Gemini generation: {e}")
            return f"Error: {str(e)}"
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "provider": "Google Gemini",
            "model": self.model_name,
            "available": GEMINI_AVAILABLE
        }


class ClaudeProvider(LLMProvider):
    """Anthropic Claude provider."""
    
    def __init__(self, model_name: str = "claude-2"):
        if not CLAUDE_AVAILABLE:
            raise ImportError("Anthropic not available. Install with: pip install anthropic")
        
        self.model_name = model_name
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 150) -> str:
        """Generate text using Claude API."""
        try:
            response = self.client.completions.create(
                model=self.model_name,
                prompt=f"\n\nHuman: {prompt}\n\nAssistant:",
                temperature=temperature,
                max_tokens_to_sample=max_tokens
            )
            return response.completion.strip()
        except Exception as e:
            print(f"Error in Claude generation: {e}")
            return f"Error: {str(e)}"
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "provider": "Anthropic Claude",
            "model": self.model_name,
            "available": CLAUDE_AVAILABLE
        }


class FallbackProvider(LLMProvider):
    """Fallback provider when no LLM APIs are available."""
    
    def __init__(self):
        print("Warning: Using fallback provider. No LLM APIs available.")
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 150) -> str:
        """Return a dummy response."""
        return "This is a fallback response. Please configure an LLM API."
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "provider": "Fallback",
            "model": "none",
            "available": True
        }


class LLMFactory:
    """Factory for creating LLM providers with safe fallback."""
    
    @staticmethod
    def create_provider(provider_type: str = "openai", 
                       model_name: Optional[str] = None) -> LLMProvider:
        """
        Create an LLM provider instance with safe fallback.
        
        Args:
            provider_type: Type of provider ('openai', 'gemini', 'claude')
            model_name: Specific model name to use
            
        Returns:
            LLMProvider instance
        """
        provider_type = provider_type.lower()
        
        # Try to create requested provider
        try:
            if provider_type == "openai" and OPENAI_AVAILABLE:
                model = model_name or "gpt-3.5-turbo"
                return OpenAIProvider(model)
            
            elif provider_type == "gemini" and GEMINI_AVAILABLE:
                model = model_name or "gemini-pro"
                return GeminiProvider(model)
            
            elif provider_type == "claude" and CLAUDE_AVAILABLE:
                model = model_name or "claude-2"
                return ClaudeProvider(model)
            
            else:
                # Try fallback providers
                print(f"Provider '{provider_type}' not available. Trying alternatives...")
                
                # Try OpenAI first
                if OPENAI_AVAILABLE:
                    print("Using OpenAI as fallback")
                    return OpenAIProvider("gpt-3.5-turbo")
                
                # Try Gemini
                elif GEMINI_AVAILABLE:
                    print("Using Gemini as fallback")
                    return GeminiProvider("gemini-pro")
                
                # Try Claude
                elif CLAUDE_AVAILABLE:
                    print("Using Claude as fallback")
                    return ClaudeProvider("claude-2")
                
                # Use fallback
                else:
                    print("No LLM APIs available. Using fallback provider.")
                    return FallbackProvider()
                    
        except Exception as e:
            print(f"Error creating {provider_type} provider: {e}")
            print("Using fallback provider.")
            return FallbackProvider()
    
    @staticmethod
    def get_available_providers() -> Dict[str, bool]:
        """Get information about available providers."""
        return {
            "openai": OPENAI_AVAILABLE,
            "gemini": GEMINI_AVAILABLE,
            "claude": CLAUDE_AVAILABLE
        }


# For backward compatibility
def create_llm_provider(provider_type: str = "openai", 
                       model_name: Optional[str] = None) -> LLMProvider:
    """Backward compatible function."""
    return LLMFactory.create_provider(provider_type, model_name)
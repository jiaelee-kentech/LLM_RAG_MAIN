"""
Vanilla RAG System: Baseline implementation for comparison

This is a simple RAG system with:
- Single query retrieval
- Basic reranking
- Single generation
"""

import time
from typing import List, Dict, Any, Optional

from src.modules.llm_factory import LLMFactory
from src.modules.retrieval import Retriever
from src.modules.simple_rerank import SimpleReranker
from src.modules.data_loader import DataLoader


class VanillaRAGSystem:
    """
    Basic RAG system for baseline comparison.
    """
    
    def __init__(self,
                 retriever: Retriever,
                 reranker: SimpleReranker,
                 data_loader: DataLoader,
                 llm_provider: str = "openai",
                 llm_model: Optional[str] = None,
                 retrieval_top_k: int = 10,
                 rerank_top_k: int = 5):
        """
        Initialize vanilla RAG system.
        
        Args:
            retriever: Document retriever
            reranker: Document reranker
            data_loader: Data loader for document access
            llm_provider: LLM provider
            llm_model: Specific model name
            retrieval_top_k: Number of documents to retrieve
            rerank_top_k: Number of documents after reranking
        """
        self.retriever = retriever
        self.reranker = reranker
        self.data_loader = data_loader
        
        # Initialize LLM
        self.llm_provider = LLMFactory.create_provider(llm_provider, llm_model)
        self.provider_type = llm_provider
        self.model_name = llm_model
        
        # Configuration
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_k = rerank_top_k
    
    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using LLM."""
        prompt = f"""Answer the following question based on the given context.
If the answer cannot be found in the context, say "I don't know".

Context: {context}

Question: {query}

Answer:"""
        
        try:
            answer = self.llm_provider.generate(prompt, temperature=0.1, max_tokens=150)
            return answer.strip()
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "Error generating answer"
    
    def run(self, query: str, return_details: bool = False) -> Any:
        """
        Execute vanilla RAG pipeline.
        
        Args:
            query: User question
            return_details: Whether to return detailed information
            
        Returns:
            Answer string if return_details=False, else (answer, details) tuple
        """
        start_time = time.time()
        details = {
            "query": query,
            "provider": self.provider_type,
            "model": self.model_name,
            "system": "Vanilla RAG"
        }
        
        # 1. Simple retrieval
        retrieved_docs = self.retriever.retrieve(query, top_k=self.retrieval_top_k)
        details['num_retrieved'] = len(retrieved_docs)
        
        if not retrieved_docs:
            answer = "No relevant documents found."
            details['latency'] = time.time() - start_time
            if return_details:
                return answer, details
            return answer
        
        # 2. Rerank documents
        doc_ids = [doc['doc_id'] for doc in retrieved_docs]
        reranked_ids = self.reranker.run(query, doc_ids)[:self.rerank_top_k]
        details['num_reranked'] = len(reranked_ids)
        
        # 3. Get document texts
        doc_texts = []
        for doc_id in reranked_ids:
            doc = self.data_loader.documents.get(str(doc_id), {})  # Convert to string!
            if 'text' in doc:
                doc_texts.append(doc['text'])
        
        if not doc_texts:
            answer = "No document texts found."
            details['latency'] = time.time() - start_time
            if return_details:
                return answer, details
            return answer
        
        # 4. Create context
        context = "\n\n".join(doc_texts[:self.rerank_top_k])
        
        # 5. Generate answer
        answer = self.generate_answer(query, context)
        
        details['latency'] = time.time() - start_time
        details['answer'] = answer
        
        if return_details:
            return answer, details
        
        return answer
    
    def __call__(self, query: str) -> str:
        """Make the pipeline callable."""
        return self.run(query)
    
    def get_config(self) -> Dict[str, Any]:
        """Get configuration."""
        return {
            "system": "Vanilla RAG",
            "provider": self.provider_type,
            "model": self.model_name,
            "retrieval_top_k": self.retrieval_top_k,
            "rerank_top_k": self.rerank_top_k
        } 
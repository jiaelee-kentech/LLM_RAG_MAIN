"""
Proposed RAG System: Advanced Multi-Strategy RAG (AMS-RAG)

This is our proposed unified RAG system that incorporates all improvements:
1. Multi-LLM support through LLM Factory
2. Answer extraction for evaluation accuracy
3. Diverse paraphrase generation with semantic diversity
4. Advanced retrieval with Reciprocal Rank Fusion (RRF)
5. Multi-generation with voting mechanism
6. Query decomposition for complex questions

Authors: [Your team name]
"""

import re
import time
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
from sentence_transformers import SentenceTransformer, util
import torch

from src.modules.llm_factory import LLMFactory, LLMProvider
from src.modules.retrieval import Retriever
from src.modules.simple_rerank import SimpleReranker
from src.config.model_paths import ModelPaths
from src.config.settings import Settings


class ProposedRAGSystem:
    """
    Unified Proposed RAG System combining all improvements.
    
    This system prioritizes accuracy over latency, achieving significant
    improvements through multiple advanced techniques.
    """
    
    def __init__(self,
                 retriever: Retriever,
                 reranker: SimpleReranker,
                 data_loader,
                 llm_provider: Optional[str] = "openai",
                 llm_model: Optional[str] = None,
                 num_paraphrases: int = 5,
                 num_generations: int = 5,
                 retrieval_top_k: int = 20,
                 rerank_top_k: int = 5,
                 diversity_threshold: float = 0.7,
                 enable_answer_extraction: bool = True,
                 enable_query_decomposition: bool = True):
        """
        Initialize the Proposed RAG System.
        
        Args:
            retriever: Document retriever instance
            reranker: Document reranker instance
            data_loader: Data loader for document access
            llm_provider: LLM provider type ('openai', 'gemini', 'claude', 'huggingface')
            llm_model: Specific model name (optional)
            num_paraphrases: Number of paraphrases to generate
            num_generations: Number of answer generations for voting
            retrieval_top_k: Number of documents to retrieve
            rerank_top_k: Number of documents after reranking
            diversity_threshold: Threshold for paraphrase diversity
            enable_answer_extraction: Whether to extract answers for evaluation
            enable_query_decomposition: Whether to decompose complex queries
        """
        self.retriever = retriever
        self.reranker = reranker
        self.data_loader = data_loader
        
        # Initialize LLM provider
        self.llm_provider = LLMFactory.create_provider(llm_provider, llm_model)
        self.provider_type = llm_provider
        self.model_name = llm_model
        
        # Initialize SBERT for semantic similarity
        self.sbert = SentenceTransformer(ModelPaths.SBERT_MODEL_PATH)
        
        # Configuration
        self.num_paraphrases = num_paraphrases
        self.num_generations = num_generations
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_k = rerank_top_k
        self.diversity_threshold = diversity_threshold
        self.enable_answer_extraction = enable_answer_extraction
        self.enable_query_decomposition = enable_query_decomposition
    
    def generate_diverse_paraphrases(self, query: str) -> List[str]:
        """Generate semantically diverse paraphrases of the query."""
        paraphrases = [query]  # Always include original
        attempts = 0
        max_attempts = self.num_paraphrases * 3
        
        while len(paraphrases) < self.num_paraphrases and attempts < max_attempts:
            prompt = f"""Generate {self.num_paraphrases} different ways to ask this question.
Make them semantically similar but syntactically different.
Use different sentence structures, word orders, and vocabulary.

Original question: {query}

Paraphrases (one per line):"""
            
            try:
                response = self.llm_provider.generate(prompt, temperature=0.8, max_tokens=300)
                candidates = [line.strip() for line in response.split('\n') if line.strip()]
                
                # Remove common prefixes
                for i, candidate in enumerate(candidates):
                    for prefix in ['1.', '2.', '3.', '4.', '5.', '-', '•', '*']:
                        if candidate.startswith(prefix):
                            candidates[i] = candidate[len(prefix):].strip()
                
                # Filter by diversity
                for candidate in candidates:
                    if candidate and self._is_diverse_enough(candidate, paraphrases):
                        paraphrases.append(candidate)
                        if len(paraphrases) >= self.num_paraphrases:
                            break
            except Exception as e:
                print(f"Error generating paraphrases: {e}")
            
            attempts += 1
        
        return paraphrases[:self.num_paraphrases]
    
    def _is_diverse_enough(self, candidate: str, existing: List[str]) -> bool:
        """Check if candidate is semantically diverse from existing paraphrases."""
        if not existing:
            return True
        
        candidate_emb = self.sbert.encode(candidate, convert_to_tensor=True)
        existing_embs = self.sbert.encode(existing, convert_to_tensor=True)
        
        similarities = util.cos_sim(candidate_emb, existing_embs)[0]
        max_similarity = torch.max(similarities).item()
        
        return max_similarity < self.diversity_threshold
    
    def reciprocal_rank_fusion(self, queries: List[str], k: int = 60) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF) for combining results from multiple queries.
        """
        all_results = {}
        for query in queries:
            results = self.retriever.retrieve(query, top_k=self.retrieval_top_k)
            all_results[query] = results
        
        # Calculate RRF scores
        doc_scores = {}
        for query, results in all_results.items():
            for rank, result in enumerate(results):
                doc_id = result['doc_id']
                rrf_score = 1.0 / (k + rank + 1)
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0
                doc_scores[doc_id] += rrf_score
        
        # Sort by RRF score
        ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Return top-k with normalized scores
        results = []
        max_score = ranked_docs[0][1] if ranked_docs else 1.0
        for doc_id, score in ranked_docs[:self.retrieval_top_k]:
            results.append({
                'doc_id': doc_id,
                'score': score / max_score,
                'fusion_method': 'rrf'
            })
        
        return results
    
    def extract_answer(self, question: str, full_answer: str) -> str:
        """Extract concise answer from full response for better evaluation."""
        if not self.enable_answer_extraction:
            return full_answer
        
        # First try rule-based extraction
        patterns = [
            r"(?:The answer is|Answer:)\s*([^\.]+)",
            r"(?:is|are|was|were)\s+(?:located in|in|at|on)?\s*([^\.]+)",
            r"(?:happened|occurred|took place)\s+(?:in|on|at)?\s*([^\.]+)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, full_answer, re.IGNORECASE)
            if match:
                extracted = match.group(1).strip()
                extracted = re.sub(r'\.$', '', extracted)
                return extracted
        
        # Fall back to LLM-based extraction
        prompt = f"""Extract only the direct answer from the following response.
Return ONLY the answer part, not the full sentence.

Question: {question}
Full Response: {full_answer}

Examples:
- Question: "What is the capital of France?"
  Full Response: "The capital of France is Paris."
  Answer: Paris

- Question: "When did World War II end?"
  Full Response: "World War II ended in 1945."
  Answer: 1945

Now extract the answer:
Answer:"""
        
        try:
            extracted = self.llm_provider.generate(prompt, temperature=0, max_tokens=50)
            return extracted.strip()
        except:
            return full_answer
    
    def decompose_query(self, query: str) -> List[str]:
        """Decompose complex query into sub-queries."""
        if not self.enable_query_decomposition:
            return [query]
        
        # Simple heuristic: if query contains "and", "or", or multiple question marks
        if any(word in query.lower() for word in ["and", "or"]) or query.count("?") > 1:
            prompt = f"""Break down this complex question into simpler sub-questions.
Each sub-question should be answerable independently.

Complex question: {query}

Sub-questions (one per line):"""
            
            try:
                response = self.llm_provider.generate(prompt, temperature=0.3, max_tokens=200)
                sub_queries = [line.strip() for line in response.split('\n') if line.strip()]
                
                # Remove numbering
                cleaned = []
                for sq in sub_queries:
                    for prefix in ['1.', '2.', '3.', '4.', '5.', '-', '•', '*']:
                        if sq.startswith(prefix):
                            sq = sq[len(prefix):].strip()
                            break
                    if sq:
                        cleaned.append(sq)
                
                return cleaned[:3] if cleaned else [query]  # Max 3 sub-queries
            except:
                return [query]
        
        return [query]
    
    def generate_with_voting(self, query: str, context: str) -> Dict[str, Any]:
        """Generate multiple answers and select best through voting."""
        full_answers = []
        extracted_answers = []
        
        # Generate multiple answers with different temperatures
        for i in range(self.num_generations):
            temp = np.random.uniform(0.3, 0.8)
            
            prompt = f"""Answer the following question using the provided context.
Be concise and accurate.

Context: {context}

Question: {query}

Answer:"""
            
            try:
                answer = self.llm_provider.generate(prompt, temperature=temp, max_tokens=200)
                full_answers.append(answer.strip())
                
                # Extract core answer
                extracted = self.extract_answer(query, answer)
                extracted_answers.append(extracted)
            except Exception as e:
                print(f"Error in generation {i}: {e}")
                continue
        
        if not full_answers:
            return {"answer": "Unable to generate answer", "confidence": 0.0}
        
        # Find most common extracted answer
        answer_counts = Counter(extracted_answers)
        most_common_answer, count = answer_counts.most_common(1)[0]
        confidence = count / len(extracted_answers)
        
        # If low confidence, use the full answer from the most consistent generation
        if confidence < 0.4 and full_answers:
            best_full_answer = full_answers[0]
            for full, extracted in zip(full_answers, extracted_answers):
                if extracted == most_common_answer:
                    best_full_answer = full
                    break
            
            return {
                "answer": best_full_answer,
                "extracted": most_common_answer,
                "confidence": confidence,
                "method": "low_confidence_full",
                "vote_distribution": dict(answer_counts)
            }
        
        return {
            "answer": most_common_answer,
            "confidence": confidence,
            "method": "voting",
            "vote_distribution": dict(answer_counts),
            "full_answers": full_answers
        }
    
    def run(self, query: str, return_details: bool = False) -> Any:
        """
        Execute the complete Proposed RAG pipeline.
        
        Args:
            query: User question
            return_details: Whether to return detailed execution information
            
        Returns:
            Answer string if return_details=False, else (answer, details) tuple
        """
        start_time = time.time()
        details = {
            "query": query,
            "provider": self.provider_type,
            "model": self.model_name
        }
        
        # 1. Query decomposition
        sub_queries = self.decompose_query(query)
        details['sub_queries'] = sub_queries
        
        all_contexts = []
        
        for sub_query in sub_queries:
            # 2. Generate diverse paraphrases
            paraphrases = self.generate_diverse_paraphrases(sub_query)
            details[f'paraphrases_{sub_query[:20]}'] = paraphrases
            
            # 3. Advanced retrieval with RRF
            retrieved_docs = self.reciprocal_rank_fusion(paraphrases)
            details[f'retrieved_docs_{sub_query[:20]}'] = len(retrieved_docs)
            
            # 4. Rerank documents
            doc_ids = [doc['doc_id'] for doc in retrieved_docs]
            if doc_ids:
                reranked_ids = self.reranker.run(sub_query, doc_ids)[:self.rerank_top_k]
                details[f'reranked_docs_{sub_query[:20]}'] = len(reranked_ids)
                
                # 5. Get document texts from data loader
                doc_texts = []
                for doc_id in reranked_ids:
                    doc = self.data_loader.documents.get(doc_id, {})
                    if 'text' in doc:
                        doc_texts.append(doc['text'])
                
                if doc_texts:
                    all_contexts.append("\n\n".join(doc_texts))
        
        # Combine contexts from all sub-queries
        combined_context = "\n\n---\n\n".join(all_contexts)
        
        # 6. Multi-generation with voting
        generation_result = self.generate_with_voting(query, combined_context)
        details['generation'] = generation_result
        
        # Calculate latency
        details['latency'] = time.time() - start_time
        
        if return_details:
            return generation_result['answer'], details
        
        return generation_result['answer']
    
    def __call__(self, query: str) -> str:
        """Make the pipeline callable for easy integration."""
        return self.run(query)
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration of the system."""
        return {
            "system": "Proposed AMS-RAG",
            "provider": self.provider_type,
            "model": self.model_name,
            "num_paraphrases": self.num_paraphrases,
            "num_generations": self.num_generations,
            "retrieval_top_k": self.retrieval_top_k,
            "rerank_top_k": self.rerank_top_k,
            "diversity_threshold": self.diversity_threshold,
            "answer_extraction": self.enable_answer_extraction,
            "query_decomposition": self.enable_query_decomposition
        } 
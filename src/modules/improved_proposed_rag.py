"""
Improved Proposed RAG System - Optimized Version

Key improvements:
1. Removed harmful TF-IDF reranking (preserves semantic similarity)
2. Removed ineffective multi-generation voting (reduces noise)
3. Kept effective multi-paraphrase + RRF (diversity + fusion)

This version shows better performance while maintaining lower latency.
"""

import time
import numpy as np
from typing import List, Dict, Any

from src.modules.llm_factory import LLMFactory, LLMProvider
from src.modules.retrieval import Retriever


class ImprovedProposedRAG:
    """
    Improved Proposed RAG - Semantic Similarity Preserving Version
    
    This optimized version removes components that were degrading performance:
    - TF-IDF reranking that destroyed semantic ordering
    - Multi-generation voting that added noise without benefit
    
    Keeps the effective components:
    - Multi-paraphrase generation for query diversity
    - Reciprocal Rank Fusion for result merging
    """
    
    def __init__(self, 
                 retriever: Retriever,
                 llm_provider: LLMProvider,
                 documents: Dict[str, Dict] = None,
                 num_paraphrases: int = 3):
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.documents = documents or {}
        self.num_paraphrases = num_paraphrases
    
    def generate_paraphrases(self, query: str) -> List[str]:
        """Generate diverse paraphrases of the query."""
        paraphrases = [query]  # Always include original
        
        for i in range(self.num_paraphrases - 1):
            prompt = f"""Rephrase this question to have the same meaning but different wording.
Make it diverse and capture different aspects of the question.

Original: {query}

Rephrased:"""
            
            try:
                paraphrase = self.llm_provider.generate(prompt, temperature=0.8, max_tokens=40)
                paraphrase = paraphrase.strip()
                if paraphrase and paraphrase != query:
                    paraphrases.append(paraphrase)
            except:
                continue
        
        return paraphrases
    
    def reciprocal_rank_fusion(self, query_results: Dict[str, List[Dict]]) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF) to merge results from multiple queries.
        
        Preserves semantic relevance from FAISS while benefiting from diversity.
        """
        doc_scores = {}
        k = 60  # RRF constant
        
        for query, results in query_results.items():
            for rank, doc in enumerate(results):
                doc_key = doc['doc_id']
                rrf_score = 1.0 / (k + rank + 1)
                
                if doc_key not in doc_scores:
                    doc_scores[doc_key] = {'doc': doc, 'score': 0, 'count': 0}
                doc_scores[doc_key]['score'] += rrf_score
                doc_scores[doc_key]['count'] += 1
        
        # Boost documents found by multiple queries
        for doc_data in doc_scores.values():
            if doc_data['count'] > 1:
                doc_data['score'] *= 1.5
        
        # Sort by RRF score
        ranked_docs = sorted(doc_scores.values(), key=lambda x: x['score'], reverse=True)
        return [item['doc'] for item in ranked_docs]
    
    def run(self, query: str) -> Dict[str, Any]:
        """Execute the improved Proposed RAG pipeline."""
        start_time = time.time()
        
        # 1. Generate diverse paraphrases
        paraphrases = self.generate_paraphrases(query)
        
        # 2. Retrieve with each paraphrase
        all_results = {}
        for para in paraphrases:
            results = self.retriever.retrieve(para, top_k=20)
            all_results[para] = results
        
        # 3. Apply RRF fusion (NO reranking!)
        fused_docs = self.reciprocal_rank_fusion(all_results)
        
        # 4. Select top documents (preserving RRF order)
        top_docs = fused_docs[:5]
        
        # 5. Build context
        if top_docs:
            doc_texts = []
            for doc in top_docs:
                doc_id = str(doc['doc_id'])
                if doc_id in self.documents:
                    doc_texts.append(self.documents[doc_id]['text'])
            context = "\n\n".join(doc_texts)
            context = context[:2000]  # Limit context size
        else:
            context = ""
        
        # 6. Single generation (NO voting!)
        if context.strip():
            prompt = f"""Answer the following question using the provided context.
Be concise and accurate.

Context: {context}

Question: {query}

Answer:"""
            
            try:
                answer = self.llm_provider.generate(prompt, temperature=0.3, max_tokens=150)
            except Exception as e:
                answer = f"Error generating answer: {str(e)}"
        else:
            # Fallback to LLM knowledge when no context
            try:
                answer = self.llm_provider.generate(
                    f"Answer this question concisely: {query}",
                    temperature=0.3, max_tokens=150
                )
            except:
                answer = "Unable to generate answer"
        
        total_time = time.time() - start_time
        
        return {
            'answer': answer,
            'num_paraphrases': len(paraphrases),
            'num_retrieved_total': sum(len(results) for results in all_results.values()),
            'num_fused': len(fused_docs),
            'latency': total_time,
            'paraphrases': paraphrases,
            'system': 'improved_proposed'
        }
    
    def __call__(self, query: str) -> str:
        """Make the pipeline callable for easy integration."""
        result = self.run(query)
        return result['answer']
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration."""
        return {
            "system": "Improved Proposed RAG",
            "num_paraphrases": self.num_paraphrases,
            "features": {
                "multi_paraphrase": True,
                "rrf_fusion": True,
                "tf_idf_reranking": False,  # Removed
                "multi_generation_voting": False  # Removed
            }
        } 
"""
Simple reranker using TF-IDF similarity
"""

from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class SimpleReranker:
    """Simple reranker using TF-IDF similarity without heavy models."""
    
    def __init__(self, data_loader=None):
        self.data_loader = data_loader
        self.vectorizer = TfidfVectorizer(max_features=1000)
    
    def run(self, query: str, doc_ids: List[int]) -> List[int]:
        """
        Rerank documents using TF-IDF similarity.
        
        Args:
            query: Query string
            doc_ids: List of document IDs to rerank
            
        Returns:
            List of reranked document IDs
        """
        if not doc_ids or not self.data_loader:
            return doc_ids
        
        # Get document texts
        doc_texts = []
        valid_doc_ids = []
        for doc_id in doc_ids:
            doc = self.data_loader.documents.get(doc_id, {})
            if isinstance(doc, dict) and 'text' in doc:
                doc_texts.append(doc['text'])
                valid_doc_ids.append(doc_id)
            elif isinstance(doc, str):
                doc_texts.append(doc)
                valid_doc_ids.append(doc_id)
        
        if not doc_texts:
            return doc_ids[:5]  # Return first 5 if no texts found
        
        # Combine query with documents for TF-IDF
        all_texts = [query] + doc_texts
        
        try:
            # Compute TF-IDF
            tfidf_matrix = self.vectorizer.fit_transform(all_texts)
            
            # Calculate similarities
            query_vec = tfidf_matrix[0:1]
            doc_vecs = tfidf_matrix[1:]
            similarities = cosine_similarity(query_vec, doc_vecs).flatten()
            
            # Sort by similarity
            sorted_indices = np.argsort(similarities)[::-1]
            
            # Return reranked doc IDs
            reranked_ids = [valid_doc_ids[i] for i in sorted_indices]
            return reranked_ids
            
        except Exception as e:
            print(f"Error in reranking: {e}")
            return valid_doc_ids

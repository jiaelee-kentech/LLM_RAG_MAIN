"""
Cached Paraphrase RAG System

캐시된 패러프레이즈를 사용하여 실험 시간을 단축하는 RAG 시스템
"""

import os
import json
import time
from typing import List, Dict, Any, Optional

from src.modules.llm_factory import LLMProvider
from src.modules.retrieval import Retriever


class CachedParaphraseRAG:
    """캐시된 패러프레이즈를 사용하는 RAG 시스템"""
    
    def __init__(self,
                 retriever: Retriever,
                 llm_provider: LLMProvider,
                 documents: Dict[str, Dict] = None,
                 cache_path: str = "data/paraphrase_cache/paraphrase_cache.json",
                 fallback_num_paraphrases: int = 3):
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.documents = documents or {}
        self.fallback_num_paraphrases = fallback_num_paraphrases
        
        # 캐시 로드
        self.cache = self._load_cache(cache_path)
        self.cache_hits = 0
        self.cache_misses = 0
    
    def _load_cache(self, cache_path: str) -> Optional[Dict[str, Any]]:
        """캐시 파일 로드"""
        if os.path.exists(cache_path):
            print(f"📂 Loading paraphrase cache from: {cache_path}")
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            print(f"✅ Cache loaded successfully")
            print(f"   - Datasets: {list(cache['datasets'].keys())}")
            total_questions = sum(len(entries) for entries in cache['datasets'].values())
            print(f"   - Total cached questions: {total_questions}")
            return cache
        else:
            print(f"⚠️ No cache found at: {cache_path}")
            print("   Will fall back to real-time generation")
            return None
    
    def get_cached_paraphrases(self, query: str, dataset: str = "squad") -> Optional[List[str]]:
        """캐시에서 패러프레이즈 가져오기"""
        if not self.cache:
            return None
        
        if dataset not in self.cache['datasets']:
            return None
        
        # 정확한 매칭 찾기
        for entry in self.cache['datasets'][dataset]:
            if entry['original_question'].lower() == query.lower():
                self.cache_hits += 1
                # 텍스트만 추출
                paraphrases = [p['text'] for p in entry['paraphrases']]
                print(f"🎯 Cache hit! Found {len(paraphrases)} cached paraphrases")
                return [query] + paraphrases  # 원본 포함
        
        self.cache_misses += 1
        return None
    
    def generate_paraphrases_fallback(self, query: str) -> List[str]:
        """캐시에 없을 때 실시간 생성 (폴백)"""
        print(f"💨 Cache miss! Generating paraphrases in real-time...")
        paraphrases = [query]  # 원본 포함
        
        for i in range(self.fallback_num_paraphrases - 1):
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
        """RRF로 검색 결과 통합"""
        doc_scores = {}
        k = 60
        
        for query, results in query_results.items():
            for rank, doc in enumerate(results):
                doc_key = doc['doc_id']
                rrf_score = 1.0 / (k + rank + 1)
                
                if doc_key not in doc_scores:
                    doc_scores[doc_key] = {'doc': doc, 'score': 0, 'count': 0}
                doc_scores[doc_key]['score'] += rrf_score
                doc_scores[doc_key]['count'] += 1
        
        # 여러 쿼리에서 검색된 문서 우대
        for doc_data in doc_scores.values():
            if doc_data['count'] > 1:
                doc_data['score'] *= 1.5
        
        # 정렬하여 반환
        ranked_docs = sorted(doc_scores.values(), key=lambda x: x['score'], reverse=True)
        return [item['doc'] for item in ranked_docs]
    
    def run(self, query: str, dataset: str = "squad") -> Dict[str, Any]:
        """캐시 기반 RAG 파이프라인 실행"""
        start_time = time.time()
        
        # 1. 캐시에서 패러프레이즈 가져오기 시도
        paraphrases = self.get_cached_paraphrases(query, dataset)
        
        # 2. 캐시에 없으면 실시간 생성
        if paraphrases is None:
            paraphrases = self.generate_paraphrases_fallback(query)
            used_cache = False
        else:
            used_cache = True
        
        # 3. 각 패러프레이즈로 검색
        all_results = {}
        for para in paraphrases:
            results = self.retriever.retrieve(para, top_k=20)
            all_results[para] = results
        
        # 4. RRF로 통합
        fused_docs = self.reciprocal_rank_fusion(all_results)
        
        # 5. 상위 문서들로 컨텍스트 구성
        top_docs = fused_docs[:5]
        
        if top_docs:
            doc_texts = []
            for doc in top_docs:
                doc_id = str(doc['doc_id'])
                if doc_id in self.documents:
                    doc_texts.append(self.documents[doc_id]['text'])
            context = "\n\n".join(doc_texts)
            context = context[:2000]
        else:
            context = ""
        
        # 6. 답변 생성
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
            # LLM 지식으로 폴백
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
            'used_cache': used_cache,
            'cache_stats': {
                'hits': self.cache_hits,
                'misses': self.cache_misses,
                'hit_rate': self.cache_hits / (self.cache_hits + self.cache_misses) if (self.cache_hits + self.cache_misses) > 0 else 0
            },
            'system': 'cached_paraphrase'
        }
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """캐시 사용 통계 반환"""
        total_attempts = self.cache_hits + self.cache_misses
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'total_attempts': total_attempts,
            'hit_rate': self.cache_hits / total_attempts if total_attempts > 0 else 0,
            'cache_loaded': self.cache is not None
        }
    
    def __call__(self, query: str) -> str:
        """간단한 호출 인터페이스"""
        result = self.run(query)
        return result['answer'] 
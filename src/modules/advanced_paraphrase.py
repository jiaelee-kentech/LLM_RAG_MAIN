"""
advanced_paraphrase.py

고급 패러프레이즈 생성 모듈
RAG 시스템을 위한 고품질 패러프레이즈 생성

주요 개선 사항:
1. 도메인 특화 패러프레이즈
2. 의미 보존 검증
3. 다각도 관점 생성
4. 품질 점수 기반 필터링
"""

import re
import time
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from src.modules.llm_factory import LLMProvider


class AdvancedParaphraser:
    """고급 패러프레이즈 생성기"""
    
    def __init__(self, 
                 llm_provider: LLMProvider,
                 semantic_model: str = "all-MiniLM-L6-v2",
                 similarity_threshold: float = 0.75,
                 diversity_threshold: float = 0.8):
        """
        초기화
        
        Args:
            llm_provider: LLM 제공자
            semantic_model: 의미적 유사도 측정용 모델
            similarity_threshold: 원본과의 최소 유사도 (의미 보존)
            diversity_threshold: 패러프레이즈 간 최대 유사도 (다양성 보장)
        """
        self.llm_provider = llm_provider
        self.sbert = SentenceTransformer(semantic_model)
        self.similarity_threshold = similarity_threshold
        self.diversity_threshold = diversity_threshold
        
        # 질문 유형 분류를 위한 키워드
        self.question_types = {
            'factual': ['what', 'who', 'when', 'where', 'which'],
            'explanatory': ['how', 'why', 'explain', 'describe'],
            'comparative': ['compare', 'versus', 'difference', 'similar'],
            'causal': ['cause', 'reason', 'result', 'effect', 'lead to'],
            'temporal': ['history', 'development', 'evolution', 'origin']
        }
    
    def classify_question_type(self, query: str) -> str:
        """질문 유형 분류"""
        query_lower = query.lower()
        
        for question_type, keywords in self.question_types.items():
            if any(keyword in query_lower for keyword in keywords):
                return question_type
        
        return 'general'
    
    def generate_strategic_paraphrases(self, 
                                     query: str, 
                                     num_paraphrases: int = 5,
                                     strategies: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        전략적 패러프레이즈 생성
        
        Args:
            query: 원본 질문
            num_paraphrases: 생성할 패러프레이즈 수
            strategies: 사용할 전략 리스트
            
        Returns:
            패러프레이즈 리스트 (각각 메타데이터 포함)
        """
        if strategies is None:
            strategies = ['syntactic', 'semantic', 'perspective', 'specificity', 'domain']
        
        question_type = self.classify_question_type(query)
        paraphrases = []
        
        # 원본 질문 포함
        original_embedding = self.sbert.encode(query)
        paraphrases.append({
            'text': query,
            'strategy': 'original',
            'quality_score': 1.0,
            'semantic_similarity': 1.0,
            'embedding': original_embedding
        })
        
        for strategy in strategies:
            if len(paraphrases) >= num_paraphrases + 1:  # +1 for original
                break
                
            strategy_paraphrases = self._generate_strategy_specific(
                query, strategy, question_type, max_attempts=3
            )
            
            for para_text in strategy_paraphrases:
                if len(paraphrases) >= num_paraphrases + 1:
                    break
                
                # 품질 검증
                quality_metrics = self._evaluate_paraphrase_quality(
                    query, para_text, original_embedding, paraphrases
                )
                
                if self._is_high_quality(quality_metrics):
                    paraphrases.append({
                        'text': para_text,
                        'strategy': strategy,
                        'quality_score': quality_metrics['overall_score'],
                        'semantic_similarity': quality_metrics['semantic_similarity'],
                        'diversity_score': quality_metrics['diversity_score'],
                        'embedding': quality_metrics['embedding']
                    })
        
        # 품질 점수로 정렬
        paraphrases.sort(key=lambda x: x['quality_score'], reverse=True)
        
        return paraphrases[:num_paraphrases + 1]
    
    def _generate_strategy_specific(self, 
                                  query: str, 
                                  strategy: str, 
                                  question_type: str,
                                  max_attempts: int = 3) -> List[str]:
        """전략별 패러프레이즈 생성"""
        
        strategy_prompts = {
            'syntactic': self._get_syntactic_prompt(query, question_type),
            'semantic': self._get_semantic_prompt(query, question_type),
            'perspective': self._get_perspective_prompt(query, question_type),
            'specificity': self._get_specificity_prompt(query, question_type),
            'domain': self._get_domain_prompt(query, question_type)
        }
        
        prompt = strategy_prompts.get(strategy, strategy_prompts['syntactic'])
        
        paraphrases = []
        for attempt in range(max_attempts):
            try:
                response = self.llm_provider.generate(
                    prompt, 
                    temperature=0.7 + attempt * 0.1,  # 점진적 온도 증가
                    max_tokens=100
                )
                
                # 응답 파싱
                candidates = self._parse_response(response)
                paraphrases.extend(candidates)
                
                if paraphrases:
                    break
                    
            except Exception as e:
                print(f"Strategy {strategy} attempt {attempt + 1} failed: {e}")
                continue
        
        return paraphrases
    
    def _get_syntactic_prompt(self, query: str, question_type: str) -> str:
        """구문 구조 변경 프롬프트"""
        return f"""Transform this {question_type} question by changing its syntactic structure while preserving exact meaning.
Use different sentence patterns, word order, or grammatical constructions.

Original: {query}

Transformed version:"""

    def _get_semantic_prompt(self, query: str, question_type: str) -> str:
        """의미적 동의어 사용 프롬프트"""
        return f"""Rephrase this {question_type} question using synonyms and semantically equivalent expressions.
Replace key terms with alternative words that have the same meaning.

Original: {query}

Rephrased version:"""

    def _get_perspective_prompt(self, query: str, question_type: str) -> str:
        """관점 변경 프롬프트"""
        return f"""Reframe this {question_type} question from a different angle or perspective.
Consider alternative ways to approach the same information need.

Original: {query}

Reframed version:"""

    def _get_specificity_prompt(self, query: str, question_type: str) -> str:
        """구체성 조정 프롬프트"""
        return f"""Adjust the specificity level of this {question_type} question.
If it's general, make it more specific. If it's specific, generalize it slightly.

Original: {query}

Adjusted version:"""

    def _get_domain_prompt(self, query: str, question_type: str) -> str:
        """도메인 특화 프롬프트"""
        return f"""Rephrase this {question_type} question using domain-specific terminology or alternative technical expressions.
Maintain the same information need but use different specialized vocabulary.

Original: {query}

Domain-adapted version:"""
    
    def _parse_response(self, response: str) -> List[str]:
        """LLM 응답 파싱"""
        lines = response.strip().split('\n')
        candidates = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # 번호나 불릿 제거
            for prefix in ['1.', '2.', '3.', '4.', '5.', '-', '•', '*', 'A.', 'B.', 'C.']:
                if line.startswith(prefix):
                    line = line[len(prefix):].strip()
                    break
            
            # 따옴표 제거
            line = line.strip('"\'')
            
            if line and len(line) > 10:  # 너무 짧은 응답 제외
                candidates.append(line)
        
        return candidates
    
    def _evaluate_paraphrase_quality(self, 
                                   original: str, 
                                   paraphrase: str, 
                                   original_embedding: np.ndarray,
                                   existing_paraphrases: List[Dict]) -> Dict[str, Any]:
        """패러프레이즈 품질 평가"""
        
        # 1. 의미적 유사도 (원본과의 유사성)
        para_embedding = self.sbert.encode(paraphrase)
        semantic_similarity = cosine_similarity(
            original_embedding.reshape(1, -1),
            para_embedding.reshape(1, -1)
        )[0][0]
        
        # 2. 다양성 점수 (기존 패러프레이즈와의 차별성)
        if len(existing_paraphrases) > 1:
            existing_embeddings = np.array([p['embedding'] for p in existing_paraphrases[1:]])
            diversity_scores = cosine_similarity(
                para_embedding.reshape(1, -1),
                existing_embeddings
            )[0]
            max_similarity = np.max(diversity_scores)
            diversity_score = 1.0 - max_similarity
        else:
            diversity_score = 1.0
        
        # 3. 언어적 품질 점수
        linguistic_score = self._calculate_linguistic_quality(original, paraphrase)
        
        # 4. 길이 적절성 점수
        length_score = self._calculate_length_appropriateness(original, paraphrase)
        
        # 5. 종합 품질 점수
        overall_score = (
            semantic_similarity * 0.4 +
            diversity_score * 0.3 + 
            linguistic_score * 0.2 +
            length_score * 0.1
        )
        
        return {
            'semantic_similarity': semantic_similarity,
            'diversity_score': diversity_score,
            'linguistic_score': linguistic_score,
            'length_score': length_score,
            'overall_score': overall_score,
            'embedding': para_embedding
        }
    
    def _calculate_linguistic_quality(self, original: str, paraphrase: str) -> float:
        """언어적 품질 계산"""
        
        # 1. 문법성 체크 (간단한 휴리스틱)
        grammar_score = 1.0
        
        # 의문문 구조 확인
        if any(original.lower().startswith(w) for w in ['what', 'how', 'why', 'when', 'where', 'who']):
            if not (any(paraphrase.lower().startswith(w) for w in ['what', 'how', 'why', 'when', 'where', 'who']) or
                   paraphrase.endswith('?')):
                grammar_score -= 0.3
        
        # 2. 어휘 다양성 점수
        original_words = set(re.findall(r'\b\w+\b', original.lower()))
        para_words = set(re.findall(r'\b\w+\b', paraphrase.lower()))
        
        # 완전히 같은 단어만 사용하면 점수 감점
        word_overlap = len(original_words.intersection(para_words))
        total_words = len(original_words.union(para_words))
        
        if total_words > 0:
            vocabulary_diversity = 1.0 - (word_overlap / total_words)
        else:
            vocabulary_diversity = 0.0
        
        return (grammar_score + vocabulary_diversity) / 2
    
    def _calculate_length_appropriateness(self, original: str, paraphrase: str) -> float:
        """길이 적절성 계산"""
        orig_len = len(original.split())
        para_len = len(paraphrase.split())
        
        if orig_len == 0:
            return 0.0
        
        ratio = para_len / orig_len
        
        # 너무 짧거나 너무 길면 점수 감점
        if 0.5 <= ratio <= 2.0:
            return 1.0
        elif 0.3 <= ratio < 0.5 or 2.0 < ratio <= 3.0:
            return 0.7
        else:
            return 0.3
    
    def _is_high_quality(self, quality_metrics: Dict[str, Any]) -> bool:
        """고품질 패러프레이즈 판정"""
        return (
            quality_metrics['semantic_similarity'] >= self.similarity_threshold and
            quality_metrics['diversity_score'] >= (1.0 - self.diversity_threshold) and
            quality_metrics['overall_score'] >= 0.6
        )
    
    def get_best_paraphrases(self, query: str, num_paraphrases: int = 5) -> List[str]:
        """최고 품질 패러프레이즈 반환 (텍스트만)"""
        paraphrase_data = self.generate_strategic_paraphrases(query, num_paraphrases)
        return [p['text'] for p in paraphrase_data]
    
    def analyze_paraphrase_quality(self, query: str, num_paraphrases: int = 5) -> Dict[str, Any]:
        """패러프레이즈 품질 분석 리포트"""
        paraphrase_data = self.generate_strategic_paraphrases(query, num_paraphrases)
        
        analysis = {
            'original_query': query,
            'question_type': self.classify_question_type(query),
            'num_generated': len(paraphrase_data) - 1,  # 원본 제외
            'paraphrases': paraphrase_data,
            'quality_summary': {
                'avg_semantic_similarity': np.mean([p['semantic_similarity'] for p in paraphrase_data[1:]]),
                'avg_diversity_score': np.mean([p.get('diversity_score', 0) for p in paraphrase_data[1:] if 'diversity_score' in p]),
                'avg_overall_score': np.mean([p['quality_score'] for p in paraphrase_data[1:]])
            }
        }
        
        return analysis 
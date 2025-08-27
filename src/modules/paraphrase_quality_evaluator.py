"""
paraphrase_quality_evaluator.py

패러프레이즈 품질 검증 시스템
다차원적 품질 평가 및 검증 메커니즘 제공

주요 평가 차원:
1. 의미적 유사도 (Semantic Similarity)
2. 다양성 (Diversity) 
3. 언어적 품질 (Linguistic Quality)
4. 검색 효과성 (Retrieval Effectiveness)
5. 도메인 적합성 (Domain Appropriateness)
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd


class ParaphraseQualityEvaluator:
    """패러프레이즈 품질 종합 평가기"""
    
    def __init__(self, 
                 semantic_model: str = "all-MiniLM-L6-v2",
                 language_model: Optional[str] = None):
        """
        초기화
        
        Args:
            semantic_model: 의미적 유사도 측정용 모델
            language_model: 언어적 품질 평가용 모델 (optional)
        """
        self.sbert = SentenceTransformer(semantic_model)
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
        
        # 품질 평가 기준값
        self.thresholds = {
            'semantic_similarity': 0.75,
            'diversity_minimum': 0.2,
            'linguistic_quality': 0.6,
            'retrieval_effectiveness': 0.5,
            'overall_quality': 0.65
        }
        
        # 언어적 품질 평가용 패턴
        self.grammar_patterns = {
            'question_structure': [
                r'^(what|how|why|when|where|who|which)\s',
                r'\?$',
                r'^(can you|could you|please)\s'
            ],
            'complete_sentence': [
                r'^[A-Z]',  # 대문자로 시작
                r'[.!?]$'   # 적절한 종료
            ],
            'awkward_phrases': [
                r'\s{2,}',  # 연속 공백
                r'[.]{2,}', # 연속 마침표
                r'[?]{2,}', # 연속 물음표
            ]
        }
    
    def evaluate_comprehensive_quality(self, 
                                     original: str, 
                                     paraphrases: List[str],
                                     retrieval_test_docs: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        종합적 품질 평가
        
        Args:
            original: 원본 질문
            paraphrases: 패러프레이즈 리스트
            retrieval_test_docs: 검색 효과성 테스트용 문서들 (optional)
            
        Returns:
            종합 품질 평가 결과
        """
        
        # 1. 의미적 유사도 평가
        semantic_scores = self.evaluate_semantic_similarity(original, paraphrases)
        
        # 2. 다양성 평가
        diversity_scores = self.evaluate_diversity(paraphrases)
        
        # 3. 언어적 품질 평가
        linguistic_scores = self.evaluate_linguistic_quality(original, paraphrases)
        
        # 4. 검색 효과성 평가 (문서가 제공된 경우)
        retrieval_scores = None
        if retrieval_test_docs:
            retrieval_scores = self.evaluate_retrieval_effectiveness(
                original, paraphrases, retrieval_test_docs
            )
        
        # 5. 도메인 적합성 평가
        domain_scores = self.evaluate_domain_appropriateness(original, paraphrases)
        
        # 6. 종합 점수 계산
        overall_scores = self.calculate_overall_scores(
            semantic_scores, diversity_scores, linguistic_scores, 
            retrieval_scores, domain_scores
        )
        
        # 7. 평가 요약
        evaluation_summary = self.generate_evaluation_summary(
            original, paraphrases, semantic_scores, diversity_scores,
            linguistic_scores, overall_scores, retrieval_scores
        )
        
        return evaluation_summary
    
    def evaluate_semantic_similarity(self, original: str, paraphrases: List[str]) -> List[float]:
        """의미적 유사도 평가"""
        if not paraphrases:
            return []
        
        # 임베딩 생성
        all_texts = [original] + paraphrases
        embeddings = self.sbert.encode(all_texts)
        
        # 원본과 각 패러프레이즈 간 유사도 계산
        original_embedding = embeddings[0].reshape(1, -1)
        paraphrase_embeddings = embeddings[1:]
        
        similarities = []
        for para_emb in paraphrase_embeddings:
            similarity = cosine_similarity(
                original_embedding, 
                para_emb.reshape(1, -1)
            )[0][0]
            similarities.append(similarity)
        
        return similarities
    
    def evaluate_diversity(self, paraphrases: List[str]) -> List[float]:
        """다양성 평가 (패러프레이즈 간 차별성)"""
        if len(paraphrases) <= 1:
            return [1.0] * len(paraphrases)
        
        # 임베딩 생성
        embeddings = self.sbert.encode(paraphrases)
        
        diversity_scores = []
        for i, target_emb in enumerate(embeddings):
            # 현재 패러프레이즈와 다른 모든 패러프레이즈 간 유사도
            other_embeddings = np.delete(embeddings, i, axis=0)
            if len(other_embeddings) == 0:
                diversity_scores.append(1.0)
                continue
            
            similarities = cosine_similarity(
                target_emb.reshape(1, -1), 
                other_embeddings
            )[0]
            
            # 다양성 = 1 - 최대 유사도
            max_similarity = np.max(similarities)
            diversity = 1.0 - max_similarity
            diversity_scores.append(max(0.0, diversity))
        
        return diversity_scores
    
    def evaluate_linguistic_quality(self, original: str, paraphrases: List[str]) -> List[Dict[str, float]]:
        """언어적 품질 평가"""
        quality_scores = []
        
        for paraphrase in paraphrases:
            scores = {
                'grammar_score': self._evaluate_grammar(original, paraphrase),
                'fluency_score': self._evaluate_fluency(paraphrase),
                'vocabulary_diversity': self._evaluate_vocabulary_diversity(original, paraphrase),
                'length_appropriateness': self._evaluate_length_appropriateness(original, paraphrase)
            }
            
            # 종합 언어적 품질 점수
            scores['overall_linguistic'] = np.mean(list(scores.values()))
            quality_scores.append(scores)
        
        return quality_scores
    
    def evaluate_retrieval_effectiveness(self, 
                                       original: str, 
                                       paraphrases: List[str], 
                                       test_docs: List[str]) -> Dict[str, Any]:
        """검색 효과성 평가"""
        
        # TF-IDF 벡터화
        all_queries = [original] + paraphrases
        all_texts = all_queries + test_docs
        
        tfidf_matrix = self.tfidf.fit_transform(all_texts)
        query_vectors = tfidf_matrix[:len(all_queries)]
        doc_vectors = tfidf_matrix[len(all_queries):]
        
        # 각 쿼리별 검색 결과
        retrieval_results = {}
        
        for i, query in enumerate(all_queries):
            query_vector = query_vectors[i]
            similarities = cosine_similarity(query_vector, doc_vectors)[0]
            
            # 상위 5개 문서 인덱스
            top_doc_indices = np.argsort(similarities)[-5:][::-1]
            top_similarities = similarities[top_doc_indices]
            
            label = "original" if i == 0 else f"paraphrase_{i}"
            retrieval_results[label] = {
                'top_doc_indices': top_doc_indices.tolist(),
                'top_similarities': top_similarities.tolist(),
                'avg_similarity': np.mean(top_similarities),
                'query': query
            }
        
        # 다양성 분석: 각 패러프레이즈가 얼마나 다른 문서를 검색하는가
        original_docs = set(retrieval_results['original']['top_doc_indices'])
        diversity_metrics = []
        
        for key in retrieval_results:
            if key != 'original':
                para_docs = set(retrieval_results[key]['top_doc_indices'])
                overlap = len(original_docs.intersection(para_docs))
                diversity = 1.0 - (overlap / len(original_docs)) if original_docs else 0
                diversity_metrics.append(diversity)
        
        return {
            'retrieval_results': retrieval_results,
            'diversity_metrics': diversity_metrics,
            'avg_retrieval_diversity': np.mean(diversity_metrics) if diversity_metrics else 0,
            'effectiveness_score': self._calculate_retrieval_effectiveness_score(retrieval_results)
        }
    
    def evaluate_domain_appropriateness(self, original: str, paraphrases: List[str]) -> List[float]:
        """도메인 적합성 평가"""
        
        # 도메인 키워드 추출
        domain_keywords = self._extract_domain_keywords(original)
        
        appropriateness_scores = []
        for paraphrase in paraphrases:
            para_keywords = self._extract_domain_keywords(paraphrase)
            
            # 키워드 겹침 정도
            if not domain_keywords:
                score = 0.5  # 중간 점수
            else:
                overlap = len(domain_keywords.intersection(para_keywords))
                preservation_ratio = overlap / len(domain_keywords)
                
                # 새로운 관련 키워드 추가 보너스
                new_keywords = para_keywords - domain_keywords
                bonus = min(0.2, len(new_keywords) * 0.05)
                
                score = min(1.0, preservation_ratio + bonus)
            
            appropriateness_scores.append(score)
        
        return appropriateness_scores
    
    def _evaluate_grammar(self, original: str, paraphrase: str) -> float:
        """문법적 정확성 평가"""
        score = 1.0
        
        # 원본이 의문문인지 확인
        is_question = any(re.match(pattern, original.lower()) 
                         for pattern in self.grammar_patterns['question_structure'])
        
        if is_question:
            # 패러프레이즈도 의문문이어야 함
            para_is_question = (
                any(re.match(pattern, paraphrase.lower()) 
                    for pattern in self.grammar_patterns['question_structure']) or
                paraphrase.endswith('?')
            )
            if not para_is_question:
                score -= 0.3
        
        # 이상한 패턴 검사
        for pattern in self.grammar_patterns['awkward_phrases']:
            if re.search(pattern, paraphrase):
                score -= 0.2
        
        return max(0.0, score)
    
    def _evaluate_fluency(self, text: str) -> float:
        """유창성 평가 (간단한 휴리스틱)"""
        score = 1.0
        
        # 단어 길이 분포 확인
        words = text.split()
        if not words:
            return 0.0
        
        avg_word_length = np.mean([len(word) for word in words])
        
        # 적절한 단어 길이 (3-8자)
        if not (3 <= avg_word_length <= 8):
            score -= 0.1
        
        # 반복 단어 확인
        word_counts = Counter(words)
        repetition_ratio = sum(1 for count in word_counts.values() if count > 1) / len(words)
        if repetition_ratio > 0.3:
            score -= 0.2
        
        return max(0.0, score)
    
    def _evaluate_vocabulary_diversity(self, original: str, paraphrase: str) -> float:
        """어휘 다양성 평가"""
        orig_words = set(re.findall(r'\b\w+\b', original.lower()))
        para_words = set(re.findall(r'\b\w+\b', paraphrase.lower()))
        
        if not orig_words or not para_words:
            return 0.0
        
        # 완전히 같은 단어만 사용하면 다양성 낮음
        overlap_ratio = len(orig_words.intersection(para_words)) / len(orig_words.union(para_words))
        diversity_score = 1.0 - overlap_ratio
        
        return diversity_score
    
    def _evaluate_length_appropriateness(self, original: str, paraphrase: str) -> float:
        """길이 적절성 평가"""
        orig_len = len(original.split())
        para_len = len(paraphrase.split())
        
        if orig_len == 0:
            return 0.0
        
        ratio = para_len / orig_len
        
        # 적절한 길이 범위: 0.5 ~ 2.0
        if 0.5 <= ratio <= 2.0:
            return 1.0
        elif 0.3 <= ratio < 0.5 or 2.0 < ratio <= 3.0:
            return 0.7
        else:
            return 0.3
    
    def _extract_domain_keywords(self, text: str) -> set:
        """도메인 키워드 추출"""
        # 간단한 키워드 추출 (실제로는 더 정교한 방법 필요)
        words = re.findall(r'\b\w+\b', text.lower())
        
        # 불용어 제거
        stopwords = {'what', 'how', 'why', 'when', 'where', 'who', 'which', 
                    'is', 'are', 'was', 'were', 'the', 'a', 'an', 'and', 'or', 'but'}
        
        keywords = set(word for word in words if len(word) > 3 and word not in stopwords)
        return keywords
    
    def _calculate_retrieval_effectiveness_score(self, retrieval_results: Dict) -> float:
        """검색 효과성 종합 점수 계산"""
        original_avg = retrieval_results['original']['avg_similarity']
        
        paraphrase_avgs = []
        for key in retrieval_results:
            if key != 'original':
                paraphrase_avgs.append(retrieval_results[key]['avg_similarity'])
        
        if not paraphrase_avgs:
            return 0.0
        
        # 패러프레이즈들의 평균 검색 성능이 원본보다 얼마나 좋은가
        avg_paraphrase_performance = np.mean(paraphrase_avgs)
        improvement_ratio = avg_paraphrase_performance / original_avg if original_avg > 0 else 0
        
        return min(1.0, improvement_ratio)
    
    def calculate_overall_scores(self, 
                               semantic_scores: List[float],
                               diversity_scores: List[float], 
                               linguistic_scores: List[Dict],
                               retrieval_scores: Optional[Dict],
                               domain_scores: List[float]) -> List[float]:
        """종합 품질 점수 계산"""
        
        overall_scores = []
        
        for i in range(len(semantic_scores)):
            # 기본 가중치
            weights = {
                'semantic': 0.35,
                'diversity': 0.25,
                'linguistic': 0.25,
                'domain': 0.15
            }
            
            # 검색 효과성이 있으면 가중치 조정
            if retrieval_scores:
                weights = {
                    'semantic': 0.30,
                    'diversity': 0.20,
                    'linguistic': 0.20,
                    'domain': 0.15,
                    'retrieval': 0.15
                }
            
            score = (
                semantic_scores[i] * weights['semantic'] +
                diversity_scores[i] * weights['diversity'] +
                linguistic_scores[i]['overall_linguistic'] * weights['linguistic'] +
                domain_scores[i] * weights['domain']
            )
            
            if retrieval_scores and i < len(retrieval_scores['diversity_metrics']):
                score += retrieval_scores['diversity_metrics'][i] * weights['retrieval']
            
            overall_scores.append(score)
        
        return overall_scores
    
    def generate_evaluation_summary(self, 
                                  original: str,
                                  paraphrases: List[str],
                                  semantic_scores: List[float],
                                  diversity_scores: List[float],
                                  linguistic_scores: List[Dict],
                                  overall_scores: List[float],
                                  retrieval_scores: Optional[Dict] = None) -> Dict[str, Any]:
        """평가 요약 생성"""
        
        summary = {
            'original_query': original,
            'num_paraphrases': len(paraphrases),
            'evaluation_results': [],
            'quality_statistics': {
                'avg_semantic_similarity': np.mean(semantic_scores) if semantic_scores else 0,
                'avg_diversity': np.mean(diversity_scores) if diversity_scores else 0,
                'avg_linguistic_quality': np.mean([ls['overall_linguistic'] for ls in linguistic_scores]) if linguistic_scores else 0,
                'avg_overall_score': np.mean(overall_scores) if overall_scores else 0
            },
            'quality_distribution': {
                'high_quality': sum(1 for score in overall_scores if score >= self.thresholds['overall_quality']),
                'medium_quality': sum(1 for score in overall_scores if 0.4 <= score < self.thresholds['overall_quality']),
                 'low_quality': sum(1 for score in overall_scores if score < 0.4)
            },
            'recommendations': self._generate_recommendations(semantic_scores, diversity_scores, overall_scores)
        }
        
        # 각 패러프레이즈별 상세 결과
        for i, paraphrase in enumerate(paraphrases):
            result = {
                'paraphrase': paraphrase,
                'semantic_similarity': semantic_scores[i] if i < len(semantic_scores) else 0,
                'diversity_score': diversity_scores[i] if i < len(diversity_scores) else 0,
                'linguistic_quality': linguistic_scores[i] if i < len(linguistic_scores) else {},
                'overall_score': overall_scores[i] if i < len(overall_scores) else 0,
                'quality_level': self._categorize_quality(overall_scores[i] if i < len(overall_scores) else 0),
                'passes_threshold': (overall_scores[i] if i < len(overall_scores) else 0) >= self.thresholds['overall_quality']
            }
            summary['evaluation_results'].append(result)
        
        if retrieval_scores:
            summary['retrieval_analysis'] = retrieval_scores
        
        return summary
    
    def _generate_recommendations(self, 
                                semantic_scores: List[float], 
                                diversity_scores: List[float], 
                                overall_scores: List[float]) -> List[str]:
        """개선 권장사항 생성"""
        recommendations = []
        
        if semantic_scores and np.mean(semantic_scores) < self.thresholds['semantic_similarity']:
            recommendations.append("의미적 유사도가 낮습니다. 원본 질문의 핵심 의미를 더 잘 보존하는 패러프레이즈가 필요합니다.")
        
        if diversity_scores and np.mean(diversity_scores) < self.thresholds['diversity_minimum']:
            recommendations.append("다양성이 부족합니다. 더 다양한 표현 방식과 관점을 활용하세요.")
        
        if overall_scores:
            high_quality_ratio = sum(1 for score in overall_scores if score >= self.thresholds['overall_quality']) / len(overall_scores)
            if high_quality_ratio < 0.6:
                recommendations.append("전체적인 품질이 낮습니다. 패러프레이즈 생성 전략을 재검토하세요.")
        
        if not recommendations:
            recommendations.append("전반적으로 좋은 품질의 패러프레이즈입니다. 현재 전략을 유지하세요.")
        
        return recommendations
    
    def _categorize_quality(self, score: float) -> str:
        """품질 등급 분류"""
        if score >= self.thresholds['overall_quality']:
            return "High"
        elif score >= 0.4:
            return "Medium"
        else:
            return "Low"
    
    def visualize_quality_analysis(self, evaluation_summary: Dict[str, Any], save_path: Optional[str] = None):
        """품질 분석 시각화"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 종합 품질 점수 분포
        overall_scores = [result['overall_score'] for result in evaluation_summary['evaluation_results']]
        axes[0, 0].hist(overall_scores, bins=10, alpha=0.7, color='skyblue')
        axes[0, 0].axvline(self.thresholds['overall_quality'], color='red', linestyle='--', label='품질 임계값')
        axes[0, 0].set_title('Overall Quality Score Distribution')
        axes[0, 0].set_xlabel('Quality Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        
        # 2. 차원별 품질 점수
        dimensions = ['semantic_similarity', 'diversity_score']
        semantic_scores = [result['semantic_similarity'] for result in evaluation_summary['evaluation_results']]
        diversity_scores = [result['diversity_score'] for result in evaluation_summary['evaluation_results']]
        
        x = np.arange(len(semantic_scores))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, semantic_scores, width, label='Semantic Similarity', alpha=0.7)
        axes[0, 1].bar(x + width/2, diversity_scores, width, label='Diversity', alpha=0.7)
        axes[0, 1].set_title('Quality Dimensions Comparison')
        axes[0, 1].set_xlabel('Paraphrase Index')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        
        # 3. 품질 등급 분포
        quality_levels = [result['quality_level'] for result in evaluation_summary['evaluation_results']]
        level_counts = Counter(quality_levels)
        
        axes[1, 0].pie(level_counts.values(), labels=level_counts.keys(), autopct='%1.1f%%')
        axes[1, 0].set_title('Quality Level Distribution')
        
        # 4. 임계값 통과 여부
        passes = sum([result['passes_threshold'] for result in evaluation_summary['evaluation_results']])
        fails = len(evaluation_summary['evaluation_results']) - passes
        
        axes[1, 1].bar(['Pass', 'Fail'], [passes, fails], color=['green', 'red'], alpha=0.7)
        axes[1, 1].set_title('Quality Threshold Pass/Fail')
        axes[1, 1].set_ylabel('Count')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def print_detailed_report(self, evaluation_summary: Dict[str, Any]):
        """상세 평가 리포트 출력"""
        
        print("=" * 80)
        print("🔍 패러프레이즈 품질 평가 리포트")
        print("=" * 80)
        
        print(f"\n📝 원본 질문: {evaluation_summary['original_query']}")
        print(f"📊 평가된 패러프레이즈 수: {evaluation_summary['num_paraphrases']}")
        
        # 통계 요약
        stats = evaluation_summary['quality_statistics']
        print(f"\n📈 품질 통계:")
        print(f"  평균 의미유사도: {stats['avg_semantic_similarity']:.3f}")
        print(f"  평균 다양성점수: {stats['avg_diversity']:.3f}")
        print(f"  평균 언어품질: {stats['avg_linguistic_quality']:.3f}")
        print(f"  평균 종합점수: {stats['avg_overall_score']:.3f}")
        
        # 품질 분포
        dist = evaluation_summary['quality_distribution']
        print(f"\n🎯 품질 분포:")
        print(f"  고품질: {dist['high_quality']}개")
        print(f"  중품질: {dist['medium_quality']}개")
        print(f"  저품질: {dist['low_quality']}개")
        
        # 개별 패러프레이즈 평가
        print(f"\n📋 개별 패러프레이즈 평가:")
        for i, result in enumerate(evaluation_summary['evaluation_results']):
            status = "✅" if result['passes_threshold'] else "❌"
            print(f"\n  {i+1}. {status} {result['paraphrase']}")
            print(f"     종합점수: {result['overall_score']:.3f} ({result['quality_level']})")
            print(f"     의미유사도: {result['semantic_similarity']:.3f}")
            print(f"     다양성: {result['diversity_score']:.3f}")
            if 'overall_linguistic' in result['linguistic_quality']:
                print(f"     언어품질: {result['linguistic_quality']['overall_linguistic']:.3f}")
        
        # 권장사항
        print(f"\n💡 개선 권장사항:")
        for rec in evaluation_summary['recommendations']:
            print(f"  • {rec}")
        
        print("\n" + "=" * 80) 
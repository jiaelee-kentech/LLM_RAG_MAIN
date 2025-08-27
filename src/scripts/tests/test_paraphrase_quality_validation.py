"""
패러프레이즈 품질 검증 시스템 테스트
다차원적 품질 평가 메커니즘 시연 및 실험
"""

import sys
import os
import json
import time
from typing import List, Dict, Any

# Add src to path
sys.path.append('src')

from modules.llm_factory import LLMFactory
from modules.paraphrase_evaluator import ParaphraseQualityEvaluator


def test_quality_validation_comprehensive():
    """종합적 품질 검증 테스트"""
    
    print("🔍 패러프레이즈 품질 검증 시스템 테스트")
    print("="*80)
    
    # 품질 평가기 초기화
    evaluator = ParaphraseQualityEvaluator()
    
    # 다양한 품질 수준의 패러프레이즈 예시들
    test_cases = [
        {
            "original": "What are the historical roots of Western classical music?",
            "paraphrases": [
                # 고품질 패러프레이즈
                "What historical foundations does Western classical music have?",
                "From which historical periods did Western classical music originate?",
                "How did Western classical music develop throughout history?",
                
                # 중품질 패러프레이즈  
                "What are the origins of Western classical music?",
                "Tell me about the history of Western classical music",
                
                # 저품질 패러프레이즈
                "What are the historical roots of Western classical music?",  # 동일
                "What is music?",  # 의미 변질
                "Historical Western classical music roots what are?",  # 문법 오류
            ],
            "expected_quality": "Mixed - High to Low quality examples"
        },
        {
            "original": "How does artificial intelligence work?",
            "paraphrases": [
                # 다양한 접근법
                "What are the underlying mechanisms of artificial intelligence?",
                "Can you explain the operational principles of AI systems?",
                "How do AI algorithms process information?",
                "What makes artificial intelligence function?",
            ],
            "expected_quality": "Consistently High quality"
        },
        {
            "original": "What is machine learning?",
            "paraphrases": [
                # 의미 보존 vs 다양성 트레이드오프 테스트
                "Can you define machine learning?",  # 높은 의미 유사도
                "What does the term machine learning mean?",  # 중간 의미 유사도  
                "How do computers learn from data automatically?",  # 낮은 의미 유사도, 높은 다양성
            ],
            "expected_quality": "Testing semantic similarity vs diversity trade-off"
        }
    ]
    
    for i, test_case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"테스트 케이스 {i+1}: {test_case['original']}")
        print(f"예상 품질: {test_case['expected_quality']}")
        print('='*60)
        
        # 품질 평가 실행
        evaluation = evaluator.evaluate_comprehensive_quality(
            test_case['original'], 
            test_case['paraphrases']
        )
        
        # 상세 리포트 출력
        evaluator.print_detailed_report(evaluation)
        
        # 주요 인사이트 분석
        analyze_evaluation_insights(test_case, evaluation)
        
        if i < len(test_cases) - 1:
            input("\nPress Enter to continue to next test case...")


def test_problematic_paraphrases():
    """문제가 있는 패러프레이즈들 특별 테스트"""
    
    print("\n\n🚨 문제 패러프레이즈 특별 분석")
    print("="*80)
    
    evaluator = ParaphraseQualityEvaluator()
    
    # 이전 실험에서 문제가 되었던 실제 사례들
    problematic_cases = [
        {
            "original": "What are the historical roots of Western classical music?",
            "good_paraphrase": "What historical foundations does Western classical music have?",
            "bad_paraphrase": "What are the origins of Western classical music?",
            "issue": "좋은 패러프레이즈 vs 편향을 일으키는 패러프레이즈"
        },
        {
            "original": "What demographic changes occurred in Philadelphia?",
            "good_paraphrase": "How has Philadelphia's population composition evolved?", 
            "bad_paraphrase": "What population shifts happened in Philadelphia?",
            "issue": "다양성 부족 - 너무 유사한 의미"
        },
        {
            "original": "How does artificial intelligence work?",
            "good_paraphrase": "What are the underlying mechanisms of AI systems?",
            "bad_paraphrase": "How does AI work?",
            "issue": "단순 축약 - 정보 손실"
        }
    ]
    
    for i, case in enumerate(problematic_cases):
        print(f"\n사례 {i+1}: {case['issue']}")
        print(f"원본: {case['original']}")
        print("-" * 60)
        
        # 좋은 패러프레이즈와 나쁜 패러프레이즈 비교
        both_paraphrases = [case['good_paraphrase'], case['bad_paraphrase']]
        
        evaluation = evaluator.evaluate_comprehensive_quality(
            case['original'], 
            both_paraphrases
        )
        
        print("📊 품질 비교 결과:")
        for j, result in enumerate(evaluation['evaluation_results']):
            label = "좋은 예시" if j == 0 else "문제 예시"
            print(f"\n{label}: {result['paraphrase']}")
            print(f"  종합점수: {result['overall_score']:.3f}")
            print(f"  의미유사도: {result['semantic_similarity']:.3f}")
            print(f"  다양성점수: {result['diversity_score']:.3f}")
            print(f"  언어품질: {result['linguistic_quality']['overall_linguistic']:.3f}")
        
        # 차이점 분석
        good_score = evaluation['evaluation_results'][0]['overall_score']
        bad_score = evaluation['evaluation_results'][1]['overall_score']
        improvement = ((good_score - bad_score) / bad_score * 100) if bad_score > 0 else 0
        
        print(f"\n💡 품질 개선도: {improvement:.1f}%")
        print(f"분석: {case['issue']}")


def test_quality_thresholds():
    """품질 임계값 민감도 테스트"""
    
    print("\n\n⚖️ 품질 임계값 민감도 분석")
    print("="*80)
    
    # 다양한 임계값으로 테스트
    threshold_configs = [
        {'semantic_similarity': 0.6, 'diversity_minimum': 0.1, 'overall_quality': 0.5},
        {'semantic_similarity': 0.75, 'diversity_minimum': 0.2, 'overall_quality': 0.65},
        {'semantic_similarity': 0.85, 'diversity_minimum': 0.3, 'overall_quality': 0.75}
    ]
    
    test_question = "What demographic changes occurred in Philadelphia during the last decade?"
    test_paraphrases = [
        "What population changes happened in Philadelphia in recent years?",
        "How has Philadelphia's demographics shifted over the past decade?", 
        "What are the recent demographic trends in Philadelphia?",
        "Can you describe Philadelphia's population changes?"
    ]
    
    print(f"테스트 질문: {test_question}")
    print("패러프레이즈들:")
    for i, para in enumerate(test_paraphrases):
        print(f"  {i+1}. {para}")
    
    print("\n임계값별 평가 결과:")
    
    for i, thresholds in enumerate(threshold_configs):
        print(f"\n{'='*40}")
        print(f"임계값 설정 {i+1}:")
        print(f"  의미유사도: {thresholds['semantic_similarity']}")
        print(f"  다양성: {thresholds['diversity_minimum']}")
        print(f"  종합품질: {thresholds['overall_quality']}")
        print('='*40)
        
        # 임계값 적용한 평가기 생성
        evaluator = ParaphraseQualityEvaluator()
        evaluator.thresholds.update(thresholds)
        
        evaluation = evaluator.evaluate_comprehensive_quality(test_question, test_paraphrases)
        
        # 결과 요약
        stats = evaluation['quality_statistics']
        dist = evaluation['quality_distribution']
        
        print(f"평균 종합점수: {stats['avg_overall_score']:.3f}")
        print(f"고품질 패러프레이즈: {dist['high_quality']}/{len(test_paraphrases)}")
        print(f"통과율: {dist['high_quality']/len(test_paraphrases)*100:.1f}%")


def test_retrieval_impact_simulation():
    """검색 영향도 시뮬레이션"""
    
    print("\n\n🔍 검색 영향도 시뮬레이션")
    print("="*80)
    
    # 가상의 문서 컬렉션 (SQuAD 스타일)
    mock_documents = [
        "Philadelphia is the largest city in Pennsylvania and experienced significant demographic changes during the 2010s.",
        "The population of Philadelphia shifted dramatically over the last decade with increasing diversity.",
        "Western classical music has its historical roots in ancient Greek and Roman musical traditions.",
        "The origins of classical music can be traced back to medieval church music and Renaissance compositions.",
        "Artificial intelligence systems work by processing data through neural networks and machine learning algorithms.",
        "Machine learning is a subset of AI that enables computers to learn from data without explicit programming."
    ]
    
    evaluator = ParaphraseQualityEvaluator()
    
    test_cases = [
        {
            "original": "What demographic changes occurred in Philadelphia?",
            "paraphrases": [
                "What population shifts happened in Philadelphia?",
                "How has Philadelphia's demographics evolved?",
                "What are the recent population trends in Philadelphia?"
            ]
        },
        {
            "original": "What are the historical roots of Western classical music?", 
            "paraphrases": [
                "What are the origins of Western classical music?",
                "How did Western classical music develop historically?",
                "What historical foundations does classical music have?"
            ]
        }
    ]
    
    for case in test_cases:
        print(f"\n질문: {case['original']}")
        print("패러프레이즈별 문서 검색 시뮬레이션:")
        
        # 간단한 키워드 매칭으로 검색 시뮬레이션
        original_matches = simulate_document_retrieval(case['original'], mock_documents)
        print(f"\n원본 검색 결과: {len(original_matches)}개 매칭")
        
        for i, paraphrase in enumerate(case['paraphrases']):
            para_matches = simulate_document_retrieval(paraphrase, mock_documents)
            overlap = len(set(original_matches).intersection(set(para_matches)))
            diversity = len(para_matches) - overlap
            
            print(f"\n  {i+1}. {paraphrase}")
            print(f"     검색된 문서: {len(para_matches)}개")
            print(f"     원본과 겹침: {overlap}개")
            print(f"     새로운 문서: {diversity}개")
            
            if diversity > 0:
                print(f"     다양성 기여: ✅")
            else:
                print(f"     다양성 기여: ❌")


def simulate_document_retrieval(query: str, documents: List[str], top_k: int = 3) -> List[int]:
    """간단한 키워드 기반 문서 검색 시뮬레이션"""
    query_words = set(query.lower().split())
    
    doc_scores = []
    for i, doc in enumerate(documents):
        doc_words = set(doc.lower().split())
        score = len(query_words.intersection(doc_words))
        doc_scores.append((i, score))
    
    # 점수순 정렬
    doc_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 상위 k개 문서 인덱스 반환 (점수가 0보다 큰 것만)
    return [idx for idx, score in doc_scores[:top_k] if score > 0]


def analyze_evaluation_insights(test_case: Dict, evaluation: Dict[str, Any]):
    """평가 결과 인사이트 분석"""
    
    print(f"\n🔍 평가 인사이트 분석:")
    
    stats = evaluation['quality_statistics']
    results = evaluation['evaluation_results']
    
    # 최고/최저 품질 패러프레이즈 식별
    best_idx = max(range(len(results)), key=lambda i: results[i]['overall_score'])
    worst_idx = min(range(len(results)), key=lambda i: results[i]['overall_score'])
    
    print(f"  🏆 최고 품질: {results[best_idx]['paraphrase']}")
    print(f"      점수: {results[best_idx]['overall_score']:.3f}")
    
    print(f"  ⚠️  최저 품질: {results[worst_idx]['paraphrase']}")
    print(f"      점수: {results[worst_idx]['overall_score']:.3f}")
    
    # 품질 요인 분석
    semantic_range = max(r['semantic_similarity'] for r in results) - min(r['semantic_similarity'] for r in results)
    diversity_range = max(r['diversity_score'] for r in results) - min(r['diversity_score'] for r in results)
    
    print(f"  📊 의미유사도 편차: {semantic_range:.3f}")
    print(f"  📊 다양성 편차: {diversity_range:.3f}")
    
    # 임계값 통과율
    pass_rate = sum(1 for r in results if r['passes_threshold']) / len(results) * 100
    print(f"  ✅ 품질 통과율: {pass_rate:.1f}%")


def demonstrate_quality_improvement_process():
    """품질 개선 프로세스 시연"""
    
    print("\n\n🔧 품질 개선 프로세스 시연")
    print("="*80)
    
    evaluator = ParaphraseQualityEvaluator()
    
    original = "How does machine learning work?"
    
    # 1차 시도 (저품질)
    first_attempt = [
        "How does ML work?",  # 축약
        "What is machine learning?",  # 의미 변경
        "How does machine learning work?"  # 동일
    ]
    
    print("1차 시도 (저품질 패러프레이즈):")
    eval1 = evaluator.evaluate_comprehensive_quality(original, first_attempt)
    
    for i, result in enumerate(eval1['evaluation_results']):
        print(f"  {i+1}. {result['paraphrase']} (점수: {result['overall_score']:.3f})")
    
    print(f"평균 점수: {eval1['quality_statistics']['avg_overall_score']:.3f}")
    print("권장사항:", ", ".join(eval1['recommendations']))
    
    # 2차 시도 (개선)
    second_attempt = [
        "What are the underlying mechanisms of machine learning?",
        "How do ML algorithms process and learn from data?", 
        "Can you explain the operational principles of machine learning systems?"
    ]
    
    print(f"\n2차 시도 (개선된 패러프레이즈):")
    eval2 = evaluator.evaluate_comprehensive_quality(original, second_attempt)
    
    for i, result in enumerate(eval2['evaluation_results']):
        print(f"  {i+1}. {result['paraphrase']} (점수: {result['overall_score']:.3f})")
    
    print(f"평균 점수: {eval2['quality_statistics']['avg_overall_score']:.3f}")
    print("권장사항:", ", ".join(eval2['recommendations']))
    
    # 개선도 계산
    improvement = ((eval2['quality_statistics']['avg_overall_score'] - 
                   eval1['quality_statistics']['avg_overall_score']) / 
                   eval1['quality_statistics']['avg_overall_score'] * 100)
    
    print(f"\n📈 품질 개선도: {improvement:.1f}%")


def main():
    """메인 실행 함수"""
    
    print("🔬 패러프레이즈 품질 검증 시스템 종합 테스트")
    print("Comprehensive Paraphrase Quality Validation System Test")
    print("="*100)
    
    try:
        # 1. 종합적 품질 검증 테스트
        test_quality_validation_comprehensive()
        
        # 2. 문제 패러프레이즈 분석
        test_problematic_paraphrases()
        
        # 3. 임계값 민감도 테스트
        test_quality_thresholds()
        
        # 4. 검색 영향도 시뮬레이션
        test_retrieval_impact_simulation()
        
        # 5. 품질 개선 프로세스 시연
        demonstrate_quality_improvement_process()
        
        print(f"\n✅ 모든 품질 검증 테스트 완료!")
        print(f"📊 패러프레이즈 품질 평가 시스템이 정상적으로 작동합니다.")
        
    except Exception as e:
        print(f"❌ 테스트 실행 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 
"""
고급 패러프레이즈 기법 테스트 및 비교
기존 방법 vs 개선된 방법 성능 비교
"""

import sys
import os
import json
import time
from typing import List, Dict, Any

# Add src to path
sys.path.append('src')

from modules.llm_factory import LLMFactory
from modules.advanced_paraphrase import AdvancedParaphraser


def test_paraphrase_quality():
    """패러프레이즈 품질 테스트"""
    
    print("🚀 고급 패러프레이즈 기법 테스트")
    print("="*80)
    
    # LLM 초기화
    llm_provider = LLMFactory.create_provider('openai')
    
    # 고급 패러프레이저 초기화
    advanced_paraphraser = AdvancedParaphraser(
        llm_provider=llm_provider,
        similarity_threshold=0.75,
        diversity_threshold=0.8
    )
    
    # 테스트 질문들 (이전 실험에서 문제가 되었던 질문들 포함)
    test_questions = [
        "What are the historical roots of Western classical music?",
        "What demographic changes occurred in Philadelphia during the last decade?",
        "How does artificial intelligence work?",
        "What is machine learning?",
        "Explain neural networks in simple terms"
    ]
    
    for i, question in enumerate(test_questions):
        print(f"\n📝 테스트 질문 {i+1}: {question}")
        print("-" * 60)
        
        # 1. 기존 방법 (단순 패러프레이즈)
        print("\n🔵 기존 방법:")
        basic_paraphrases = generate_basic_paraphrases(llm_provider, question, 3)
        for j, para in enumerate(basic_paraphrases):
            print(f"  {j+1}. {para}")
        
        # 2. 개선된 방법 (전략적 패러프레이즈)
        print("\n🟢 개선된 방법:")
        try:
            advanced_analysis = advanced_paraphraser.analyze_paraphrase_quality(question, 3)
            
            print(f"  질문 유형: {advanced_analysis['question_type']}")
            print(f"  생성된 패러프레이즈 수: {advanced_analysis['num_generated']}")
            
            for j, para_data in enumerate(advanced_analysis['paraphrases'][1:]):  # 원본 제외
                print(f"  {j+1}. {para_data['text']}")
                print(f"     전략: {para_data['strategy']}")
                print(f"     품질점수: {para_data['quality_score']:.3f}")
                print(f"     의미유사도: {para_data['semantic_similarity']:.3f}")
                if 'diversity_score' in para_data:
                    print(f"     다양성점수: {para_data['diversity_score']:.3f}")
            
            # 품질 요약
            quality_summary = advanced_analysis['quality_summary']
            print(f"\n📊 품질 요약:")
            print(f"  평균 의미유사도: {quality_summary['avg_semantic_similarity']:.3f}")
            print(f"  평균 다양성점수: {quality_summary['avg_diversity_score']:.3f}")
            print(f"  평균 종합점수: {quality_summary['avg_overall_score']:.3f}")
            
        except Exception as e:
            print(f"  ❌ 고급 패러프레이즈 생성 실패: {e}")
        
        if i < len(test_questions) - 1:
            print("\n" + "="*80)


def generate_basic_paraphrases(llm_provider, query: str, num_paraphrases: int = 3) -> List[str]:
    """기존의 단순한 패러프레이즈 생성 방법"""
    paraphrases = [query]  # 원본 포함
    
    for i in range(num_paraphrases - 1):
        prompt = f"""Rephrase this question to have the same meaning but different wording.
Make it diverse and capture different aspects of the question.

Original: {query}

Rephrased:"""
        
        try:
            paraphrase = llm_provider.generate(prompt, temperature=0.8, max_tokens=40)
            paraphrase = paraphrase.strip()
            if paraphrase and paraphrase != query:
                paraphrases.append(paraphrase)
        except:
            continue
    
    return paraphrases


def demonstrate_paraphrase_strategies():
    """다양한 패러프레이즈 전략 시연"""
    
    print("\n\n🎯 패러프레이즈 전략별 시연")
    print("="*80)
    
    llm_provider = LLMFactory.create_provider('openai')
    advanced_paraphraser = AdvancedParaphraser(llm_provider)
    
    test_question = "What are the historical roots of Western classical music?"
    
    print(f"원본 질문: {test_question}")
    print()
    
    strategies = ['syntactic', 'semantic', 'perspective', 'specificity', 'domain']
    
    for strategy in strategies:
        print(f"📌 {strategy.upper()} 전략:")
        try:
            result = advanced_paraphraser.generate_strategic_paraphrases(
                test_question, 
                num_paraphrases=2,
                strategies=[strategy]
            )
            
            for para_data in result[1:]:  # 원본 제외
                print(f"  → {para_data['text']}")
                print(f"    품질점수: {para_data['quality_score']:.3f}")
        except Exception as e:
            print(f"  ❌ 전략 실행 실패: {e}")
        print()


def analyze_problematic_cases():
    """문제가 되었던 사례들 심층 분석"""
    
    print("\n\n🔍 문제 사례 심층 분석")
    print("="*80)
    
    llm_provider = LLMFactory.create_provider('openai')
    advanced_paraphraser = AdvancedParaphraser(llm_provider)
    
    # 이전 실험에서 문제가 되었던 사례들
    problematic_cases = [
        {
            "original": "What are the historical roots of Western classical music?",
            "problematic_paraphrase": "What are the origins of Western classical music?",
            "issue": "origins라는 단어가 용어 정의 문서로 편향시킴"
        },
        {
            "original": "What demographic changes occurred in Philadelphia?",
            "problematic_paraphrase": "What population shifts happened in Philadelphia?", 
            "issue": "너무 유사한 의미로 검색 다양성 부족"
        }
    ]
    
    for i, case in enumerate(problematic_cases):
        print(f"\n사례 {i+1}: {case['original']}")
        print(f"문제 패러프레이즈: {case['problematic_paraphrase']}")
        print(f"문제점: {case['issue']}")
        print("-" * 60)
        
        # 개선된 방법으로 생성
        print("개선된 패러프레이즈:")
        try:
            analysis = advanced_paraphraser.analyze_paraphrase_quality(case['original'], 4)
            
            for j, para_data in enumerate(analysis['paraphrases'][1:]):
                print(f"  {j+1}. {para_data['text']}")
                print(f"     전략: {para_data['strategy']}, 점수: {para_data['quality_score']:.3f}")
        except Exception as e:
            print(f"  ❌ 분석 실패: {e}")
        
        print()


def provide_improvement_recommendations():
    """개선 권장사항 제시"""
    
    print("\n\n💡 패러프레이즈 품질 개선 권장사항")
    print("="*80)
    
    recommendations = [
        {
            "title": "1. 의미적 다양성 확보",
            "description": "단순한 동의어 교체가 아닌 다각도 관점에서 질문 재구성",
            "example": "원본: 'What causes rain?' → 개선: 'How does precipitation form in the atmosphere?'"
        },
        {
            "title": "2. 도메인 특화 용어 활용", 
            "description": "질문 도메인에 따라 전문 용어와 일반 용어를 적절히 혼용",
            "example": "역사 질문 → 'historical origins', 'historical background', 'development over time'"
        },
        {
            "title": "3. 구문 구조 다변화",
            "description": "의문문, 간접 의문문, 명사구 등 문법적 구조 변경",
            "example": "'What is X?' → 'Can you explain X?' → 'Tell me about X'"
        },
        {
            "title": "4. 추상화 수준 조정",
            "description": "구체적 질문을 일반화하거나 일반적 질문을 구체화",
            "example": "'Paris의 인구' → '프랑스 수도의 인구' → '유럽 주요 도시의 인구'"
        },
        {
            "title": "5. 품질 검증 필수",
            "description": "의미 보존과 다양성을 동시에 측정하여 품질 보장",
            "example": "의미 유사도 > 0.75, 다양성 점수 > 0.2 조건 만족"
        }
    ]
    
    for rec in recommendations:
        print(f"\n📋 {rec['title']}")
        print(f"   설명: {rec['description']}")
        print(f"   예시: {rec['example']}")
    
    print(f"\n🎯 핵심 원칙:")
    print(f"   • 의미 보존 (Semantic Preservation)")
    print(f"   • 어휘 다양성 (Lexical Diversity)")  
    print(f"   • 구문 변화 (Syntactic Variation)")
    print(f"   • 관점 다각화 (Perspective Diversification)")
    print(f"   • 품질 검증 (Quality Validation)")


def main():
    """메인 실행 함수"""
    
    print("🎨 고급 패러프레이즈 기법 종합 테스트")
    print("Advanced Paraphrasing Techniques for RAG Systems")
    print("="*100)
    
    try:
        # 1. 기본 품질 비교 테스트
        test_paraphrase_quality()
        
        # 2. 전략별 시연
        demonstrate_paraphrase_strategies()
        
        # 3. 문제 사례 분석
        analyze_problematic_cases()
        
        # 4. 개선 권장사항
        provide_improvement_recommendations()
        
        print(f"\n✅ 모든 테스트 완료!")
        print(f"📁 결과는 로그를 참조하세요.")
        
    except Exception as e:
        print(f"❌ 테스트 실행 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 
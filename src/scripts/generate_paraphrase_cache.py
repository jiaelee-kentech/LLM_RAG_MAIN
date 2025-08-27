#!/usr/bin/env python3
"""
Generate and Cache Paraphrases for Experiments

이 스크립트는 실험용 질문들에 대한 패러프레이즈를 미리 생성하여 캐시합니다.
- API 호출 횟수 감소
- 실험 시간 단축
- 재현 가능한 실험
"""

import os
import sys
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any
from tqdm import tqdm

# Add src to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.modules.llm_factory import LLMFactory
from src.modules.advanced_paraphrase import AdvancedParaphraser


class ParaphraseCacheGenerator:
    """패러프레이즈 캐시 생성기"""
    
    def __init__(self, 
                 llm_provider: str = "openai",
                 cache_dir: str = "data/paraphrase_cache"):
        self.llm_provider = LLMFactory.create_provider(llm_provider)
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # 생성기 초기화 (품질 평가 내장)
        self.generator = AdvancedParaphraser(
            llm_provider=self.llm_provider
        )
    
    def get_test_questions(self) -> Dict[str, List[Dict[str, str]]]:
        """각 데이터셋의 테스트 질문들 반환"""
        return {
            "squad": [
                {
                    "question": "What demographic changes occurred in Philadelphia during the last decade?",
                    "reference": "Philadelphia experienced a large shift in its age profile during the last decade"
                },
                {
                    "question": "What are the historical roots of Western classical music?",
                    "reference": "The roots of Western classical music ultimately lie in ancient Egyptian and Mesopotamian music"
                },
                {
                    "question": "What did Hayek suggest about private investment in the 1930s?",
                    "reference": "In 1932 Hayek suggested that private investment in the public markets was a better road to wealth"
                },
                {
                    "question": "What is the northernmost region of Northwestern Europe?",
                    "reference": "Northwestern Europe, or Northwest Europe, is a loosely defined region of Europe, overlapping Northern and Western Europe"
                },
                {
                    "question": "What field of study did Bertrand Russell make contributions to at the beginning of the 20th century?",
                    "reference": "At the beginning of the 20th century, Bertrand Russell and Alfred North Whitehead published Principia Mathematica"
                }
            ],
            "natural_questions": [
                {
                    "question": "Who wrote the novel To Kill a Mockingbird?",
                    "reference": "Harper Lee"
                },
                {
                    "question": "What is the speed of light in vacuum?",
                    "reference": "299,792,458 meters per second"
                },
                {
                    "question": "When was the Declaration of Independence signed?",
                    "reference": "July 4, 1776"
                }
            ],
            "trivia_qa": [
                {
                    "question": "Which planet is known as the Red Planet?",
                    "reference": "Mars"
                },
                {
                    "question": "Who painted the Mona Lisa?",
                    "reference": "Leonardo da Vinci"
                },
                {
                    "question": "What is the capital of Australia?",
                    "reference": "Canberra"
                }
            ]
        }
    
    def generate_paraphrases_for_question(self, 
                                        question: str, 
                                        num_paraphrases: int = 10) -> List[Dict[str, Any]]:
        """한 질문에 대한 패러프레이즈 생성 (품질 평가 포함)"""
        print(f"\n🔄 Generating paraphrases for: {question[:50]}...")
        
        try:
            # AdvancedParaphraser를 사용하여 전략적 패러프레이즈 생성
            paraphrase_data = self.generator.generate_strategic_paraphrases(
                query=question,
                num_paraphrases=num_paraphrases,
                strategies=['syntactic', 'semantic', 'perspective', 'specificity', 'domain']
            )
            
            # 원본 제외하고 패러프레이즈만 반환
            paraphrases = []
            for p in paraphrase_data[1:]:  # 첫 번째는 원본이므로 제외
                # AdvancedParaphraser의 내장 품질 평가 사용 (JSON 직렬화를 위해 float 변환)
                quality = {
                    'overall_score': float(p['quality_score']),
                    'semantic_similarity': float(p['semantic_similarity']),
                    'diversity_score': float(p.get('diversity_score', 0.5))
                }
                
                paraphrases.append({
                    'text': p['text'],
                    'strategy': p['strategy'],
                    'quality': quality,
                    'attempt': 1
                    # 'embedding' 필드는 NumPy 배열이므로 JSON 저장 시 제외
                })
                print(f"  ✅ Generated ({len(paraphrases)}/{num_paraphrases}): {p['text'][:60]}...")
                print(f"     Quality: {quality['overall_score']:.3f}, Strategy: {p['strategy']}")
            
            return paraphrases
            
        except Exception as e:
            print(f"  ⚠️ Error generating paraphrases: {e}")
            return []
    
    def generate_cache(self, num_paraphrases: int = 10):
        """모든 테스트 질문에 대한 패러프레이즈 캐시 생성"""
        print("🚀 Generating Paraphrase Cache")
        print("=" * 80)
        
        cache = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'num_paraphrases_per_question': num_paraphrases,
                'llm_provider': str(type(self.llm_provider).__name__),
                'quality_thresholds': {
                    'overall_score': 0.65,
                    'semantic_similarity': 0.75,
                    'diversity_score': 0.2
                }
            },
            'datasets': {}
        }
        
        test_questions = self.get_test_questions()
        total_questions = sum(len(questions) for questions in test_questions.values())
        
        with tqdm(total=total_questions, desc="Overall Progress") as pbar:
            for dataset, questions in test_questions.items():
                print(f"\n📊 Processing {dataset} dataset...")
                cache['datasets'][dataset] = []
                
                for q_data in questions:
                    question = q_data['question']
                    
                    # 패러프레이즈 생성
                    paraphrases = self.generate_paraphrases_for_question(
                        question, num_paraphrases
                    )
                    
                    # 캐시에 저장
                    cache_entry = {
                        'original_question': question,
                        'reference': q_data['reference'],
                        'paraphrases': paraphrases,
                        'statistics': {
                            'total_generated': len(paraphrases),
                            'avg_quality': float(sum(p['quality']['overall_score'] for p in paraphrases) / len(paraphrases)) if paraphrases else 0.0,
                            'strategies_used': list(set(p['strategy'] for p in paraphrases))
                        }
                    }
                    
                    cache['datasets'][dataset].append(cache_entry)
                    pbar.update(1)
        
        # 캐시 파일 저장
        cache_file = os.path.join(self.cache_dir, 'paraphrase_cache.json')
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ Cache saved to: {cache_file}")
        
        # 통계 출력
        self._print_statistics(cache)
        
        return cache_file
    
    def _print_statistics(self, cache: Dict[str, Any]):
        """캐시 생성 통계 출력"""
        print("\n📊 Cache Generation Statistics")
        print("=" * 80)
        
        total_paraphrases = 0
        total_questions = 0
        
        for dataset, entries in cache['datasets'].items():
            dataset_paraphrases = sum(entry['statistics']['total_generated'] for entry in entries)
            dataset_questions = len(entries)
            total_paraphrases += dataset_paraphrases
            total_questions += dataset_questions
            
            print(f"\n{dataset}:")
            print(f"  Questions: {dataset_questions}")
            print(f"  Total paraphrases: {dataset_paraphrases}")
            print(f"  Avg paraphrases per question: {dataset_paraphrases/dataset_questions:.1f}")
            
            # 전략 사용 통계
            all_strategies = []
            for entry in entries:
                all_strategies.extend(entry['statistics']['strategies_used'])
            
            from collections import Counter
            strategy_counts = Counter(all_strategies)
            print(f"  Most used strategies:")
            for strategy, count in strategy_counts.most_common(5):
                print(f"    - {strategy}: {count} times")
        
        print(f"\n📈 Total Summary:")
        print(f"  Total questions: {total_questions}")
        print(f"  Total paraphrases: {total_paraphrases}")
        print(f"  Average paraphrases per question: {total_paraphrases/total_questions:.1f}")
    
    def load_cache(self) -> Dict[str, Any]:
        """캐시 파일 로드"""
        cache_file = os.path.join(self.cache_dir, 'paraphrase_cache.json')
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def validate_cache(self):
        """캐시된 패러프레이즈 품질 재검증"""
        cache = self.load_cache()
        if not cache:
            print("❌ No cache found!")
            return
        
        print("🔍 Validating cached paraphrases...")
        
        for dataset, entries in cache['datasets'].items():
            print(f"\n📊 {dataset}:")
            
            for entry in entries:
                question = entry['original_question']
                paraphrases = entry['paraphrases']
                
                print(f"\n  Question: {question[:60]}...")
                print(f"  Paraphrases: {len(paraphrases)}")
                
                # 품질 재검증
                low_quality = []
                for p in paraphrases:
                    if p['quality']['overall_score'] < 0.65:
                        low_quality.append(p)
                
                if low_quality:
                    print(f"  ⚠️ Low quality paraphrases: {len(low_quality)}")
                else:
                    print(f"  ✅ All paraphrases meet quality standards")


def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description="Generate Paraphrase Cache")
    parser.add_argument("--num-paraphrases", type=int, default=10,
                       help="Number of paraphrases per question")
    parser.add_argument("--llm-provider", default="openai",
                       choices=["openai", "gemini", "claude"],
                       help="LLM provider to use")
    parser.add_argument("--validate", action="store_true",
                       help="Validate existing cache instead of generating")
    parser.add_argument("--cache-dir", default="data/paraphrase_cache",
                       help="Cache directory")
    
    args = parser.parse_args()
    
    generator = ParaphraseCacheGenerator(
        llm_provider=args.llm_provider,
        cache_dir=args.cache_dir
    )
    
    if args.validate:
        generator.validate_cache()
    else:
        generator.generate_cache(num_paraphrases=args.num_paraphrases)


if __name__ == "__main__":
    main() 
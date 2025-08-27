# 패러프레이즈 품질 검증 시스템 통합 가이드

## 개요
프로젝트에 고급 패러프레이즈 품질 검증 시스템이 구축되어 있으나, 데이터 누출 문제 해결이 우선되어야 합니다.

## 구현된 시스템

### 1. 패러프레이즈 평가 모듈
**위치**: `src/modules/paraphrase_evaluator.py`

**주요 기능**:
- 5가지 품질 차원 평가
  - 의미적 유사도 (≥0.75)
  - 다양성 점수 (≥0.2)
  - 언어적 품질 (≥0.6)
  - 도메인 적합성
  - 종합 점수 (≥0.65)

### 2. 고급 패러프레이즈 생성기
**위치**: `src/modules/advanced_paraphrase.py`

**특징**:
- 전략적 패러프레이즈 생성
- 품질 검증 통합
- 다양성 보장

### 3. 품질 평가기
**위치**: `src/modules/paraphrase_quality_evaluator.py`

**기능**:
- 종합적 품질 분석
- 시각화 도구
- 통계 리포트

## 통합 방법

### 1. UnifiedExperimentSystem에 통합

```python
# src/scripts/unified_experiment_system.py에 추가

from src.modules.paraphrase_evaluator import ParaphraseEvaluator
from src.modules.advanced_paraphrase import AdvancedParaphraser

class UnifiedExperimentSystem:
    def __init__(self, ...):
        # 기존 초기화 코드
        ...
        
        # 패러프레이즈 품질 검증 추가
        self.paraphrase_evaluator = ParaphraseEvaluator()
        self.advanced_paraphraser = AdvancedParaphraser(
            llm_provider=self.llm_provider
        )
```

### 2. ProposedRAG 시스템 개선

```python
# generate_diverse_paraphrases 메서드 교체
def generate_diverse_paraphrases(self, query: str) -> List[str]:
    """고급 패러프레이즈 생성 (품질 검증 포함)"""
    return self.advanced_paraphraser.get_best_paraphrases(
        query=query,
        num_paraphrases=self.num_paraphrases
    )
```

## 실행 순서

### 1단계: 데이터 무결성 확보 (필수)
```bash
# 클린 인덱스 재구축
./rebuild_clean_index.sh
```

### 2단계: 패러프레이즈 품질 테스트
```bash
# 품질 검증 시스템 테스트
python src/scripts/tests/test_paraphrase_quality_validation.py
```

### 3단계: 통합 실험 실행
```bash
# 품질 검증이 적용된 실험
./run_unified_experiment.sh
```

## 기대 효과

### 품질 개선
- **이전**: 단순 변형, 의미 손실
- **이후**: 의미 보존, 다양성 확보

### 성능 영향
- 검색 정확도 향상
- 노이즈 감소
- 일관된 품질 보장

## 주의사항

1. **데이터 누출 해결 우선**
   - 클린 인덱스 없이는 개선 효과 측정 불가
   - 반드시 `rebuild_clean_index.sh` 실행 후 진행

2. **계산 비용**
   - 품질 검증으로 지연 시간 증가
   - 트레이드오프 고려 필요

3. **임계값 조정**
   - 도메인별 최적 임계값 상이
   - 실험을 통한 튜닝 필요

## 향후 개선 방향

1. **실시간 품질 모니터링**
   - 대시보드 구축
   - 품질 메트릭 추적

2. **적응형 임계값**
   - 쿼리 타입별 동적 조정
   - 학습 기반 최적화

3. **멀티모달 확장**
   - 이미지 쿼리 지원
   - 크로스모달 패러프레이즈 
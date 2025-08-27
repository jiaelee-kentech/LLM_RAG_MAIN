# 패러프레이즈 캐시 시스템 가이드

## 개요
패러프레이즈 캐시 시스템은 실험 시간을 크게 단축하고 API 비용을 절감하는 솔루션입니다.

## 주요 이점

### 1. 실험 시간 단축
- **이전**: 매 실험마다 API 호출로 패러프레이즈 생성 (느림)
- **이후**: 사전 생성된 패러프레이즈 사용 (빠름)
- **속도 향상**: 약 5-10배 빠른 실험 가능

### 2. API 비용 절감
- 한 번 생성 후 무제한 재사용
- 테스트 질문당 10개 패러프레이즈 × 11개 질문 = 110회 API 호출 절약

### 3. 재현성 보장
- 동일한 패러프레이즈로 일관된 실험
- 결과 비교가 공정하고 신뢰할 수 있음

## 사용 방법

### 1단계: 캐시 생성 (한 번만)
```bash
# 기본 설정으로 캐시 생성
./generate_paraphrase_cache.sh

# 커스텀 설정
./generate_paraphrase_cache.sh --num-paraphrases 15 --llm-provider openai
```

### 2단계: 실험 실행
```bash
# 캐시가 자동으로 사용됨
./run_unified_experiment.sh
```

### 캐시 검증
```bash
# 캐시 품질 확인
./generate_paraphrase_cache.sh --validate
```

## 캐시 구조

```json
{
  "metadata": {
    "generated_at": "2024-01-15T10:30:00",
    "num_paraphrases_per_question": 10,
    "quality_thresholds": {
      "overall_score": 0.65,
      "semantic_similarity": 0.75,
      "diversity_score": 0.2
    }
  },
  "datasets": {
    "squad": [
      {
        "original_question": "What demographic changes...",
        "paraphrases": [
          {
            "text": "How did Philadelphia's population...",
            "strategy": "restructure",
            "quality": {
              "overall_score": 0.82,
              "semantic_similarity": 0.89,
              "diversity_score": 0.31
            }
          }
        ]
      }
    ]
  }
}
```

## 캐시 전략

### 다양한 패러프레이즈 전략
1. **synonyms**: 동의어 치환
2. **restructure**: 문장 구조 변경
3. **simplify**: 단순화
4. **elaborate**: 상세화
5. **formal/casual**: 문체 변경
6. **question_type**: 질문 유형 변경
7. **focus_shift**: 초점 이동
8. **generalize/specify**: 일반화/구체화

### 품질 보장
- 의미적 유사도 ≥ 0.75
- 다양성 점수 ≥ 0.2
- 종합 품질 ≥ 0.65
- 중복 제거 (유사도 > 0.95)

## 성능 비교

### 캐시 없이 실험
```
Vanilla RAG: ~30초/질문
Proposed RAG: ~50초/질문 (패러프레이즈 생성 포함)
총 실험 시간: ~10분
```

### 캐시 사용 시
```
Vanilla RAG: ~3초/질문 (변화 없음)
Proposed RAG: ~8초/질문 (캐시에서 로드)
총 실험 시간: ~2분
```

## 주의사항

1. **첫 생성 시 API 비용**
   - 약 110회 API 호출 필요
   - OpenAI 기준 약 $0.50-1.00

2. **캐시 파일 관리**
   - 위치: `data/paraphrase_cache/paraphrase_cache.json`
   - Git에 커밋하여 팀원과 공유 가능

3. **새 질문 추가 시**
   - 캐시 재생성 필요
   - 또는 실시간 폴백 사용

## 통계 확인

실험 후 캐시 사용 통계:
```
💾 Cache Statistics:
   Cache hits: 11
   Cache misses: 0
   Hit rate: 100.0%
```

## 문제 해결

### 캐시를 찾을 수 없음
```bash
# 캐시 생성
./generate_paraphrase_cache.sh
```

### API 키 오류
```bash
export OPENAI_API_KEY='your-api-key'
```

### 품질이 낮은 패러프레이즈
```bash
# 검증 실행
./generate_paraphrase_cache.sh --validate

# 재생성 (더 많은 시도)
./generate_paraphrase_cache.sh --num-paraphrases 15
```

## 향후 개선 방향

1. **증분 캐시 업데이트**
   - 새 질문만 추가 생성

2. **다중 모델 캐시**
   - 여러 LLM의 패러프레이즈 저장

3. **자동 품질 개선**
   - 낮은 품질 패러프레이즈 자동 재생성 
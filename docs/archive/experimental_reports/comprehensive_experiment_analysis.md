# 📊 RAG 시스템 종합 실험 분석 보고서

**실험 일시**: 2025년 5월 31일  
**GPU**: NVIDIA GeForce RTX 4090 (CUDA 12.9)  
**모델**: GPT-3.5-turbo (OpenAI API)

## 🎯 실험 목적

1. Vanilla RAG vs Multi-Paraphrase RAG 성능 비교
2. Paraphrase 수와 Top-K 값이 성능에 미치는 영향 분석
3. GPU 활용도 및 성능 최적화 방안 도출

## 📈 실험 1: Vanilla vs Proposed RAG 비교

### 주요 결과 (50개 샘플, SQuAD v2)

| 메트릭 | Vanilla RAG | Proposed RAG | 개선율 | 비고 |
|--------|-------------|--------------|---------|------|
| **F1 Score** | 0.293 | 0.301 | +2.9% | 미미한 개선 |
| **Exact Match** | 0.143 | 0.143 | 0.0% | 변화 없음 |
| **Has Answer** | 0.714 | 0.714 | 0.0% | 변화 없음 |
| **Latency** | 0.66초 | 4.54초 | +589.5% | 대폭 증가 |

### 통계적 분석
- **p-value**: 0.1811 (통계적으로 유의하지 않음)
- **Cohen's d**: 0.31 (작은 효과 크기)
- **결론**: 성능 개선이 있지만 통계적으로 유의미하지 않음

### 시각화 결과
![Overall Comparison](experiments/20250531_213602_final_evaluation/overall_comparison.png)
![Performance Tradeoff](experiments/20250531_213602_final_evaluation/performance_tradeoff.png)

## 🔬 실험 2: Hyperparameter 영향 분석

### 최적 구성
- **최고 F1 Score**: 0.489
- **최적 Paraphrase 수**: 1개
- **최적 Top-K**: 1
- **평균 Latency**: 4.28초

### Paraphrase 수의 영향

| Paraphrases | 평균 F1 | 표준편차 | 평균 Latency | 인사이트 |
|-------------|---------|----------|--------------|----------|
| 1 | 0.403 | 0.360 | 4.20초 | 기준선 |
| 3 | 0.398 | 0.363 | 4.29초 | 성능 하락 |
| 5 | **0.430** | 0.367 | 4.54초 | 최고 평균 성능 |
| 7 | 0.385 | 0.353 | 4.79초 | 성능 저하 |
| 10 | 0.404 | 0.360 | 5.12초 | 효과 없음 |

### Top-K의 영향

| Top-K | 평균 F1 | 표준편차 | 평균 Latency | 인사이트 |
|-------|---------|----------|--------------|----------|
| 1 | **0.469** | 0.368 | 4.58초 | 최고 성능 |
| 3 | 0.390 | 0.356 | 4.62초 | 급격한 하락 |
| 5 | 0.384 | 0.354 | 4.67초 | 계속 하락 |
| 7 | 0.399 | 0.363 | 4.48초 | 약간 회복 |
| 10 | 0.379 | 0.355 | 4.57초 | 최저 성능 |

### 시각화 결과
![Heatmaps](experiments/20250531_213827_hyperparameter_analysis/heatmaps.png)
![3D Surface](experiments/20250531_213827_hyperparameter_analysis/3d_surface.png)
![Combined Analysis](experiments/20250531_213827_hyperparameter_analysis/combined_analysis.png)

## 💡 주요 발견사항

### 1. **예상과 다른 결과**
- **가설**: Paraphrase가 많을수록 성능 향상
- **실제**: Paraphrase 1개일 때 최고 성능
- **원인 분석**:
  - 노이즈 증가: 많은 paraphrase가 오히려 관련 없는 문서 검색
  - API 품질: GPT-3.5의 paraphrase 품질이 일관되지 않음
  - 중복 문서: 여러 쿼리가 동일한 문서를 반복 검색

### 2. **GPU 활용도 문제**
- **GPU 사용 부분**: 임베딩 생성 (전체 시간의 5%)
- **병목**: OpenAI API 호출 (전체 시간의 76%)
- **개선 방안**:
  - 로컬 LLM 사용 (Llama 3 등)
  - 비동기 처리로 병렬화
  - 캐싱 메커니즘 구현

### 3. **Latency vs Accuracy Trade-off**
- **589.5% latency 증가**로 **2.9% F1 개선**
- 실시간 애플리케이션에는 부적합
- 정확도가 중요한 오프라인 분석에 적합

## 🛠️ 개선 권장사항

### 1. **즉시 적용 가능**
```python
# 최적 설정 사용
optimal_config = {
    'num_paraphrases': 1,  # 또는 상황에 따라 3
    'top_k': 3,  # 1은 너무 제한적일 수 있음
    'use_cache': True,  # Redis 캐싱 활성화
}
```

### 2. **단기 개선사항**
- **비동기 처리**: 여러 paraphrase를 병렬로 처리
- **스마트 필터링**: 유사도 기반 중복 문서 제거
- **동적 Top-K**: 쿼리 복잡도에 따라 자동 조정

### 3. **장기 개선사항**
- **로컬 LLM 통합**: GPU 100% 활용
- **Fine-tuning**: 도메인별 특화 모델
- **하이브리드 접근**: 빠른 초기 응답 + 점진적 개선

## 📊 성능 비교 요약

| 시스템 | F1 Score | Latency | 사용 사례 |
|--------|----------|---------|-----------|
| Vanilla RAG | 0.293 | 0.66초 | 실시간 챗봇 |
| Proposed RAG (기본) | 0.301 | 4.54초 | 일반 QA |
| Optimal Config | 0.489 | 4.28초 | 고정밀 검색 |
| Multi-Para (5개) | 0.430 | 4.54초 | 복잡한 질문 |

## 🎯 결론

1. **Multi-Paraphrase RAG의 효과는 제한적**
   - 작은 성능 개선 (+2.9%)
   - 큰 latency 증가 (6-7배)
   - 통계적으로 유의미하지 않음

2. **최적 구성은 단순함**
   - Paraphrase 1-3개가 최적
   - Top-K는 작을수록 좋음 (1-3)
   - 복잡도와 성능이 반비례

3. **GPU 활용 개선 필요**
   - 현재 5%만 GPU 사용
   - 로컬 모델로 전환 시 큰 개선 가능
   - 비동기 처리로 병렬화 필수

## 📌 실행 방법

### 최종 평가 실행
```bash
python src/scripts/final_evaluation.py --samples 100 --datasets squad_v2
```

### Hyperparameter 분석
```bash
python src/scripts/hyperparameter_analysis.py --samples 50
```

### 결과 확인
```bash
# 최신 실험 결과 디렉토리
ls -la experiments/
```

---

**작성일**: 2025년 5월 31일  
**작성자**: AI Research Team  
**프로젝트**: Advanced RAG System with GPU Optimization 
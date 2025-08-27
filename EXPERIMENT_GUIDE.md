# 📚 LLM RAG 실험 가이드

**최종 업데이트**: 2025-06-30  
**버전**: 2.0

## 🎯 실험 개요

이 가이드는 Advanced Multi-Strategy RAG (AMS-RAG) 시스템의 실험을 수행하는 방법을 설명합니다. 특히 **Paraphrase 품질 검증**과 **실제 데이터셋 평가**에 중점을 둡니다.

## 🛠️ 사전 준비

### 1. 환경 설정

#### Python 환경
```bash
# Conda 환경 생성 (권장)
conda create -n rag_env python=3.10
conda activate rag_env
```

#### FAISS 설치 (중요!)

**⚠️ Apple Silicon (M1/M2) 사용자 필수 확인**
```bash
# ❌ 이렇게 하지 마세요 (세그멘테이션 폴트 발생)
pip install faiss-cpu

# ✅ 반드시 conda-forge 사용
conda install -c conda-forge faiss-cpu=1.9.0
```

**Linux/x86_64 사용자**
```bash
# pip 설치 가능
pip install faiss-cpu==1.8.0
```

#### 기타 의존성
```bash
pip install -r requirements.txt
```

### 2. 환경 변수 설정

`.env` 파일 생성:
```bash
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here  # 선택사항
GOOGLE_API_KEY=your_google_api_key_here       # 선택사항
```

### 3. FAISS 설치 확인

```bash
python -c "import faiss; print(f'FAISS version: {faiss.__version__}')"
```

## 📊 실험 종류

### 1. 빠른 비교 실험 (Quick Test)

5개 샘플로 빠른 테스트:
```bash
python src/experiments/final_rag_comparison_test.py
```

예상 결과:
```
Vanilla RAG: F1=0.589, EM=0.400, Latency=1.21s
Proposed Light: F1=0.949, EM=0.600, Latency=10.59s
```

### 2. 실제 데이터셋 평가 (Full Evaluation)

```bash
python src/experiments/real_evaluation_system.py \
    --datasets squad_v2 \
    --num_samples 100 \
    --output_dir experiments/real_eval
```

지원 데이터셋:
- `squad_v2`: SQuAD 2.0
- `ms_marco`: MS MARCO
- `natural_questions`: Natural Questions

### 3. Paraphrase 품질 검증

```bash
python src/scripts/tests/test_paraphrase_quality_validation.py
```

이 테스트는 다음을 검증합니다:
- 5차원 품질 평가 시스템
- 문제 있는 paraphrase 필터링
- 품질 임계값 민감도

### 4. 통합 실험 시스템

모든 구성을 한 번에 테스트:
```bash
./scripts/run_unified_experiment.sh
```

또는 Python으로:
```bash
python src/scripts/unified_experiment_system.py \
    --experiment_name "my_experiment" \
    --num_samples 50 \
    --datasets squad_v2 ms_marco
```

## 🔧 실험 구성 옵션

### RAG 시스템 구성

**Vanilla RAG** (베이스라인)
```python
config = {
    "system": "vanilla",
    "retriever_top_k": 5,
    "reranker_top_k": 3
}
```

**Proposed Light** (빠른 응답)
```python
config = {
    "system": "proposed",
    "num_paraphrases": 2,
    "num_generations": 1,
    "retriever_top_k": 10,
    "enable_voting": False
}
```

**Proposed Standard** (균형)
```python
config = {
    "system": "proposed",
    "num_paraphrases": 3,
    "num_generations": 2,
    "retriever_top_k": 20,
    "enable_voting": True
}
```

**Proposed Heavy** (최고 성능)
```python
config = {
    "system": "proposed",
    "num_paraphrases": 5,
    "num_generations": 3,
    "retriever_top_k": 30,
    "enable_voting": True,
    "enable_query_decomposition": True
}
```

## 📈 실험 결과 분석

### 1. 결과 위치

실험 결과는 다음 위치에 저장됩니다:
```
experiments/
├── [날짜]_[시간]_[실험명]/
│   ├── results.json        # 원시 결과
│   ├── summary.md          # 요약 보고서
│   ├── metrics.csv         # 평가 메트릭
│   └── logs/               # 상세 로그
```

### 2. 결과 시각화

```python
from src.utils.result_analyzer import ResultAnalyzer

analyzer = ResultAnalyzer("experiments/latest")
analyzer.plot_performance_comparison()
analyzer.generate_report()
```

### 3. 주요 메트릭

- **F1 Score**: 정확도와 재현율의 조화 평균
- **Exact Match**: 정확히 일치하는 답변 비율
- **Latency**: 평균 응답 시간
- **Cost**: API 호출 비용 (토큰 기준)

## 🚨 일반적인 문제 해결

### 1. FAISS 세그멘테이션 폴트

**증상**: 
```
Segmentation fault: 11
```

**해결**:
```bash
# pip 제거
pip uninstall faiss-cpu

# conda로 재설치
conda install -c conda-forge faiss-cpu=1.9.0
```

### 2. 메모리 부족

**증상**:
```
RuntimeError: CUDA out of memory
```

**해결**:
- 배치 크기 감소
- `retriever_top_k` 값 감소
- CPU 모드 사용

### 3. API 속도 제한

**증상**:
```
RateLimitError: Rate limit exceeded
```

**해결**:
```python
# 설정에서 조정
config = {
    "api_retry_delay": 2.0,  # 재시도 지연
    "max_concurrent_requests": 5  # 동시 요청 수
}
```

## 🏃‍♂️ 성능 최적화 팁

### 1. Paraphrase 캐싱

```bash
# 캐시 생성
./scripts/generate_paraphrase_cache.sh

# 캐시 사용
python src/scripts/cached_experiment.py
```

### 2. 배치 처리

```python
# 배치 크기 조정
config = {
    "batch_size": 32,  # GPU 메모리에 따라 조정
    "enable_batch_processing": True
}
```

### 3. 병렬 처리

```python
# 멀티프로세싱 활성화
config = {
    "num_workers": 4,  # CPU 코어 수에 따라
    "enable_parallel": True
}
```

## 📋 실험 체크리스트

실험 전 확인사항:

- [ ] FAISS가 올바르게 설치되었는가?
- [ ] API 키가 설정되었는가?
- [ ] 충분한 디스크 공간이 있는가? (최소 10GB)
- [ ] 데이터셋이 준비되었는가?
- [ ] 인덱스가 구축되었는가?

실험 중 모니터링:

- [ ] GPU/CPU 사용률
- [ ] 메모리 사용량
- [ ] API 호출 횟수
- [ ] 에러 로그

실험 후 분석:

- [ ] 결과 요약 생성
- [ ] 성능 차트 생성
- [ ] 실패 케이스 분석
- [ ] 개선점 도출

## 🔍 고급 실험

### 1. A/B 테스트

```python
python src/scripts/ab_test.py \
    --baseline vanilla \
    --variant proposed_light \
    --num_samples 1000 \
    --confidence_level 0.95
```

### 2. 하이퍼파라미터 최적화

```python
python src/scripts/hyperparameter_search.py \
    --search_space config/search_space.yaml \
    --num_trials 50 \
    --optimization_metric f1_score
```

### 3. 오류 분석

```python
python src/scripts/error_analysis.py \
    --experiment_dir experiments/latest \
    --error_types all \
    --generate_report
```

## 📚 추가 리소스

- [기술 구현 가이드](docs/TECHNICAL_IMPLEMENTATION_GUIDE.md)
- [Paraphrase 품질 통합](docs/PARAPHRASE_QUALITY_INTEGRATION.md)
- [FAISS & RRF 기술 분석](docs/FAISS_RRF_TECHNICAL_DEEP_DIVE.md)
- [실험 실패 분석](docs/analysis/experiment_failure_analysis.md)

## 🆘 도움말

문제가 발생하면:

1. [FAQ](docs/FAQ.md) 확인
2. [GitHub Issues](https://github.com/company/llm-rag/issues) 검색
3. 새 이슈 생성 (재현 가능한 예제 포함)

---

*실험의 성공은 준비의 철저함에서 시작됩니다!*
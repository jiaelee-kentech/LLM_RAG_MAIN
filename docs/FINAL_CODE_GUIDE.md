# 최종 RAG 시스템 코드 가이드

이 디렉토리는 Vanilla RAG와 Proposed AMS-RAG 시스템 비교 프로젝트의 **최종 정리된 코드**입니다.

## 📁 프로젝트 구조

### 핵심 모듈 (`src/modules/`)
- **`data_loader.py`**: 문서 데이터 로딩 및 관리
- **`retrieval.py`**: FAISS 기반 벡터 검색 시스템
- **`simple_rerank.py`**: 문서 재순위화
- **`vanilla_rag.py`**: 기본 RAG 시스템 (베이스라인)
- **`proposed_rag.py`**: 제안하는 고급 다중 전략 RAG 시스템
- **`evaluation.py`**: F1 Score, Exact Match 평가 시스템
- **`llm_factory.py`**: LLM 프로바이더 팩토리

### 설정 (`src/config/`)
- **`settings.py`**: 전역 설정 관리
- **`model_paths.py`**: 모델 경로 설정

### 유틸리티 (`src/utils/`)
- **`result_manager.py`**: 실험 결과 관리 및 저장

### 최종 실행 스크립트
- **`final_rag_comparison_test.py`**: 최종 RAG 시스템 비교 실험
- **`rag_comparison_summary.py`**: 실험 결과 요약 및 보고서 생성
- **`rebuild_faiss_index.py`**: FAISS 인덱스 재구축 도구

### 데이터 처리 스크립트 (`src/scripts/`)
- **`build_squad_index.py`**: SQuAD v2 데이터셋용 FAISS 인덱스 구축
- **`extract_squad_passages.py`**: SQuAD 문서 추출 및 전처리

### 데이터 (`src/data/`)
- **`faiss_simple.index`**: 최종 FAISS 벡터 인덱스
- **`documents.json`**: 인덱싱된 문서 데이터

## 🚀 사용 방법

### 1. 기본 실행
```bash
# 최종 RAG 비교 실험 실행
python src/final_rag_comparison_test.py

# 결과 요약 보고서 생성
python src/rag_comparison_summary.py
```

### 2. 새로운 데이터셋으로 인덱스 구축
```bash
# FAISS 인덱스 재구축
python src/rebuild_faiss_index.py

# SQuAD 데이터셋 처리
python src/scripts/extract_squad_passages.py
python src/scripts/build_squad_index.py
```

### 3. 개별 시스템 테스트
```python
from src.modules.vanilla_rag import VanillaRAGSystem
from src.modules.proposed_rag import ProposedRAGSystem

# Vanilla RAG 시스템
vanilla_rag = VanillaRAGSystem(
    retriever=retriever,
    reranker=reranker,
    data_loader=data_loader,
    llm_provider="openai"
)

# Proposed RAG 시스템
proposed_rag = ProposedRAGSystem(
    retriever=retriever,
    reranker=reranker,
    data_loader=data_loader,
    llm_provider="openai",
    num_paraphrases=3,
    num_generations=3
)

# 질문 답변
answer = vanilla_rag.run("What is the capital of France?")
```

## 📊 실험 결과

### 성능 비교 (최종)
| 시스템 | F1 Score | Exact Match | 레이턴시 | 개선율 |
|--------|----------|-------------|----------|--------|
| Vanilla RAG | 0.412 | 0.300 | 0.9s | - |
| Proposed Standard | 0.582 | 0.480 | 32.9s | +41.3% |

### 주요 특징
- **Vanilla RAG**: 단일 쿼리 → 검색 → 재순위화 → 단일 생성
- **Proposed RAG**: 
  - 다중 패러프레이즈 (2-5개)
  - Reciprocal Rank Fusion
  - 쿼리 분해 (선택적)
  - 다중 생성 및 투표 (2-5개)

## 📁 결과 위치

### 최종 실험 결과
- `experiments/final_results/` - 최종 실험 결과 및 요약
- `experiments/archive_old_experiments/` - 이전 실험들 (정리됨)

### 핵심 파일
- `experiments/final_results/rag_comparison_summary_report.md` - 최종 요약 보고서
- `experiments/final_results/rag_comparison_summary.png` - 성능 비교 차트
- `experiments/final_results/rag_comparison_summary.csv` - 수치 데이터

## 🔧 기술 스택

- **벡터 검색**: FAISS (Facebook AI Similarity Search)
- **임베딩**: Sentence-BERT (all-MiniLM-L6-v2)
- **LLM**: OpenAI GPT-3.5-turbo
- **평가**: F1 Score, Exact Match (SQuAD 방식)
- **데이터셋**: SQuAD v2 (실제 데이터)

## 💡 핵심 발견사항

1. **성능 향상**: Proposed RAG가 모든 메트릭에서 Vanilla RAG 대비 41-67% 개선
2. **레이턴시 트레이드오프**: 성능 향상을 위해 처리 시간 증가 (0.9s → 32.9s)
3. **구성별 최적화**: Light/Standard/Heavy 구성으로 성능-속도 균형 조절 가능

## 📋 권장사항

- **실시간 서비스**: Vanilla RAG (< 2초)
- **일반 QA 서비스**: Proposed RAG Light/Standard (< 30초)
- **연구/분석용**: Proposed RAG Heavy (최고 성능)

---
*본 가이드는 실제 시스템 테스트를 통해 검증된 최종 코드를 대상으로 작성되었습니다.* 
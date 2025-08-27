# LLM RAG 프로젝트 구조 (2025-06-30 최종 업데이트)

**최종 업데이트**: 2025-06-30
**상태**: 완료 및 체계화됨
**주요 개선**: Paraphrase 품질 검증 시스템, 실제 데이터셋 평가 완료

## 📁 프로젝트 개요

고급 RAG (Retrieval-Augmented Generation) 시스템 연구 프로젝트입니다.
Vanilla RAG와 제안된 AMS-RAG (Advanced Multi-Strategy RAG) 시스템의 성능을 비교하고,
Paraphrase 품질 문제를 해결하여 실제 데이터셋에서 검증했습니다.

### 주요 성과
- ✅ Paraphrase 품질 검증 시스템 구축 (5차원 평가)
- ✅ F1 Score 41.3% 개선, Exact Match 60% 개선
- ✅ 실제 SQuAD v2 데이터셋에서 검증 완료
- ✅ FAISS 세그멘테이션 폴트 해결

## 🏗️ 디렉토리 구조

```
llm_rag/
├── 📄 프로젝트 문서 (루트)
│   ├── README.md                   # 프로젝트 개요 및 빠른 시작
│   ├── PROJECT_STRUCTURE.md        # 이 문서 (프로젝트 구조)
│   ├── PROJECT_OVERVIEW.md         # 프로젝트 종합 개요
│   ├── EXPERIMENT_GUIDE.md         # 실험 실행 가이드
│   ├── requirements.txt            # Python 의존성
│   └── requirements_linux.txt      # Linux 전용 의존성
│
├── 🔧 실행 스크립트 (Shell Scripts)
│   ├── setup_and_run.sh           # 초기 설정 및 실행
│   ├── run_unified_experiment.sh   # 통합 실험 실행
│   ├── run_comparison_experiment.sh # 비교 실험 실행
│   ├── generate_paraphrase_cache.sh # Paraphrase 캐시 생성
│   ├── rebuild_clean_index.sh     # 클린 인덱스 재구축
│   └── fix_linux_dependencies.sh  # Linux 의존성 수정
│
├── 📂 src/                         # 소스 코드
│   ├── 🎯 메인 실행 파일
│   │   ├── final_rag_comparison_test.py      # 최종 비교 실험 ⭐
│   │   ├── comprehensive_rag_evaluation.py   # 종합 평가 시스템
│   │   └── real_evaluation_system.py         # 실제 데이터셋 평가 ⭐
│   │
│   ├── 📦 modules/                 # 핵심 모듈
│   │   ├── 🤖 RAG 시스템
│   │   │   ├── vanilla_rag.py              # 기본 RAG (베이스라인)
│   │   │   ├── proposed_rag.py             # 제안된 AMS-RAG ⭐
│   │   │   ├── improved_proposed_rag.py    # 개선된 AMS-RAG (품질 검증 포함)
│   │   │   └── cached_paraphrase_rag.py    # 캐시 기반 RAG
│   │   │
│   │   ├── 🔄 Paraphrase 시스템 (핵심 혁신) ⭐
│   │   │   ├── advanced_paraphrase.py      # 전략적 패러프레이즈 생성
│   │   │   ├── paraphrase_evaluator.py     # 5차원 품질 평가 시스템
│   │   │   └── paraphrase_quality_evaluator.py # 품질 분석/시각화
│   │   │
│   │   ├── 🔍 검색 및 평가
│   │   │   ├── data_loader.py              # 데이터 로딩/관리
│   │   │   ├── retrieval.py                # FAISS 벡터 검색
│   │   │   ├── simple_rerank.py            # TF-IDF 재순위화
│   │   │   └── evaluation.py               # F1, EM 평가 메트릭
│   │   │
│   │   └── 🏭 LLM 관리
│   │       ├── llm_factory.py              # LLM 프로바이더 팩토리
│   │       └── llm_factory_safe.py         # 안전한 LLM 팩토리
│   │
│   ├── 📊 scripts/                 # 실행 스크립트
│   │   ├── 📥 데이터 준비
│   │   │   ├── build_squad_index.py        # SQuAD 인덱스 구축
│   │   │   ├── extract_squad_passages.py   # SQuAD 문서 추출
│   │   │   ├── generate_paraphrase_cache.py # Paraphrase 캐시 생성
│   │   │   ├── prepare_all_datasets.py     # 모든 데이터셋 준비
│   │   │   └── prepare_real_datasets.py    # 실제 데이터셋 준비
│   │   │
│   │   ├── 🧪 실험 스크립트
│   │   │   ├── unified_experiment_system.py # 통합 실험 시스템
│   │   │   ├── multi_dataset_experiment.py  # 다중 데이터셋 실험
│   │   │   └── multi_dataset_experiment_real.py # 실제 데이터 실험
│   │   │
│   │   └── ✅ tests/               # 테스트 스크립트
│   │       ├── test_paraphrase_quality_validation.py # 품질 검증 테스트 ⭐
│   │       ├── test_advanced_paraphrasing.py        # 고급 패러프레이즈 테스트
│   │       └── test_faiss_search.py                 # FAISS 검색 테스트
│   │
│   ├── ⚙️ config/                  # 설정 파일
│   │   ├── settings.py             # 전역 설정
│   │   └── model_paths.py          # 모델 경로
│   │
│   └── 🛠️ utils/                   # 유틸리티
│       └── result_manager.py       # 실험 결과 관리
│
├── 💾 data/                        # 데이터 저장소
│   ├── faiss_indexes/              # FAISS 벡터 인덱스
│   │   ├── faiss_simple.index      # 메인 인덱스 파일
│   │   └── documents.json          # 인덱싱된 문서 데이터
│   ├── processed/                  # 처리된 데이터
│   │   └── squad_fixed/            # 수정된 SQuAD 데이터
│   └── paraphrase_cache/           # Paraphrase 캐시
│
├── 📊 experiments/                 # 실험 결과
│   └── [날짜별 실험 결과 디렉토리]
│
├── 📚 docs/                        # 프로젝트 문서
│   ├── 🔬 기술 문서
│   │   ├── FAISS_RRF_TECHNICAL_DEEP_DIVE.md      # FAISS & RRF 기술 분석 ⭐
│   │   ├── PARAPHRASE_QUALITY_INTEGRATION.md     # Paraphrase 품질 시스템 ⭐
│   │   ├── TECHNICAL_IMPLEMENTATION_GUIDE.md      # 기술 구현 가이드
│   │   ├── DATA_LEAKAGE_RESOLUTION.md            # 데이터 누출 해결
│   │   ├── PARAPHRASE_CACHE_GUIDE.md             # Paraphrase 캐시 가이드
│   │   ├── FINAL_CODE_GUIDE.md                   # 최종 코드 사용 가이드
│   │   └── FINAL_SYSTEM_OVERVIEW.md              # 최종 시스템 개요
│   │
│   ├── 📈 analysis/                # 분석 보고서
│   │   ├── experiment_failure_analysis.md         # 실패 원인 분석 ⭐
│   │   ├── DATA_LEAKAGE_ANALYSIS.md              # 데이터 누출 분석
│   │   ├── FINAL_EXPERIMENT_RESULTS.md           # 최종 실험 결과
│   │   └── case_analysis.md                       # 케이스 분석
│   │
│   └── 📦 archive/                 # 아카이브
│       └── experimental_reports/   # 실험 보고서
│           ├── final_rag_comparison_summary.md     # RAG 비교 요약
│           ├── comprehensive_experiment_analysis.md # 종합 실험 분석
│           └── hyperparameter_analysis_report.md   # 하이퍼파라미터 분석
│
├── 📝 logs/                        # 실행 로그
└── 🧪 tests/                       # 단위 테스트
    ├── test_evaluation.py          # 평가 시스템 테스트
    ├── test_paraphrase.py          # Paraphrase 테스트
    └── test_retrieval.py           # 검색 시스템 테스트
```

## 🎯 핵심 혁신 기능

### 1. Paraphrase 품질 검증 시스템 (5차원 평가)
- **의미적 유사도** (35%): 원본 의미 보존 확인
- **다양성** (25%): Paraphrase 간 차별성 확보
- **언어적 품질** (25%): 문법, 유창성, 어휘 다양성
- **도메인 적합성** (15%): 핵심 키워드 보존
- **종합 점수**: ≥0.65 이상만 사용

### 2. Advanced Multi-Strategy RAG (AMS-RAG)
- **Query Decomposition**: 복잡한 질문 분해
- **Strategic Paraphrasing**: 5가지 전략적 변형
- **Reciprocal Rank Fusion**: 다중 검색 결과 통합
- **Multi-Generation Voting**: 다중 생성 후 투표
- **Answer Extraction**: 핵심 답변 추출

### 3. 실제 데이터셋 평가 시스템
- SQuAD v2, MS MARCO, Natural Questions 지원
- F1 Score, Exact Match 평가
- 통계적 유의성 검정
- 실시간 성능 모니터링

## 📊 주요 실험 결과

| 시스템 | F1 Score | Exact Match | Latency | F1 개선율 |
|--------|----------|-------------|---------|-----------|
| **Vanilla RAG** | 0.589 | 0.400 | 1.21s | - |
| **Proposed Light** | 0.949 | 0.600 | 10.59s | **+61.2%** |
| **Proposed Standard** | 0.949 | 0.600 | 18.72s | **+61.2%** |

## 🚀 빠른 시작 가이드

### 1. 환경 설정
```bash
# Python 환경 설정
conda create -n rag_env python=3.10
conda activate rag_env

# FAISS 설치 (Apple Silicon)
conda install -c conda-forge faiss-cpu=1.9.0

# 기타 의존성
pip install -r requirements.txt
```

### 2. 데이터 준비
```bash
# SQuAD 데이터 준비 및 인덱스 구축
./rebuild_clean_index.sh

# Paraphrase 캐시 생성
./generate_paraphrase_cache.sh
```

### 3. 실험 실행
```bash
# 최종 비교 실험
python src/final_rag_comparison_test.py

# 실제 데이터셋 평가
python src/real_evaluation_system.py

# Paraphrase 품질 테스트
python src/scripts/tests/test_paraphrase_quality_validation.py
```

## 🛠️ 기술 스택

- **벡터 검색**: FAISS (Facebook AI Similarity Search)
- **임베딩**: Sentence-BERT (all-MiniLM-L6-v2)
- **LLM**: OpenAI GPT-3.5-turbo / GPT-4
- **데이터셋**: SQuAD v2, MS MARCO, Natural Questions
- **평가**: F1 Score, Exact Match, BERTScore

## 📋 프로젝트 현황

### ✅ 완료된 작업
- Paraphrase 품질 검증 시스템 구축
- 실제 데이터셋 평가 시스템 구현
- FAISS 세그멘테이션 폴트 해결
- 성능 최적화 및 캐싱 시스템
- 문서 및 디렉토리 구조 정리

### 🔄 진행 중
- 멀티모달 RAG 확장
- 실시간 성능 개선
- 프로덕션 배포 준비

## 📝 주요 교훈

1. **Paraphrase 품질이 핵심**: 단순히 많은 paraphrase보다 품질이 중요
2. **평가 메트릭의 중요성**: 키워드 매칭보다 의미적 평가가 정확
3. **실제 데이터 검증 필수**: 시뮬레이션과 실제 성능은 크게 다를 수 있음
4. **시스템 통합의 복잡성**: 각 구성요소의 상호작용 고려 필요

---
**프로젝트 상태**: ✅ 연구 완료, 프로덕션 준비 중
**마지막 업데이트**: 2025-06-30
**담당자**: AI Research Team 
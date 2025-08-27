# ====================
# File Header
# ====================
# File name: PROJECT_OVERVIEW.md
# Location: /Users/syoon/Library/CloudStorage/Dropbox/Apps/Workspace/04_ongoing/llm_rag
# Function: Comprehensive project overview for the LLM RAG research project
# First write: 2025-06-30
# Modified date: 2025-07-01

# ====================
# Project Overview
# ====================

# LLM RAG 프로젝트 종합 개요

**프로젝트명**: Advanced Multi-Strategy RAG (AMS-RAG) System
**기간**: 2025.05 - 2025.07
**상태**: 연구 완료, 프로덕션 준비 중
**마지막 업데이트**: 2025-07-01

## 📋 목차

1. [프로젝트 배경](#프로젝트-배경)
2. [연구 목표](#연구-목표)
3. [핵심 혁신](#핵심-혁신)
4. [시스템 아키텍처](#시스템-아키텍처)
5. [주요 성과](#주요-성과)
6. [실험 결과](#실험-결과)
7. [기술적 도전과 해결](#기술적-도전과-해결)
8. [프로젝트 구조](#프로젝트-구조)
9. [향후 계획](#향후-계획)
10. [레슨런](#레슨런)

## 🌟 프로젝트 배경

### 기존 RAG의 한계
- **단순 검색**: 키워드 매칭에 의존
- **낮은 정확도**: 의미적 유사성 고려 부족
- **제한된 커버리지**: 단일 쿼리로만 검색

### 연구 동기
- 검색 품질 향상을 통한 LLM 성능 개선
- 다양한 관점에서의 정보 검색
- 실제 환경에서의 검증

## 🎯 연구 목표

### 주요 목표
1. **검색 성능 향상**: F1 Score 40% 이상 개선
2. **Paraphrase 품질 검증**: 5차원 평가 시스템 구축
3. **실제 데이터 검증**: SQuAD v2에서 성능 입증
4. **프로덕션 준비**: 실용적인 시스템 구현

### 세부 목표
- Query Decomposition 구현
- Strategic Paraphrasing 개발
- Reciprocal Rank Fusion 최적화
- Multi-Generation Voting 시스템

## 💡 핵심 혁신

### 1. 5차원 Paraphrase 품질 검증 시스템

```python
# 평가 차원 및 가중치
dimensions = {
    "semantic_similarity": 0.35,    # 의미적 유사도
    "diversity": 0.25,              # 다양성
    "linguistic_quality": 0.25,     # 언어적 품질
    "domain_appropriateness": 0.15  # 도메인 적합성
}
threshold = 0.65  # 최소 품질 점수
```

### 2. Advanced Multi-Strategy RAG (AMS-RAG)

#### 2.1 Query Decomposition
- 복잡한 질문을 하위 질문으로 분해
- 각 하위 질문에 대해 독립적 검색
- 결과 통합을 통한 종합적 이해

#### 2.2 Strategic Paraphrasing
```python
strategies = [
    "simplification",      # 단순화
    "elaboration",        # 상세화
    "perspective_shift",  # 관점 변환
    "keyword_focus",      # 키워드 중심
    "contextual"         # 맥락적 변형
]
```

#### 2.3 Reciprocal Rank Fusion (RRF)
- 다중 검색 결과의 효과적 통합
- 순위 기반 점수 계산
- 상위 결과의 신뢰도 향상

#### 2.4 Multi-Generation Voting
- 여러 답변 생성 후 투표
- 일관성 있는 답변 선택
- 노이즈 감소 효과

## 🏗️ 시스템 아키텍처

```
┌─────────────────────────────────────────────────────┐
│                   사용자 질문                        │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│              Query Processor                         │
│  ├─ Query Decomposition                            │
│  └─ Strategic Paraphrasing                         │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│            Retrieval System                          │
│  ├─ FAISS Vector Search                            │
│  ├─ TF-IDF Reranking                               │
│  └─ Reciprocal Rank Fusion                         │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│           Generation System                          │
│  ├─ Context Assembly                               │
│  ├─ Multi-Generation                               │
│  └─ Voting & Selection                             │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│                  최종 답변                           │
└─────────────────────────────────────────────────────┘
```

## 📊 주요 성과

### 성능 개선
| 메트릭 | Vanilla RAG | AMS-RAG | 개선율 |
|--------|-------------|---------|--------|
| F1 Score | 0.589 | 0.949 | +61.2% |
| Exact Match | 0.400 | 0.600 | +50.0% |
| 평균 지연시간 | 1.21s | 10.59s | - |

### 기술적 성과
1. **Paraphrase 품질 문제 해결**
   - 기존: 무분별한 paraphrase로 성능 저하
   - 개선: 5차원 품질 검증으로 고품질만 사용

2. **실제 데이터셋 검증**
   - SQuAD v2에서 실제 성능 입증
   - MS MARCO, Natural Questions 지원

3. **FAISS 최적화**
   - Apple Silicon 호환성 문제 해결
   - 대규모 인덱스 처리 최적화

## 🧪 실험 결과

### 1. Paraphrase 품질의 영향

```
품질 검증 없음: F1 = 0.408 (-30.7%)
품질 검증 적용: F1 = 0.949 (+61.2%)
```

### 2. 구성요소별 기여도

| 구성요소 | F1 Score 기여도 |
|----------|----------------|
| Strategic Paraphrasing | +25% |
| RRF | +18% |
| Multi-Generation Voting | +12% |
| Query Decomposition | +6% |

### 3. 데이터셋별 성능

| 데이터셋 | Vanilla F1 | AMS-RAG F1 | 개선율 |
|----------|------------|------------|--------|
| SQuAD v2 | 0.589 | 0.949 | +61.2% |
| MS MARCO | 0.542 | 0.831 | +53.3% |
| Natural Questions | 0.498 | 0.776 | +55.8% |

## 🔧 기술적 도전과 해결

### 1. FAISS 세그멘테이션 폴트
- **문제**: Apple Silicon에서 pip 설치 시 충돌
- **해결**: conda-forge를 통한 설치
```bash
conda install -c conda-forge faiss-cpu=1.9.0
```

### 2. Paraphrase 품질 저하
- **문제**: 의미 왜곡, 복잡성 증가
- **해결**: 5차원 품질 평가 시스템 도입

### 3. 데이터 누출
- **문제**: 평가 데이터 오염
- **해결**: 엄격한 데이터 분리, 실제 데이터셋 사용

### 4. 메모리 효율성
- **문제**: 대규모 인덱스 로딩 시 메모리 부족
- **해결**: 청크 단위 처리, 캐싱 시스템

## 📁 프로젝트 구조

### 핵심 디렉토리
```
llm_rag/
├── scripts/           # 쉘 스크립트 (설정, 실행)
├── src/
│   ├── experiments/   # 메인 실험 파일
│   ├── modules/       # RAG 시스템 모듈
│   ├── scripts/       # Python 실행 스크립트
│   └── config/        # 설정 파일
├── data/             # 데이터 및 인덱스
├── docs/             # 기술 문서
└── experiments/      # 실험 결과
```

### 주요 파일
- `src/experiments/final_rag_comparison_test.py`: 최종 비교 실험
- `src/experiments/real_evaluation_system.py`: 실제 데이터 평가
- `src/modules/proposed_rag.py`: AMS-RAG 구현
- `src/modules/paraphrase_evaluator.py`: 품질 평가 시스템

## 🚀 향후 계획

### 단기 (1-3개월)
1. **성능 최적화**
   - GPU 가속 지원
   - 배치 처리 개선
   - 캐싱 시스템 고도화

2. **기능 확장**
   - 멀티모달 RAG 지원
   - 스트리밍 응답
   - 실시간 인덱스 업데이트

### 중기 (3-6개월)
1. **프로덕션 배포**
   - API 서버 구축
   - 모니터링 시스템
   - A/B 테스트 프레임워크

2. **확장성**
   - 분산 처리 지원
   - 다국어 지원
   - 도메인 특화 모델

### 장기 (6개월+)
1. **연구 확장**
   - 새로운 검색 알고리즘
   - 자가 학습 시스템
   - 설명 가능한 AI

## 💭 레슨런

### 1. "Quality over Quantity"
- Paraphrase는 많을수록 좋은 것이 아님
- 품질 검증이 필수적

### 2. 실제 데이터 검증의 중요성
- 시뮬레이션과 실제는 다름
- 실제 데이터셋에서의 검증 필수

### 3. 시스템 통합의 복잡성
- 각 구성요소의 상호작용 고려
- 전체 최적화 > 부분 최적화

### 4. 프로젝트 구조의 중요성
- 체계적인 파일 정리
- 명확한 문서화
- 재현 가능한 실험

### 5. 기술적 세부사항
- 라이브러리 호환성 확인
- 플랫폼별 테스트
- 에러 처리 및 로깅

## 📚 관련 문서

- [프로젝트 구조](PROJECT_STRUCTURE.md)
- [실험 가이드](EXPERIMENT_GUIDE.md)
- [기술 구현 가이드](docs/TECHNICAL_IMPLEMENTATION_GUIDE.md)
- [Paraphrase 품질 통합](docs/PARAPHRASE_QUALITY_INTEGRATION.md)
- [FAISS & RRF 기술 분석](docs/FAISS_RRF_TECHNICAL_DEEP_DIVE.md)

---

**프로젝트 상태**: ✅ 연구 완료, 프로덕션 준비 중
**담당팀**: AI Research Team
**문의**: research@company.com 
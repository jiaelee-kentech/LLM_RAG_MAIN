# 🚀 Advanced LLM RAG System

> **고급 검색 증강 생성(RAG) 시스템 연구 프로젝트**  
> Paraphrase 품질 검증을 통한 검색 성능 최적화

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FAISS](https://img.shields.io/badge/FAISS-1.9.0-green.svg)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📌 프로젝트 소개

본 프로젝트는 기존 Vanilla RAG의 한계를 극복하기 위해 **Advanced Multi-Strategy RAG (AMS-RAG)** 시스템을 제안합니다. 특히 **5차원 Paraphrase 품질 검증 시스템**을 통해 검색 성능을 획기적으로 개선했습니다.

### 🎯 주요 성과
- **F1 Score 61.2% 향상** (0.589 → 0.949)
- **Exact Match 50% 향상** (0.400 → 0.600)  
- **Paraphrase 품질 문제 해결**
- **실제 SQuAD v2 데이터셋 검증 완료**

## 🔍 핵심 혁신

### 1. 5차원 Paraphrase 품질 검증
```python
# 품질 평가 차원
- 의미적 유사도 (35%): 원본 의미 보존
- 다양성 (25%): Paraphrase 간 차별성  
- 언어적 품질 (25%): 문법, 유창성
- 도메인 적합성 (15%): 키워드 보존
- 종합 점수: ≥0.65 이상만 사용
```

### 2. Advanced Multi-Strategy RAG
- **Query Decomposition**: 복잡한 질문 분해
- **Strategic Paraphrasing**: 5가지 전략적 변형
- **Reciprocal Rank Fusion**: 다중 검색 결과 통합
- **Multi-Generation Voting**: 다중 생성 후 투표

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# Python 환경 생성
conda create -n rag_env python=3.10
conda activate rag_env

# FAISS 설치 (Apple Silicon)
conda install -c conda-forge faiss-cpu=1.9.0

# 기타 의존성
pip install -r requirements.txt
```

> ⚠️ **Apple Silicon 사용자 주의**: pip로 설치한 FAISS는 세그멘테이션 폴트가 발생할 수 있습니다. 반드시 conda-forge를 통해 설치하세요.

### 2. 데이터 준비

```bash
# SQuAD 데이터 준비 및 인덱스 구축
./scripts/rebuild_clean_index.sh

# Paraphrase 캐시 생성
./scripts/generate_paraphrase_cache.sh
```

### 3. 실험 실행

```bash
# 최종 비교 실험
python src/experiments/final_rag_comparison_test.py

# 실제 데이터셋 평가  
python src/experiments/real_evaluation_system.py

# Paraphrase 품질 테스트
python src/scripts/tests/test_paraphrase_quality_validation.py
```

## 📊 실험 결과

### SQuAD v2 데이터셋 성능

| 시스템 | F1 Score | Exact Match | Latency |
|--------|----------|-------------|---------|
| **Vanilla RAG** | 0.589 | 0.400 | 1.21s |
| **Proposed Light** | 0.949 | 0.600 | 10.59s |
| **Proposed Standard** | 0.949 | 0.600 | 18.72s |

### Paraphrase 품질의 영향

| 구성 | F1 Score | 설명 |
|------|----------|------|
| 품질 검증 없음 | 0.408 (-37.9%) | 성능 하락 |
| 품질 검증 적용 | 0.949 (+61.2%) | 성능 향상 |

## 🏗️ 프로젝트 구조

```
llm_rag/
├── src/
│   ├── experiments/          # 메인 실험 파일
│   ├── modules/              # 핵심 RAG 모듈
│   │   ├── vanilla_rag.py    # 기본 RAG
│   │   ├── proposed_rag.py   # 제안된 AMS-RAG
│   │   ├── advanced_paraphrase.py      # 전략적 Paraphrase
│   │   └── paraphrase_evaluator.py     # 5차원 품질 평가
│   ├── scripts/              # 데이터 처리 및 실험 스크립트
│   └── config/               # 설정 파일
├── scripts/                  # 쉘 스크립트
├── docs/                     # 기술 문서
│   ├── PARAPHRASE_QUALITY_INTEGRATION.md
│   └── FAISS_RRF_TECHNICAL_DEEP_DIVE.md
├── data/                     # 데이터 파일
└── experiments/              # 실험 결과
```

자세한 구조는 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) 참조

## 📚 주요 문서

- [프로젝트 개요](PROJECT_OVERVIEW.md) - 전체 프로젝트 요약
- [프로젝트 구조](PROJECT_STRUCTURE.md) - 상세 파일 구조
- [실험 가이드](EXPERIMENT_GUIDE.md) - 실험 실행 방법
- [기술 문서](docs/) - 심화 기술 분석

## 🛠️ 기술 스택

- **Python 3.10+**
- **FAISS** - 고속 벡터 검색
- **Sentence-BERT** - 의미적 임베딩
- **OpenAI API** - LLM 생성
- **HuggingFace** - 데이터셋 및 평가

## 💡 핵심 교훈

### "Quality over Quantity"
- **이론**: Paraphrase가 많으면 성능 향상
- **실제**: 품질 나쁜 Paraphrase는 오히려 해로움
- **해결**: 엄격한 품질 검증 시스템 도입

## 🤝 기여 방법

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📞 연락처

- **Project Lead**: AI Research Team
- **Email**: research@company.com
- **Issues**: [GitHub Issues](https://github.com/company/llm-rag/issues)

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

---

*Advanced RAG System - Where Quality Meets Performance*

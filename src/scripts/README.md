# 📂 Scripts 디렉토리

RAG 시스템 실험 및 분석을 위한 핵심 스크립트들입니다.

## 🔧 스크립트 목록

### 1. `final_evaluation.py`
**최종 평가 스크립트**

Vanilla RAG와 Proposed RAG (Multi-Paraphrase)의 성능을 비교하는 종합 평가 스크립트입니다.

**주요 기능:**
- Vanilla RAG vs Proposed RAG 비교
- F1 Score, Exact Match, Latency 측정
- 통계적 유의성 검정 (t-test, Cohen's d)
- 시각화 (성능 비교, trade-off 분석)

**사용법:**
```bash
python src/scripts/final_evaluation.py --samples 50 --datasets squad_v2
```

**옵션:**
- `--samples`: 평가할 샘플 수 (기본값: 50)
- `--datasets`: 평가할 데이터셋 (기본값: squad_v2)
- `--output_dir`: 결과 저장 디렉토리 (기본값: experiments/)

---

### 2. `hyperparameter_analysis.py`
**하이퍼파라미터 분석 스크립트**

Paraphrase 수와 Top-K 값이 성능에 미치는 영향을 분석합니다.

**주요 기능:**
- Grid Search: Paraphrase (1,3,5,7,10) × Top-K (1,3,5,7,10)
- 3D 시각화 (Surface plot, Heatmap)
- 최적 하이퍼파라미터 도출
- 통계 분석 및 인사이트 제공

**사용법:**
```bash
python src/scripts/hyperparameter_analysis.py --samples 50
```

**옵션:**
- `--samples`: 각 실험당 샘플 수 (기본값: 50)
- `--paraphrase_nums`: 테스트할 paraphrase 수 리스트
- `--top_k_values`: 테스트할 top-k 값 리스트

---

## 📊 실험 결과 구조

모든 실험 결과는 `experiments/` 폴더에 타임스탬프와 함께 저장됩니다:

```
experiments/
├── 20250531_HHMMSS_final_evaluation/
│   ├── results.json          # 실험 결과 데이터
│   ├── overall_comparison.png # 전체 성능 비교
│   ├── performance_tradeoff.png # Trade-off 분석
│   └── statistical_analysis.png # 통계 분석
│
└── 20250531_HHMMSS_hyperparameter_analysis/
    ├── results.json          # Grid search 결과
    ├── heatmaps.png         # F1 Score & Latency 히트맵
    ├── 3d_surface.png       # 3D Surface plot
    └── combined_analysis.png # 종합 분석
```

## 🔍 주요 발견사항

1. **최적 설정**: Paraphrase 1개, Top-K 3
2. **성능**: F1 Score +2.9% 개선, Latency 589% 증가
3. **GPU 활용**: 전체 시간의 5%만 GPU 사용 (임베딩 생성)

## 💡 팁

- 빠른 테스트는 `--samples 10`으로 시작
- 통계적 유의성을 위해서는 최소 50개 샘플 권장
- GPU 메모리 부족 시 batch size 조정 가능 
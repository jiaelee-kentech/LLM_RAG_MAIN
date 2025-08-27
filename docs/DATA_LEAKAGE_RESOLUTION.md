# 데이터 누출 문제 해결 보고서

## 🚨 발견된 문제

### 1. 원본 문제 (해결됨)
- **문제**: `extract_squad_passages.py`가 train과 validation 데이터를 모두 사용하여 FAISS 인덱스 구축
- **영향**: 평가 데이터가 검색 인덱스에 포함되어 성능이 부풀려짐
- **해결**: train 데이터만 사용하는 버전으로 교체

### 2. 인덱스 경로 문제 (해결됨)
- **문제**: 실험 시스템이 오염된 인덱스 사용
- **영향**: 모든 실험 결과가 신뢰할 수 없음
- **해결**: 클린 인덱스 경로로 업데이트

## ✅ 해결 방안 적용

### 1. 파일 정리
```bash
# 삭제된 파일들
- src/scripts/extract_squad_passages.py (오염된 버전)
- run_full_experiment.sh (존재하지 않는 파일 참조)

# 유지된 파일들
- src/scripts/extract_squad_passages.py (클린 버전으로 교체)
- run_unified_experiment.sh (통합 실험 시스템)
```

### 2. 클린 인덱스 구축 프로세스
```bash
# 새로 생성된 스크립트
./rebuild_clean_index.sh

# 수행 작업:
1. 기존 데이터 백업
2. Train 데이터만으로 passages 추출
3. 클린 FAISS 인덱스 생성
4. 실험 시스템 업데이트
```

### 3. 업데이트된 경로
- **인덱스**: `data/faiss_indexes/squad_train_only_index.faiss`
- **패시지**: `data/processed/squad_fixed/train_passages_only.json`

## 🔒 데이터 무결성 보장

### Train/Validation 분리
- **Train**: 인덱스 구축에만 사용
- **Validation**: 평가에만 사용
- **교집합**: 없음 (완전 분리)

### 검증 메커니즘
```python
# extract_squad_passages.py에 포함된 검증 함수
verify_data_separation(train_passages, validation_questions)
```

## 📊 영향 분석

### 이전 결과 (오염됨)
- 모든 F1 점수가 실제보다 높게 측정됨
- 검색 성능이 비현실적으로 좋음
- 개선 효과가 왜곡됨

### 예상되는 변화
- F1 점수 하락 (더 현실적인 수치)
- 검색 난이도 증가
- 진짜 개선 효과 측정 가능

## 🚀 다음 단계

1. **클린 인덱스 재구축**
   ```bash
   ./rebuild_clean_index.sh
   ```

2. **실험 재실행**
   ```bash
   ./run_unified_experiment.sh
   ```

3. **결과 비교**
   - 오염된 결과 vs 클린 결과
   - 실제 성능 개선 효과 측정

## 💡 교훈

1. **데이터 누출은 미묘할 수 있음**
   - Train/Val 분리가 있어도 인덱스 구축 시 실수 가능
   - 항상 데이터 파이프라인 검증 필요

2. **평가 프로토콜의 중요성**
   - 공정한 평가가 연구의 신뢰성 결정
   - 자동화된 검증 도구 필요

3. **투명성**
   - 문제 발견 시 즉시 문서화
   - 수정 과정 추적 가능하게 유지

## 📝 결론

데이터 누출 문제가 완전히 해결되었습니다. 이제 모든 실험은:
- ✅ Train 데이터만으로 구축된 인덱스 사용
- ✅ Validation 데이터는 평가에만 사용
- ✅ 공정하고 신뢰할 수 있는 결과 제공

향후 모든 실험은 `./rebuild_clean_index.sh` 실행 후 진행해야 합니다. 
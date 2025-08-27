# 🔧 Technical Implementation Guide - AMS-RAG

## 📋 개요

이 문서는 **Improved Proposed RAG** 시스템의 기술적 구현 세부사항을 설명합니다.

## 🏗️ 시스템 아키텍처

### 핵심 컴포넌트

```mermaid
graph TD
    A[User Query] --> B[Multi-Paraphrase Generator]
    B --> C[Query 1: Original]
    B --> D[Query 2: Paraphrase 1]
    B --> E[Query 3: Paraphrase 2]
    
    C --> F[FAISS Retrieval]
    D --> G[FAISS Retrieval]
    E --> H[FAISS Retrieval]
    
    F --> I[Results 1: Top 20]
    G --> J[Results 2: Top 20]
    H --> K[Results 3: Top 20]
    
    I --> L[RRF Fusion Engine]
    J --> L
    K --> L
    
    L --> M[Top 5 Documents]
    M --> N[Context Builder]
    N --> O[LLM Generator]
    O --> P[Final Answer]
```

## 🔍 구현 세부사항

### 1. Multi-Paraphrase Generation

```python
def generate_paraphrases(self, query: str) -> List[str]:
    """Generate diverse paraphrases of the query."""
    paraphrases = [query]  # Always include original
    
    for i in range(self.num_paraphrases - 1):
        prompt = f"""Rephrase this question to have the same meaning but different wording.
Make it diverse and capture different aspects of the question.

Original: {query}

Rephrased:"""
        
        try:
            paraphrase = self.llm_provider.generate(prompt, temperature=0.8, max_tokens=40)
            paraphrase = paraphrase.strip()
            if paraphrase and paraphrase != query:
                paraphrases.append(paraphrase)
        except:
            continue
    
    return paraphrases
```

**핵심 설계 원칙:**
- `temperature=0.8`: 창의성과 일관성의 균형
- `max_tokens=40`: 간결한 패러프레이즈 유지
- 원본 쿼리 항상 포함: 기본 의미 보존
- 에러 처리: 개별 실패가 전체 시스템에 영향 없음

### 2. Reciprocal Rank Fusion (RRF)

```python
def reciprocal_rank_fusion(self, query_results: Dict[str, List[Dict]]) -> List[Dict]:
    """
    Reciprocal Rank Fusion (RRF) to merge results from multiple queries.
    
    Preserves semantic relevance from FAISS while benefiting from diversity.
    """
    doc_scores = {}
    k = 60  # RRF constant
    
    for query, results in query_results.items():
        for rank, doc in enumerate(results):
            doc_key = doc['doc_id']
            rrf_score = 1.0 / (k + rank + 1)
            
            if doc_key not in doc_scores:
                doc_scores[doc_key] = {'doc': doc, 'score': 0, 'count': 0}
            doc_scores[doc_key]['score'] += rrf_score
            doc_scores[doc_key]['count'] += 1
    
    # Boost documents found by multiple queries
    for doc_data in doc_scores.values():
        if doc_data['count'] > 1:
            doc_data['score'] *= 1.5
    
    # Sort by RRF score
    ranked_docs = sorted(doc_scores.values(), key=lambda x: x['score'], reverse=True)
    return [item['doc'] for item in ranked_docs]
```

**RRF 수식:**
```
RRF_score(d) = Σ(1 / (k + rank_i(d)))
where k = 60, rank_i(d) = rank of document d in query i
```

**최적화 전략:**
- `k=60`: 실험적으로 검증된 최적값
- **Multi-query boost**: 여러 쿼리에서 발견된 문서에 1.5배 가중치
- **Rank preservation**: 의미적 순서 우선 보존

### 3. Context Building

```python
def build_context(self, top_docs: List[Dict]) -> str:
    """Build context from top documents."""
    if top_docs:
        doc_texts = []
        for doc in top_docs:
            doc_id = str(doc['doc_id'])
            if doc_id in self.documents:
                doc_texts.append(self.documents[doc_id]['text'])
        context = "\n\n".join(doc_texts)
        context = context[:2000]  # Limit context size
    else:
        context = ""
    
    return context
```

**설계 고려사항:**
- **2000자 제한**: LLM 컨텍스트 윈도우 최적화
- **문서 구분**: `\n\n`으로 명확한 경계 설정
- **타입 안전성**: `doc_id`를 문자열로 변환

### 4. Answer Generation

```python
def generate_answer(self, query: str, context: str) -> str:
    """Generate answer with fallback strategy."""
    if context.strip():
        prompt = f"""Answer the following question using the provided context.
Be concise and accurate.

Context: {context}

Question: {query}

Answer:"""
        
        try:
            answer = self.llm_provider.generate(prompt, temperature=0.3, max_tokens=150)
        except Exception as e:
            answer = f"Error generating answer: {str(e)}"
    else:
        # Fallback to LLM knowledge when no context
        try:
            answer = self.llm_provider.generate(
                f"Answer this question concisely: {query}",
                temperature=0.3, max_tokens=150
            )
        except:
            answer = "Unable to generate answer"
    
    return answer
```

**생성 전략:**
- **Context-aware**: 관련 문서가 있을 때 컨텍스트 기반 답변
- **Fallback**: 문서가 없을 때 LLM 지식 활용
- **Low temperature**: 일관된 답변 생성 (0.3)
- **Length control**: 150토큰으로 간결함 유지

## 🚀 Paraphrase Caching System

### 캐시 구조

```json
{
  "metadata": {
    "version": "1.0",
    "created_at": "2024-01-XX",
    "total_questions": 11
  },
  "datasets": {
    "squad": [
      {
        "original_question": "What demographic changes occurred in Philadelphia?",
        "paraphrases": [
          {
            "text": "How has the population composition of Philadelphia evolved?",
            "strategy": "perspective",
            "quality": {
              "overall_score": 0.675,
              "semantic_similarity": 0.892,
              "diversity_score": 0.654
            }
          }
        ],
        "statistics": {
          "total_generated": 2,
          "avg_quality": 0.723,
          "strategies_used": ["syntactic", "perspective"]
        }
      }
    ]
  }
}
```

### 캐시 활용 알고리즘

```python
def get_cached_paraphrases(self, query: str, dataset: str = "squad") -> Optional[List[str]]:
    """Retrieve paraphrases from cache with exact matching."""
    if not self.cache or dataset not in self.cache['datasets']:
        return None
    
    # Exact matching (case-insensitive)
    for entry in self.cache['datasets'][dataset]:
        if entry['original_question'].lower() == query.lower():
            self.cache_hits += 1
            paraphrases = [p['text'] for p in entry['paraphrases']]
            return [query] + paraphrases  # Include original
    
    self.cache_misses += 1
    return None
```

## 🔧 성능 최적화

### 1. 메모리 최적화

```python
# 임베딩 생성 시 배치 처리
batch_size = 32
for i in range(0, len(passages), batch_size):
    batch = passages[i:i+batch_size]
    embeddings = model.encode(batch, convert_to_tensor=False, show_progress_bar=False)
    all_embeddings.extend(embeddings)
```

### 2. FAISS 최적화

```python
# L2 정규화로 코사인 유사도 계산
faiss.normalize_L2(embeddings_array)

# IndexFlatIP 사용 (Inner Product)
index = faiss.IndexFlatIP(dimension)
index.add(embeddings_array)
```

### 3. 에러 핸들링

```python
def robust_retrieval(self, query: str, max_retries: int = 3) -> List[Dict]:
    """Robust retrieval with retry mechanism."""
    for attempt in range(max_retries):
        try:
            return self.retriever.retrieve(query, top_k=20)
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error(f"Retrieval failed after {max_retries} attempts: {e}")
                return []
            time.sleep(0.1 * (attempt + 1))  # Exponential backoff
```

## 📊 평가 시스템

### F1 Score 계산

```python
def f1_score_multi(pred: str, gold_list: List[str]) -> float:
    """F1 score against multiple possible answers (take max)."""
    pred_tokens = set(pred.lower().split())
    
    if not pred_tokens:
        return 0.0
    
    max_f1 = 0.0
    for gold in gold_list:
        gold_tokens = set(gold.lower().split())
        
        if not gold_tokens:
            continue
        
        common = pred_tokens.intersection(gold_tokens)
        
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gold_tokens)
        
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
            max_f1 = max(max_f1, f1)
    
    return max_f1
```

## 🐛 디버깅 가이드

### 일반적인 문제들

1. **Document ID 타입 불일치**
   ```python
   # 문제: numpy.int64 vs str
   doc = documents.get(doc_id)  # ❌
   
   # 해결: 명시적 변환
   doc = documents.get(str(doc_id))  # ✅
   ```

2. **FAISS 인덱스 불일치**
   ```bash
   # 문제: 인덱스와 문서 수 불일치
   Index vectors: 20,233
   Documents: 19,029
   
   # 해결: 인덱스 재구축
   python src/scripts/extract_squad_passages.py
   ```

3. **메모리 부족**
   ```python
   # 문제: 전체 데이터셋 로드
   all_data = load_dataset("squad_v2")
   
   # 해결: 스트리밍 로드
   for item in tqdm(data, desc="Processing"):
       process_item(item)
   ```

## 🔍 모니터링 및 로깅

### 성능 추적

```python
def track_performance(func):
    """Performance tracking decorator."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        latency = time.time() - start_time
        
        logger.info(f"{func.__name__} completed in {latency:.3f}s")
        return result
    return wrapper
```

### 시스템 상태 체크

```python
def health_check(self) -> Dict[str, bool]:
    """System health check."""
    return {
        "faiss_index_loaded": self.retriever.faiss_index is not None,
        "documents_available": len(self.documents) > 0,
        "llm_provider_ready": self.llm_provider is not None,
        "cache_available": self.cache is not None
    }
```

## 📈 확장성 고려사항

### 1. 분산 처리
- **FAISS 샤딩**: 대용량 인덱스 분할
- **병렬 검색**: 멀티프로세싱 활용
- **캐시 분산**: Redis 클러스터 구성

### 2. 실시간 업데이트
- **증분 인덱싱**: 새 문서 추가 지원
- **Hot reload**: 서비스 중단 없는 업데이트
- **A/B 테스팅**: 점진적 알고리즘 배포

### 3. 모니터링
- **성능 메트릭**: 응답시간, 처리량, 정확도
- **오류 추적**: 실패 패턴 분석
- **사용자 피드백**: 품질 개선 루프

---
*이 가이드는 AMS-RAG 시스템의 핵심 구현 사항들을 다룹니다. 추가 질문이나 구체적인 구현 도움이 필요하시면 언제든 문의해주세요.* 
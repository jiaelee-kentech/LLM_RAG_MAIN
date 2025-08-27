원본: "What is machine learning?"
실패 예시: "How would you define machine learning concepts?"

문제점:
- "concepts"라는 불필요한 단어 추가로 의미 변화
- 더 복잡하고 모호한 표현으로 변경
- 검색 시 관련 없는 문서들을 가져올 가능성 증가

원본: "What demographic changes occurred in Philadelphia during the last decade?"
실패 예시: "What population shifts happened in Philadelphia?"

문제점:
- "during the last decade" (시간 정보) 누락
- "demographic changes" → "population shifts" (의미 축소)
- 핵심 정보가 빠져서 정확한 답변 불가능

원본: "How does artificial intelligence work?"
실패 예시: "How does AI work?"

문제점:
- 단순히 약어로 바꾼 것뿐
- 검색 다양성에 도움이 안 됨
- 품질 점수가 낮게 나옴

원본: "What are the historical roots of Western classical music?"
실패 예시: "Historical Western classical music roots what are?"

문제점:
- 문법적으로 잘못된 구조
- 의문문 형태 파괴
- 언어적 품질 점수 0에 가까움

원본: "What is machine learning?"
좋은 예: "Can you explain what machine learning is?"

1. 의미 유사도: 0.85
   → 원본과 의미가 거의 동일 (SentenceTransformer 임베딩 비교)

2. 다양성 점수: 0.42
   → 다른 paraphrase들과 충분히 다름 (1 - 최대유사도)

3. 언어적 품질: 0.78
   - 문법 점수: 1.0 (의문문 구조 유지)
   - 유창성: 0.9 (자연스러운 문장)
   - 어휘 다양성: 0.6 (새로운 단어 사용)
   - 길이 적절성: 0.8 (원본과 비슷한 길이)
   → 평균: (1.0 + 0.9 + 0.6 + 0.8) / 4 = 0.825

4. 도메인 적합성: 0.9
   → "machine learning" 키워드 보존 + "explain" 추가

종합 점수 = (0.85 × 0.35) + (0.42 × 0.25) + (0.78 × 0.25) + (0.9 × 0.15)
         = 0.2975 + 0.105 + 0.195 + 0.135
         = 0.733 ✅ (통과: 0.65 이상)
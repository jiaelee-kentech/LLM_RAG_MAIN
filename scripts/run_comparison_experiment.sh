#!/bin/bash

# 3개 데이터셋에서 제안 알고리즘과 바닐라 RAG 비교 실험 실행 스크립트

echo "=========================================="
echo "🚀 Multi-Dataset RAG Comparison Experiment"
echo "=========================================="

# 환경 변수 확인
if [ -z "$OPENAI_API_KEY" ]; then
    echo "❌ Error: OPENAI_API_KEY not set"
    echo "Please run: export OPENAI_API_KEY='your-api-key'"
    exit 1
fi

# Python 환경 확인
if ! command -v python &> /dev/null; then
    echo "❌ Error: Python not found"
    exit 1
fi

# 실험 디렉토리 생성
mkdir -p experiments/multi_dataset_results

# 실험 실행
echo ""
echo "📊 Running experiments on 3 datasets..."
echo "- SQuAD v2"
echo "- Natural Questions (simulated)"
echo "- TriviaQA (simulated)"
echo ""

# 기본 실행 (50개 샘플)
python src/scripts/multi_dataset_experiment.py \
    --llm-provider openai \
    --num-samples 50 \
    --cache-dir src/data/cache

# 실행 결과 확인
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Experiment completed successfully!"
    echo ""
    echo "📁 Results saved in:"
    echo "   - experiments/multi_dataset_results/"
    echo ""
    echo "📊 Visualizations:"
    ls -la experiments/multi_dataset_results/*.png 2>/dev/null
else
    echo ""
    echo "❌ Experiment failed. Please check the error messages above."
fi
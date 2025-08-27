#!/bin/bash
# Unified RAG Experiment Runner

echo "🚀 Running Unified RAG Experiment"
echo "================================"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Run the unified experiment
echo "Starting experiment..."
python3 src/scripts/unified_experiment_system.py \
    --dataset squad \
    --llm-provider openai \
    --save-results

echo ""
echo "✅ Experiment completed!"
echo "Check experiments/results/ for detailed results." 
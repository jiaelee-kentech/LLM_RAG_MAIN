#!/bin/bash
# Generate Paraphrase Cache Script

echo "🚀 Generating Paraphrase Cache"
echo "=============================="

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Default settings
NUM_PARAPHRASES=10
LLM_PROVIDER="openai"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --num-paraphrases)
            NUM_PARAPHRASES="$2"
            shift 2
            ;;
        --llm-provider)
            LLM_PROVIDER="$2"
            shift 2
            ;;
        --validate)
            VALIDATE_ONLY=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo ""
echo "Settings:"
echo "  Number of paraphrases: $NUM_PARAPHRASES"
echo "  LLM Provider: $LLM_PROVIDER"
echo ""

# Check for API key
if [ "$LLM_PROVIDER" = "openai" ] && [ -z "$OPENAI_API_KEY" ]; then
    echo "❌ Error: OPENAI_API_KEY not set!"
    echo "Please run: export OPENAI_API_KEY='your-api-key'"
    exit 1
fi

# Run the generator
if [ "$VALIDATE_ONLY" = true ]; then
    echo "🔍 Validating existing cache..."
    python3 src/scripts/generate_paraphrase_cache.py --validate
else
    echo "🔧 Generating paraphrase cache..."
    echo "⚠️ This will make API calls and may take a few minutes..."
    echo ""
    
    python3 src/scripts/generate_paraphrase_cache.py \
        --num-paraphrases "$NUM_PARAPHRASES" \
        --llm-provider "$LLM_PROVIDER"
fi

echo ""
echo "✅ Done!"
echo ""
echo "Next steps:"
echo "1. Run experiments with: ./run_unified_experiment.sh"
echo "2. The cached paraphrases will be used automatically"
echo "3. This will significantly speed up experiments!" 
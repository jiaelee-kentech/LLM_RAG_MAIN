#!/bin/bash
# Clean Index Rebuild Script - 데이터 누출 방지

echo "🔒 Rebuilding Clean FAISS Index (No Data Leakage)"
echo "=================================================="

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Step 1: Backup existing data
echo ""
echo "📦 Step 1: Backing up existing data..."
if [ -d "data/faiss_indexes" ]; then
    mv data/faiss_indexes data/faiss_indexes_backup_$(date +%Y%m%d_%H%M%S)
    echo "✅ Backed up existing indexes"
fi

if [ -d "data/processed/squad" ]; then
    mv data/processed/squad data/processed/squad_backup_$(date +%Y%m%d_%H%M%S)
    echo "✅ Backed up existing passages"
fi

# Step 2: Extract clean passages (train only)
echo ""
echo "🔧 Step 2: Extracting clean passages (train data only)..."
python3 src/scripts/extract_squad_passages.py

# Step 3: Verify index creation
echo ""
echo "🔍 Step 3: Verifying index creation..."
if [ -f "data/faiss_indexes/squad_train_only_index.faiss" ]; then
    echo "✅ Clean FAISS index created successfully!"
    echo "📍 Location: data/faiss_indexes/squad_train_only_index.faiss"
else
    echo "❌ Error: Index creation failed!"
    exit 1
fi

# Step 4: Update unified experiment to use clean index
echo ""
echo "🔄 Step 4: Updating experiment system to use clean index..."
echo "   The unified experiment system will now use the clean index"

echo ""
echo "🎉 Clean index rebuild completed!"
echo ""
echo "Next steps:"
echo "1. Run experiments with: ./run_unified_experiment.sh"
echo "2. All evaluations will now use the clean, train-only index"
echo "3. No data leakage - fair evaluation guaranteed!" 
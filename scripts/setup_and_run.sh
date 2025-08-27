#!/bin/bash

# setup_and_run.sh
# Comprehensive setup and execution script for RAG evaluation

echo "=== RAG System Setup and Evaluation Script ==="
echo

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p src/data/indexes
mkdir -p src/data/cache
mkdir -p src/data/results
mkdir -p src/data/evaluation_results

# Check for environment variables
if [ -z "$OPENAI_API_KEY" ]; then
    echo
    echo "WARNING: OPENAI_API_KEY not set!"
    echo "Please set it with: export OPENAI_API_KEY='your-key-here'"
    echo
fi

# Menu for user
echo
echo "What would you like to do?"
echo "1) Run quick test (10 samples on SQuAD v2)"
echo "2) Build FAISS index for a dataset"
echo "3) Run comprehensive evaluation"
echo "4) Run custom evaluation"
echo "5) Exit"
echo

read -p "Enter your choice (1-5): " choice

case $choice in
    1)
        echo "Running quick test..."
        python src/scripts/quick_test.py
        ;;
    2)
        echo "Available datasets: squad_v2, natural_questions, trivia_qa"
        read -p "Enter dataset name: " dataset
        read -p "Enter sample size (or press Enter for all): " sample_size
        
        if [ -z "$sample_size" ]; then
            python src/scripts/build_faiss_index.py --dataset $dataset
        else
            python src/scripts/build_faiss_index.py --dataset $dataset --sample_size $sample_size
        fi
        ;;
    3)
        echo "Running comprehensive evaluation..."
        echo "This will evaluate on squad_v2 and trivia_qa with sample sizes [50, 100, 200]"
        read -p "Continue? (y/n): " confirm
        
        if [ "$confirm" = "y" ]; then
            python src/scripts/run_comprehensive_evaluation.py
        fi
        ;;
    4)
        read -p "Enter datasets (space-separated, e.g., squad_v2 trivia_qa): " datasets
        read -p "Enter sample sizes (space-separated, e.g., 50 100 200): " sizes
        read -p "Enter output directory (default: src/data/evaluation_results): " output_dir
        
        if [ -z "$output_dir" ]; then
            output_dir="src/data/evaluation_results"
        fi
        
        python src/scripts/run_comprehensive_evaluation.py \
            --datasets $datasets \
            --sample_sizes $sizes \
            --output_dir $output_dir
        ;;
    5)
        echo "Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid choice!"
        exit 1
        ;;
esac

echo
echo "Done! Check the results in src/data/" 
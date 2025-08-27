# RAG Project Structure and Organization

## Overview

This document describes the organized structure of the RAG (Retrieval-Augmented Generation) project after refactoring for better maintainability and experiment tracking.

## Directory Structure

```
llm_rag/
├── .env                     # API keys and environment variables (git-ignored)
├── .gitignore              # Git ignore configuration
├── requirements.txt        # Python dependencies
├── README.md              # Main project documentation
├── README_PROJECT_STRUCTURE.md  # This file
│
├── src/                   # Source code
│   ├── __init__.py
│   ├── run_experiment.py  # Main experiment runner with result tracking
│   │
│   ├── config/            # Configuration files
│   │   ├── __init__.py
│   │   ├── settings.py    # Environment settings (loads from .env)
│   │   └── model_paths.py # Model path configurations
│   │
│   ├── modules/           # Core RAG modules
│   │   ├── __init__.py
│   │   ├── data_loader.py         # Dataset loading and processing
│   │   ├── llm_factory.py         # Multi-model LLM factory
│   │   ├── paraphrase_multi.py    # Multi-model paraphrase generation
│   │   ├── paraphrase.py          # [Deprecated] Legacy paraphrase module
│   │   ├── retrieval.py           # Document retrieval (FAISS + Elasticsearch)
│   │   ├── semantic_similarity.py  # Semantic filtering
│   │   ├── rerank.py              # Document reranking
│   │   ├── generation_multi.py    # Multi-model answer generation
│   │   ├── generation.py          # [Deprecated] Legacy generation module
│   │   ├── optimization.py        # Performance optimization
│   │   └── evaluation.py          # Evaluation metrics
│   │
│   ├── utils/             # Utility modules
│   │   ├── __init__.py
│   │   └── result_manager.py      # Experiment result management
│   │
│   └── scripts/           # Standalone scripts
│       ├── build_faiss_index.py
│       ├── test_gemini.py
│       └── compare_models.py
│
├── experiments/           # Experiment results (git-ignored)
│   └── YYYYMMDD_HHMMSS_experiment_name/
│       ├── metadata.json           # Experiment metadata
│       ├── aggregate_results.json  # Summary results
│       ├── report.md              # Human-readable report
│       ├── data/                  # Raw data and results
│       │   ├── detailed_results.csv
│       │   └── detailed_results.parquet
│       ├── visualizations/        # Plots and figures
│       │   ├── metrics_distribution.png
│       │   └── performance_stability.png
│       ├── models/               # Saved models/artifacts
│       └── logs/                # Execution logs
│
└── tests/                # Unit tests
    ├── __init__.py
    └── test_*.py

```

## Key Changes and Improvements

### 1. **Centralized Experiment Management**
- New `ResultManager` class in `src/utils/result_manager.py`
- Timestamped experiment directories for reproducibility
- Automatic cleanup of old experiments

### 2. **Unified Execution Script**
- `src/run_experiment.py` replaces scattered scripts
- Supports multiple experiment types:
  - Full pipeline evaluation
  - Model comparison
  - Ablation studies

### 3. **Multi-Model Support**
- `llm_factory.py` provides unified interface for:
  - OpenAI (GPT-3.5, GPT-4)
  - Google Gemini
  - Anthropic Claude
  - HuggingFace models
- Easy model switching via command line

### 4. **Environment Management**
- `.env` file for API keys (no more export commands)
- `python-dotenv` automatically loads environment variables
- Secure key management with `.gitignore`

### 5. **Deprecated Modules**
- `generation.py` → use `generation_multi.py`
- `paraphrase.py` → use `paraphrase_multi.py`
- Legacy modules wrapped for backward compatibility

## Usage Examples

### Run Full RAG Pipeline
```bash
python src/run_experiment.py \
    --experiment full_pipeline \
    --dataset squad_v2 \
    --samples 100 \
    --provider gemini \
    --model gemini-1.5-flash \
    --description "Testing Gemini Flash on SQuAD"
```

### Compare Multiple Models
```bash
python src/run_experiment.py \
    --experiment model_comparison \
    --dataset squad_v2 \
    --samples 50
```

### Quick Test with Gemini
```bash
python src/scripts/test_gemini.py
```

## Experiment Results

Each experiment creates a timestamped directory with:
- **metadata.json**: Experiment configuration
- **aggregate_results.json**: Summary metrics
- **report.md**: Human-readable report
- **data/**: Detailed results in CSV and Parquet
- **visualizations/**: Performance plots
- **models/**: Saved artifacts

## Best Practices

1. **Always use `run_experiment.py`** for experiments
2. **Check `.env`** before running (API keys)
3. **Review results** in `experiments/` directory
4. **Use descriptive experiment names**
5. **Clean up old experiments** periodically

## Environment Setup

1. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up API keys in `.env`:
   ```
   OPENAI_API_KEY=your_key_here
   GOOGLE_API_KEY=your_key_here
   ANTHROPIC_API_KEY=your_key_here
   ```

4. Run experiments!

## Future Improvements

- [ ] Add MLflow integration for experiment tracking
- [ ] Implement distributed processing for large datasets
- [ ] Add more visualization types
- [ ] Create web dashboard for results
- [ ] Add automated hyperparameter tuning 
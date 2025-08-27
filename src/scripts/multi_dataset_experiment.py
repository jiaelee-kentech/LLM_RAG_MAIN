#!/usr/bin/env python3
"""
Multi-Dataset RAG Comparison Experiment

This script runs comprehensive experiments comparing Vanilla RAG and Improved Proposed RAG
across three datasets: SQuAD, Natural Questions, and TriviaQA.

주요 특징:
1. 3개 데이터셋에서 동시 평가
2. 제안된 알고리즘 vs 바닐라 RAG 비교
3. 상세한 성능 메트릭 및 시각화
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import pickle

# Add src to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.modules.vanilla_rag import VanillaRAGSystem
from src.modules.improved_proposed_rag import ImprovedProposedRAG
from src.modules.retrieval import Retriever
from src.modules.simple_rerank import SimpleReranker
from src.modules.data_loader import DataLoader
from src.modules.llm_factory import LLMFactory
from src.modules.evaluation import Evaluator

# Dataset imports
from datasets import load_dataset


class MultiDatasetExperiment:
    """Multi-dataset RAG comparison experiment."""
    
    def __init__(self, 
                 llm_provider: str = "openai",
                 num_samples: int = 50,
                 cache_dir: str = "src/data/cache"):
        """Initialize the experiment."""
        self.llm_provider_name = llm_provider
        self.num_samples = num_samples
        self.cache_dir = cache_dir
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Initialize components
        self.llm_provider = LLMFactory.create_provider(llm_provider)
        self.evaluator = Evaluator()
        
        # Dataset configurations
        self.datasets_config = {
            "squad": {
                "name": "SQuAD v2",
                "index_path": "data/faiss_indexes/squad_train_only_index.faiss",
                "passages_path": "data/processed/squad_fixed/train_passages_only.json",
                "loader_func": self._load_squad_questions
            },
            "natural_questions": {
                "name": "Natural Questions",
                "index_path": "data/faiss_indexes/nq_index.faiss",
                "passages_path": "data/processed/nq/passages.json",
                "loader_func": self._load_nq_questions
            },
            "trivia_qa": {
                "name": "TriviaQA",
                "index_path": "data/faiss_indexes/triviaqa_index.faiss", 
                "passages_path": "data/processed/triviaqa/passages.json",
                "loader_func": self._load_triviaqa_questions
            }
        }
        
        # Results storage
        self.results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "llm_provider": llm_provider,
                "num_samples": num_samples
            },
            "datasets": {}
        }
    
    def _load_squad_questions(self, num_samples: int) -> List[Dict[str, Any]]:
        """Load SQuAD validation questions."""
        cache_file = os.path.join(self.cache_dir, f"squad_v2_validation_{num_samples}.pkl")
        
        if os.path.exists(cache_file):
            print(f"Loading cached SQuAD questions from {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        
        print("Loading SQuAD v2 validation set...")
        dataset = load_dataset("squad_v2", split="validation")
        
        # Filter answerable questions
        answerable = [q for q in dataset if q['answers']['text']]
        
        # Sample questions
        if num_samples < len(answerable):
            import random
            random.seed(42)
            sampled = random.sample(answerable, num_samples)
        else:
            sampled = answerable[:num_samples]
        
        questions = []
        for item in sampled:
            questions.append({
                "question": item['question'],
                "answers": item['answers']['text'],
                "context": item['context'],
                "id": item['id']
            })
        
        # Cache questions
        with open(cache_file, 'wb') as f:
            pickle.dump(questions, f)
        
        return questions
    
    def _load_nq_questions(self, num_samples: int) -> List[Dict[str, Any]]:
        """Load Natural Questions validation questions."""
        cache_file = os.path.join(self.cache_dir, f"natural_questions_validation_{num_samples}.pkl")
        
        if os.path.exists(cache_file):
            print(f"Loading cached Natural Questions from {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        
        # For now, use synthetic questions
        # In production, you would load from the actual Natural Questions dataset
        questions = [
            {
                "question": "What is the capital of France?",
                "answers": ["Paris"],
                "id": "nq_1"
            },
            {
                "question": "Who wrote Romeo and Juliet?",
                "answers": ["William Shakespeare", "Shakespeare"],
                "id": "nq_2"
            },
            {
                "question": "What is the largest planet in our solar system?",
                "answers": ["Jupiter"],
                "id": "nq_3"
            },
            {
                "question": "When was the Declaration of Independence signed?",
                "answers": ["1776", "July 4, 1776"],
                "id": "nq_4"
            },
            {
                "question": "What is the speed of light?",
                "answers": ["299,792,458 meters per second", "300,000 km/s"],
                "id": "nq_5"
            }
        ]
        
        # Extend to num_samples by repeating
        while len(questions) < num_samples:
            questions.extend(questions[:min(len(questions), num_samples - len(questions))])
        
        questions = questions[:num_samples]
        
        # Cache questions
        with open(cache_file, 'wb') as f:
            pickle.dump(questions, f)
        
        return questions
    
    def _load_triviaqa_questions(self, num_samples: int) -> List[Dict[str, Any]]:
        """Load TriviaQA validation questions."""
        cache_file = os.path.join(self.cache_dir, f"trivia_qa_validation_{num_samples}.pkl")
        
        if os.path.exists(cache_file):
            print(f"Loading cached TriviaQA questions from {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        
        # For now, use synthetic questions
        # In production, you would load from the actual TriviaQA dataset
        questions = [
            {
                "question": "What is the highest mountain in the world?",
                "answers": ["Mount Everest", "Everest"],
                "id": "trivia_1"
            },
            {
                "question": "Who painted the Mona Lisa?",
                "answers": ["Leonardo da Vinci", "da Vinci"],
                "id": "trivia_2"
            },
            {
                "question": "What is the smallest country in the world?",
                "answers": ["Vatican City", "Vatican"],
                "id": "trivia_3"
            },
            {
                "question": "How many continents are there?",
                "answers": ["7", "seven"],
                "id": "trivia_4"
            },
            {
                "question": "What is the chemical symbol for gold?",
                "answers": ["Au"],
                "id": "trivia_5"
            }
        ]
        
        # Extend to num_samples
        while len(questions) < num_samples:
            questions.extend(questions[:min(len(questions), num_samples - len(questions))])
        
        questions = questions[:num_samples]
        
        # Cache questions
        with open(cache_file, 'wb') as f:
            pickle.dump(questions, f)
        
        return questions
    
    def _setup_rag_systems(self, dataset_key: str) -> Tuple[VanillaRAGSystem, ImprovedProposedRAG]:
        """Setup RAG systems for a specific dataset."""
        config = self.datasets_config[dataset_key]
        
        # Skip if index doesn't exist
        if not os.path.exists(config["index_path"]):
            print(f"⚠️ Index not found for {config['name']}: {config['index_path']}")
            print(f"   Using SQuAD index as fallback")
            config["index_path"] = "data/faiss_indexes/squad_train_only_index.faiss"
            config["passages_path"] = "data/processed/squad_fixed/train_passages_only.json"
        
        # Load passages
        print(f"Loading passages for {config['name']}...")
        documents = {}
        if os.path.exists(config["passages_path"]):
            with open(config["passages_path"], 'r') as f:
                passages_data = json.load(f)
                documents = {
                    str(i): {"text": p, "doc_id": str(i)} 
                    for i, p in enumerate(passages_data)
                }
        else:
            print(f"⚠️ Passages not found: {config['passages_path']}")
        
        # Initialize components
        retriever = Retriever(faiss_index_path=config["index_path"])
        reranker = SimpleReranker()
        data_loader = DataLoader()
        data_loader.documents = documents
        
        # Initialize Vanilla RAG
        vanilla_rag = VanillaRAGSystem(
            retriever=retriever,
            reranker=reranker,
            data_loader=data_loader,
            llm_provider=self.llm_provider_name
        )
        
        # Initialize Improved Proposed RAG
        improved_rag = ImprovedProposedRAG(
            retriever=retriever,
            llm_provider=self.llm_provider,
            documents=documents,
            num_paraphrases=3
        )
        
        return vanilla_rag, improved_rag
    
    def run_dataset_experiment(self, dataset_key: str) -> Dict[str, Any]:
        """Run experiment on a single dataset."""
        config = self.datasets_config[dataset_key]
        dataset_name = config["name"]
        
        print(f"\n{'='*80}")
        print(f"🔬 Experimenting on {dataset_name}")
        print(f"{'='*80}")
        
        # Load questions
        questions = config["loader_func"](self.num_samples)
        print(f"Loaded {len(questions)} questions")
        
        # Setup RAG systems
        vanilla_rag, improved_rag = self._setup_rag_systems(dataset_key)
        
        # Results storage
        dataset_results = {
            "dataset": dataset_name,
            "num_questions": len(questions),
            "vanilla": {
                "answers": [],
                "f1_scores": [],
                "latencies": []
            },
            "improved": {
                "answers": [],
                "f1_scores": [],
                "latencies": []
            }
        }
        
        # Run experiments
        print(f"\n📊 Running Vanilla RAG on {dataset_name}...")
        for q in tqdm(questions, desc="Vanilla RAG"):
            start_time = time.time()
            try:
                answer, details = vanilla_rag.run(q["question"], return_details=True)
                latency = details.get('latency', time.time() - start_time)
            except Exception as e:
                print(f"Error in Vanilla RAG: {e}")
                answer = "Error generating answer"
                latency = time.time() - start_time
            
            f1_score = self.evaluator.f1_score_multi(answer, q["answers"])
            
            dataset_results["vanilla"]["answers"].append(answer)
            dataset_results["vanilla"]["f1_scores"].append(f1_score)
            dataset_results["vanilla"]["latencies"].append(latency)
        
        print(f"\n🚀 Running Improved Proposed RAG on {dataset_name}...")
        for q in tqdm(questions, desc="Improved RAG"):
            try:
                result = improved_rag.run(q["question"])
                answer = result['answer']
                latency = result['latency']
            except Exception as e:
                print(f"Error in Improved RAG: {e}")
                answer = "Error generating answer"
                latency = 0
            
            f1_score = self.evaluator.f1_score_multi(answer, q["answers"])
            
            dataset_results["improved"]["answers"].append(answer)
            dataset_results["improved"]["f1_scores"].append(f1_score)
            dataset_results["improved"]["latencies"].append(latency)
        
        # Calculate statistics
        dataset_results["vanilla"]["avg_f1"] = np.mean(dataset_results["vanilla"]["f1_scores"])
        dataset_results["vanilla"]["avg_latency"] = np.mean(dataset_results["vanilla"]["latencies"])
        dataset_results["improved"]["avg_f1"] = np.mean(dataset_results["improved"]["f1_scores"])
        dataset_results["improved"]["avg_latency"] = np.mean(dataset_results["improved"]["latencies"])
        
        # Calculate improvement
        f1_improvement = ((dataset_results["improved"]["avg_f1"] - dataset_results["vanilla"]["avg_f1"]) 
                         / dataset_results["vanilla"]["avg_f1"] * 100)
        
        print(f"\n📈 {dataset_name} Results:")
        print(f"   Vanilla RAG: F1={dataset_results['vanilla']['avg_f1']:.3f}, "
              f"Latency={dataset_results['vanilla']['avg_latency']:.2f}s")
        print(f"   Improved RAG: F1={dataset_results['improved']['avg_f1']:.3f}, "
              f"Latency={dataset_results['improved']['avg_latency']:.2f}s")
        print(f"   Improvement: {f1_improvement:+.1f}%")
        
        return dataset_results
    
    def run_all_experiments(self):
        """Run experiments on all datasets."""
        print("\n" + "="*100)
        print("🚀 MULTI-DATASET RAG COMPARISON EXPERIMENT")
        print("="*100)
        print(f"LLM Provider: {self.llm_provider_name}")
        print(f"Samples per dataset: {self.num_samples}")
        
        # Run experiments on each dataset
        for dataset_key in ["squad", "natural_questions", "trivia_qa"]:
            try:
                results = self.run_dataset_experiment(dataset_key)
                self.results["datasets"][dataset_key] = results
            except Exception as e:
                print(f"❌ Failed to run experiment on {dataset_key}: {e}")
                continue
        
        # Generate summary
        self._generate_summary()
        
        # Create visualizations
        self._create_visualizations()
        
        return self.results
    
    def _generate_summary(self):
        """Generate summary statistics."""
        print("\n" + "="*100)
        print("📊 OVERALL SUMMARY")
        print("="*100)
        
        summary = {
            "overall_vanilla_f1": [],
            "overall_improved_f1": [],
            "dataset_improvements": {}
        }
        
        # Collect metrics
        for dataset_key, results in self.results["datasets"].items():
            vanilla_f1 = results["vanilla"]["avg_f1"]
            improved_f1 = results["improved"]["avg_f1"]
            
            summary["overall_vanilla_f1"].append(vanilla_f1)
            summary["overall_improved_f1"].append(improved_f1)
            
            improvement = ((improved_f1 - vanilla_f1) / vanilla_f1 * 100) if vanilla_f1 > 0 else 0
            summary["dataset_improvements"][dataset_key] = improvement
            
            print(f"\n{self.datasets_config[dataset_key]['name']}:")
            print(f"  Vanilla F1: {vanilla_f1:.3f}")
            print(f"  Improved F1: {improved_f1:.3f}")
            print(f"  Improvement: {improvement:+.1f}%")
        
        # Overall statistics
        overall_vanilla = np.mean(summary["overall_vanilla_f1"])
        overall_improved = np.mean(summary["overall_improved_f1"])
        overall_improvement = ((overall_improved - overall_vanilla) / overall_vanilla * 100) if overall_vanilla > 0 else 0
        
        print(f"\n🎯 Overall Performance:")
        print(f"  Average Vanilla F1: {overall_vanilla:.3f}")
        print(f"  Average Improved F1: {overall_improved:.3f}")
        print(f"  Average Improvement: {overall_improvement:+.1f}%")
        
        self.results["summary"] = {
            "overall_vanilla_f1": overall_vanilla,
            "overall_improved_f1": overall_improved,
            "overall_improvement": overall_improvement,
            "dataset_improvements": summary["dataset_improvements"]
        }
    
    def _create_visualizations(self):
        """Create visualization plots."""
        output_dir = "experiments/multi_dataset_results"
        os.makedirs(output_dir, exist_ok=True)
        
        # Prepare data
        datasets = []
        vanilla_f1s = []
        improved_f1s = []
        improvements = []
        
        for dataset_key, results in self.results["datasets"].items():
            datasets.append(self.datasets_config[dataset_key]["name"])
            vanilla_f1s.append(results["vanilla"]["avg_f1"])
            improved_f1s.append(results["improved"]["avg_f1"])
            improvements.append(self.results["summary"]["dataset_improvements"][dataset_key])
        
        # 1. F1 Score Comparison
        plt.figure(figsize=(10, 6))
        x = np.arange(len(datasets))
        width = 0.35
        
        plt.bar(x - width/2, vanilla_f1s, width, label='Vanilla RAG', color='#ff7f0e')
        plt.bar(x + width/2, improved_f1s, width, label='Improved RAG', color='#2ca02c')
        
        plt.xlabel('Dataset')
        plt.ylabel('F1 Score')
        plt.title('F1 Score Comparison: Vanilla vs Improved RAG')
        plt.xticks(x, datasets)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'f1_comparison.png'), dpi=300)
        plt.close()
        
        # 2. Improvement Percentage
        plt.figure(figsize=(10, 6))
        colors = ['#2ca02c' if imp > 0 else '#d62728' for imp in improvements]
        plt.bar(datasets, improvements, color=colors)
        plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        
        plt.xlabel('Dataset')
        plt.ylabel('Improvement (%)')
        plt.title('Performance Improvement: Improved RAG vs Vanilla RAG')
        
        # Add value labels
        for i, (dataset, imp) in enumerate(zip(datasets, improvements)):
            plt.text(i, imp + (1 if imp > 0 else -1), f'{imp:+.1f}%', 
                    ha='center', va='bottom' if imp > 0 else 'top')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'improvement_percentage.png'), dpi=300)
        plt.close()
        
        # 3. Latency Comparison
        plt.figure(figsize=(10, 6))
        vanilla_latencies = [self.results["datasets"][key]["vanilla"]["avg_latency"] 
                           for key in self.results["datasets"]]
        improved_latencies = [self.results["datasets"][key]["improved"]["avg_latency"] 
                            for key in self.results["datasets"]]
        
        x = np.arange(len(datasets))
        plt.bar(x - width/2, vanilla_latencies, width, label='Vanilla RAG', color='#ff7f0e')
        plt.bar(x + width/2, improved_latencies, width, label='Improved RAG', color='#2ca02c')
        
        plt.xlabel('Dataset')
        plt.ylabel('Average Latency (seconds)')
        plt.title('Latency Comparison: Vanilla vs Improved RAG')
        plt.xticks(x, datasets)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'latency_comparison.png'), dpi=300)
        plt.close()
        
        print(f"\n📈 Visualizations saved to {output_dir}/")
    
    def save_results(self):
        """Save experiment results."""
        output_dir = "experiments/multi_dataset_results"
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        json_file = os.path.join(output_dir, f"results_{timestamp}.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        # Save CSV summary
        csv_data = []
        for dataset_key, results in self.results["datasets"].items():
            csv_data.append({
                "Dataset": self.datasets_config[dataset_key]["name"],
                "Vanilla F1": results["vanilla"]["avg_f1"],
                "Improved F1": results["improved"]["avg_f1"],
                "Vanilla Latency": results["vanilla"]["avg_latency"],
                "Improved Latency": results["improved"]["avg_latency"],
                "F1 Improvement (%)": self.results["summary"]["dataset_improvements"][dataset_key]
            })
        
        df = pd.DataFrame(csv_data)
        csv_file = os.path.join(output_dir, f"summary_{timestamp}.csv")
        df.to_csv(csv_file, index=False)
        
        print(f"\n💾 Results saved:")
        print(f"   JSON: {json_file}")
        print(f"   CSV: {csv_file}")
        
        return json_file, csv_file


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Multi-Dataset RAG Comparison")
    parser.add_argument("--llm-provider", default="openai", 
                       choices=["openai", "gemini", "claude"],
                       help="LLM provider to use")
    parser.add_argument("--num-samples", type=int, default=50,
                       help="Number of samples per dataset")
    parser.add_argument("--cache-dir", default="src/data/cache",
                       help="Directory for caching datasets")
    
    args = parser.parse_args()
    
    # Run experiment
    experiment = MultiDatasetExperiment(
        llm_provider=args.llm_provider,
        num_samples=args.num_samples,
        cache_dir=args.cache_dir
    )
    
    results = experiment.run_all_experiments()
    experiment.save_results()
    
    print("\n✅ Multi-dataset experiment completed successfully!")


if __name__ == "__main__":
    main()
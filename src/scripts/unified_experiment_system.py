#!/usr/bin/env python3
"""
Unified RAG Experiment System

This system runs comprehensive experiments comparing:
1. Vanilla RAG (baseline)
2. Proposed AMS-RAG (original with all features)
3. Improved Proposed RAG (optimized version)

It provides detailed performance metrics and analysis.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Tuple

# Add src to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.modules.vanilla_rag import VanillaRAGSystem
from src.modules.proposed_rag import ProposedRAGSystem
from src.modules.improved_proposed_rag import ImprovedProposedRAG
from src.modules.cached_paraphrase_rag import CachedParaphraseRAG
from src.modules.retrieval import Retriever
from src.modules.simple_rerank import SimpleReranker
from src.modules.data_loader import DataLoader
from src.modules.llm_factory import LLMFactory
from src.modules.evaluation import Evaluator


class UnifiedExperimentSystem:
    """Unified system for running comprehensive RAG experiments."""
    
    def __init__(self, 
                 index_path: str = "data/faiss_indexes/squad_train_only_index.faiss",
                 passages_path: str = "data/processed/squad_fixed/train_passages_only.json",
                 dataset: str = "squad",
                 llm_provider: str = "openai"):
        """Initialize the experiment system."""
        self.dataset = dataset
        self.llm_provider_name = llm_provider
        
        # Initialize data loader
        self.data_loader = DataLoader()
        
        # Load documents for retriever
        print(f"Loading passages from {passages_path}...")
        if os.path.exists(passages_path):
            with open(passages_path, 'r') as f:
                passages_data = json.load(f)
                # Convert to expected format (passages are strings, not dicts)
                self.data_loader.documents = {
                    str(i): {"text": p, "doc_id": str(i)} 
                    for i, p in enumerate(passages_data)
                }
        else:
            raise FileNotFoundError(f"Passages file not found: {passages_path}")
        
        # Initialize retriever
        self.retriever = Retriever(faiss_index_path=index_path)
        
        # Initialize reranker
        self.reranker = SimpleReranker()
        
        # Initialize LLM provider
        self.llm_provider = LLMFactory.create_provider(llm_provider)
        
        # Initialize evaluator
        self.evaluator = Evaluator()
        
        # Initialize RAG systems
        self._init_rag_systems()
    
    def _init_rag_systems(self):
        """Initialize all RAG systems."""
        print("Initializing RAG systems...")
        
        # Vanilla RAG
        self.vanilla_rag = VanillaRAGSystem(
            retriever=self.retriever,
            reranker=self.reranker,
            data_loader=self.data_loader,
            llm_provider=self.llm_provider_name
        )
        
        # Proposed AMS-RAG (original)
        self.proposed_rag = ProposedRAGSystem(
            retriever=self.retriever,
            reranker=self.reranker,
            data_loader=self.data_loader,
            llm_provider=self.llm_provider_name,
            num_paraphrases=5,
            num_generations=5,
            retrieval_top_k=20,
            rerank_top_k=5
        )
        
        # Improved Proposed RAG
        self.improved_rag = ImprovedProposedRAG(
            retriever=self.retriever,
            llm_provider=self.llm_provider,
            documents=self.data_loader.documents,
            num_paraphrases=3
        )
        
        # Cached Paraphrase RAG (빠른 실험용)
        self.cached_rag = CachedParaphraseRAG(
            retriever=self.retriever,
            llm_provider=self.llm_provider,
            documents=self.data_loader.documents,
            cache_path="data/paraphrase_cache/paraphrase_cache.json"
        )
    
    def get_test_questions(self) -> List[Dict[str, str]]:
        """Get test questions based on dataset."""
        if self.dataset == "squad":
            return [
                {
                    "question": "What demographic changes occurred in Philadelphia during the last decade?",
                    "reference": "Philadelphia experienced a large shift in its age profile during the last decade"
                },
                {
                    "question": "What are the historical roots of Western classical music?",
                    "reference": "The roots of Western classical music ultimately lie in ancient Egyptian and Mesopotamian music"
                },
                {
                    "question": "What did Hayek suggest about private investment in the 1930s?",
                    "reference": "In 1932 Hayek suggested that private investment in the public markets was a better road to wealth"
                },
                {
                    "question": "What is the northernmost region of Northwestern Europe?",
                    "reference": "Northwestern Europe, or Northwest Europe, is a loosely defined region of Europe, overlapping Northern and Western Europe. The region includes Iceland, Ireland, the United Kingdom, the Isle of Man, Belgium, the Netherlands, Northern Germany, Luxembourg, Northern France, Denmark, Norway, Sweden, and Finland"
                },
                {
                    "question": "What field of study did Bertrand Russell make contributions to at the beginning of the 20th century?",
                    "reference": "At the beginning of the 20th century, Bertrand Russell and Alfred North Whitehead published Principia Mathematica, which revolutionized formal logic"
                }
            ]
        else:
            # Default test questions
            return [
                {
                    "question": "What is machine learning?",
                    "reference": "Machine learning is a subset of artificial intelligence"
                },
                {
                    "question": "What is the capital of France?",
                    "reference": "Paris"
                }
            ]
    
    def run_single_experiment(self, 
                            rag_system: Any,
                            system_name: str,
                            questions: List[Dict[str, str]]) -> Dict[str, Any]:
        """Run experiment with a single RAG system."""
        print(f"\n{'='*60}")
        print(f"🔬 Testing {system_name}")
        print(f"{'='*60}")
        
        results = {
            "system": system_name,
            "timestamp": datetime.now().isoformat(),
            "questions": []
        }
        
        total_f1 = 0
        total_latency = 0
        
        for i, q_data in enumerate(questions):
            question = q_data["question"]
            reference = q_data["reference"]
            
            print(f"\n📝 Question {i+1}: {question}")
            print(f"   Reference: {reference}")
            
            # Run the system
            start_time = time.time()
            
            if isinstance(rag_system, (ImprovedProposedRAG, CachedParaphraseRAG)):
                # Improved RAG and Cached RAG return dict
                if isinstance(rag_system, CachedParaphraseRAG):
                    result = rag_system.run(question, dataset=self.dataset)
                else:
                    result = rag_system.run(question)
                answer = result['answer']
                latency = result['latency']
                details = result
            else:
                # Vanilla and Proposed RAG
                answer, details = rag_system.run(question, return_details=True)
                latency = details.get('latency', time.time() - start_time)
            
            # Evaluate
            f1_score = self.evaluator.f1_score_multi(answer, [reference])
            
            # Store results
            question_result = {
                "question": question,
                "reference": reference,
                "answer": answer,
                "f1_score": f1_score,
                "latency": latency,
                "details": details
            }
            results["questions"].append(question_result)
            
            total_f1 += f1_score
            total_latency += latency
            
            print(f"   Answer: {answer[:100]}...")
            print(f"   F1 Score: {f1_score:.3f}")
            print(f"   Latency: {latency:.3f}s")
        
        # Calculate averages
        num_questions = len(questions)
        results["average_f1"] = total_f1 / num_questions
        results["average_latency"] = total_latency / num_questions
        
        print(f"\n📊 {system_name} Summary:")
        print(f"   Average F1: {results['average_f1']:.3f}")
        print(f"   Average Latency: {results['average_latency']:.3f}s")
        
        return results
    
    def run_comparison(self) -> Dict[str, Any]:
        """Run full comparison experiment."""
        print("\n" + "="*80)
        print("🚀 UNIFIED RAG COMPARISON EXPERIMENT")
        print("="*80)
        print(f"Dataset: {self.dataset}")
        print(f"LLM Provider: {self.llm_provider_name}")
        
        # Get test questions
        questions = self.get_test_questions()
        print(f"Test Questions: {len(questions)}")
        
        # Run experiments
        all_results = {
            "dataset": self.dataset,
            "llm_provider": self.llm_provider_name,
            "timestamp": datetime.now().isoformat(),
            "systems": {}
        }
        
        # Test Vanilla RAG
        vanilla_results = self.run_single_experiment(
            self.vanilla_rag, "Vanilla RAG", questions
        )
        all_results["systems"]["vanilla"] = vanilla_results
        
        # Test Proposed RAG
        proposed_results = self.run_single_experiment(
            self.proposed_rag, "Proposed AMS-RAG", questions
        )
        all_results["systems"]["proposed"] = proposed_results
        
        # Test Improved Proposed RAG
        improved_results = self.run_single_experiment(
            self.improved_rag, "Improved Proposed RAG", questions
        )
        all_results["systems"]["improved"] = improved_results
        
        # Test Cached Paraphrase RAG (if cache exists)
        if os.path.exists("data/paraphrase_cache/paraphrase_cache.json"):
            print("\n🎯 Cache detected! Running Cached Paraphrase RAG...")
            cached_results = self.run_single_experiment(
                self.cached_rag, "Cached Paraphrase RAG", questions
            )
            all_results["systems"]["cached"] = cached_results
        else:
            print("\n⚠️ No cache found. Skip Cached Paraphrase RAG test.")
            print("   Run: python src/scripts/generate_paraphrase_cache.py")
        
        # Compare results
        self._print_comparison(all_results)
        
        return all_results
    
    def _print_comparison(self, results: Dict[str, Any]):
        """Print comparison summary."""
        print("\n" + "="*80)
        print("📊 FINAL COMPARISON")
        print("="*80)
        
        systems = results["systems"]
        
        # F1 Scores
        print("\n🎯 F1 Scores:")
        for name, data in systems.items():
            print(f"   {name}: {data['average_f1']:.3f}")
        
        # Latency
        print("\n⏱️ Latency:")
        for name, data in systems.items():
            print(f"   {name}: {data['average_latency']:.3f}s")
        
        # Performance improvements
        vanilla_f1 = systems["vanilla"]["average_f1"]
        proposed_f1 = systems["proposed"]["average_f1"]
        improved_f1 = systems["improved"]["average_f1"]
        
        print("\n📈 Performance Changes vs Vanilla:")
        proposed_change = ((proposed_f1 - vanilla_f1) / vanilla_f1 * 100) if vanilla_f1 > 0 else 0
        improved_change = ((improved_f1 - vanilla_f1) / vanilla_f1 * 100) if vanilla_f1 > 0 else 0
        
        print(f"   Proposed AMS-RAG: {proposed_change:+.1f}%")
        print(f"   Improved RAG: {improved_change:+.1f}%")
        
        # Question-level improvements
        print("\n📝 Question-level Improvements:")
        num_questions = len(systems["vanilla"]["questions"])
        
        proposed_wins = sum(1 for i in range(num_questions) 
                          if systems["proposed"]["questions"][i]["f1_score"] > 
                             systems["vanilla"]["questions"][i]["f1_score"])
        
        improved_wins = sum(1 for i in range(num_questions) 
                          if systems["improved"]["questions"][i]["f1_score"] > 
                             systems["vanilla"]["questions"][i]["f1_score"])
        
        print(f"   Proposed AMS-RAG: {proposed_wins}/{num_questions} questions improved")
        print(f"   Improved RAG: {improved_wins}/{num_questions} questions improved")
        
        # 캐시 사용 통계 (있으면)
        if "cached" in systems and hasattr(self.cached_rag, 'get_cache_statistics'):
            cache_stats = self.cached_rag.get_cache_statistics()
            if cache_stats['cache_loaded']:
                print(f"\n💾 Cache Statistics:")
                print(f"   Cache hits: {cache_stats['cache_hits']}")
                print(f"   Cache misses: {cache_stats['cache_misses']}")
                print(f"   Hit rate: {cache_stats['hit_rate']:.1%}")
    
    def save_results(self, results: Dict[str, Any], output_dir: str = "experiments/results"):
        """Save experiment results."""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"unified_experiment_{self.dataset}_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to: {filepath}")
        
        return filepath


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Unified RAG Experiment System")
    parser.add_argument("--dataset", default="squad", choices=["squad", "custom"],
                       help="Dataset to use for experiments")
    parser.add_argument("--llm-provider", default="openai", 
                       choices=["openai", "gemini", "claude", "huggingface"],
                       help="LLM provider to use")
    parser.add_argument("--save-results", action="store_true",
                       help="Save results to file")
    
    args = parser.parse_args()
    
    # Run experiment
    experiment = UnifiedExperimentSystem(
        dataset=args.dataset,
        llm_provider=args.llm_provider
    )
    
    results = experiment.run_comparison()
    
    # Save results if requested
    if args.save_results:
        experiment.save_results(results)


if __name__ == "__main__":
    main() 
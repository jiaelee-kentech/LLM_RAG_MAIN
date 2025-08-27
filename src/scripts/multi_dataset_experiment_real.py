#!/usr/bin/env python3
"""
Multi-Dataset RAG Comparison Experiment with REAL Data

이 스크립트는 실제 데이터셋을 사용하여 공정한 평가를 수행합니다:
- SQuAD v2: 실제 데이터
- Natural Questions: 실제 데이터  
- TriviaQA: 실제 데이터

데이터 누출 없이 train/validation 분리를 엄격히 관리합니다.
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


class RealDatasetExperiment:
    """실제 데이터셋을 사용한 공정한 RAG 비교 실험"""
    
    def __init__(self, 
                 llm_provider: str = "openai",
                 num_samples: int = 100):
        """초기화"""
        self.llm_provider_name = llm_provider
        self.num_samples = num_samples
        
        # LLM provider 초기화
        self.llm_provider = LLMFactory.create_provider(llm_provider)
        self.evaluator = Evaluator()
        
        # 데이터셋 설정 (실제 데이터 경로)
        self.datasets_config = {
            "squad": {
                "name": "SQuAD v2",
                "index_path": "data/faiss_indexes/squad_train_only_index.faiss",
                "passages_path": "data/processed/squad_fixed/train_passages_only.json",
                "questions_path": None,  # SQuAD는 load_dataset에서 직접 로드
                "loader_func": self._load_squad_questions
            },
            "natural_questions": {
                "name": "Natural Questions",
                "index_path": "data/faiss_indexes/nq_index.faiss",
                "passages_path": "data/processed/natural_questions/train_passages.json",
                "questions_path": "data/processed/natural_questions/validation_questions.json",
                "loader_func": self._load_nq_questions
            },
            "trivia_qa": {
                "name": "TriviaQA",
                "index_path": "data/faiss_indexes/triviaqa_index.faiss",
                "passages_path": "data/processed/trivia_qa/train_passages.json",
                "questions_path": "data/processed/trivia_qa/validation_questions.json",
                "loader_func": self._load_triviaqa_questions
            }
        }
        
        # 결과 저장
        self.results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "llm_provider": llm_provider,
                "num_samples": num_samples,
                "data_type": "REAL",
                "data_leakage_prevention": True
            },
            "datasets": {}
        }
    
    def _check_dataset_ready(self, dataset_key: str) -> bool:
        """데이터셋 준비 상태 확인"""
        config = self.datasets_config[dataset_key]
        
        # 인덱스 파일 확인
        if not os.path.exists(config["index_path"]):
            print(f"❌ Index not found: {config['index_path']}")
            return False
        
        # Passages 파일 확인
        if not os.path.exists(config["passages_path"]):
            print(f"❌ Passages not found: {config['passages_path']}")
            return False
        
        # Questions 파일 확인 (SQuAD 제외)
        if dataset_key != "squad" and config["questions_path"]:
            if not os.path.exists(config["questions_path"]):
                print(f"❌ Questions not found: {config['questions_path']}")
                return False
        
        return True
    
    def _load_squad_questions(self, num_samples: int) -> List[Dict[str, Any]]:
        """SQuAD validation 질문 로드"""
        from datasets import load_dataset
        
        print("Loading SQuAD v2 validation set...")
        dataset = load_dataset("squad_v2", split="validation")
        
        # 답변이 있는 질문만 필터링
        answerable = [q for q in dataset if q['answers']['text']]
        
        # 샘플링
        if num_samples < len(answerable):
            import random
            random.seed(42)  # 재현성을 위한 고정 시드
            sampled = random.sample(answerable, num_samples)
        else:
            sampled = answerable[:num_samples]
        
        questions = []
        for item in sampled:
            questions.append({
                "question": item['question'],
                "answers": item['answers']['text'],
                "id": item['id']
            })
        
        return questions
    
    def _load_nq_questions(self, num_samples: int) -> List[Dict[str, Any]]:
        """Natural Questions validation 질문 로드"""
        questions_path = self.datasets_config["natural_questions"]["questions_path"]
        
        if not os.path.exists(questions_path):
            print(f"⚠️ NQ questions not found. Run: python src/scripts/prepare_real_datasets.py")
            return []
        
        with open(questions_path, 'r', encoding='utf-8') as f:
            all_questions = json.load(f)
        
        # 샘플링
        if num_samples < len(all_questions):
            import random
            random.seed(42)
            sampled = random.sample(all_questions, num_samples)
        else:
            sampled = all_questions[:num_samples]
        
        return sampled
    
    def _load_triviaqa_questions(self, num_samples: int) -> List[Dict[str, Any]]:
        """TriviaQA validation 질문 로드"""
        questions_path = self.datasets_config["trivia_qa"]["questions_path"]
        
        if not os.path.exists(questions_path):
            print(f"⚠️ TriviaQA questions not found. Run: python src/scripts/prepare_real_datasets.py")
            return []
        
        with open(questions_path, 'r', encoding='utf-8') as f:
            all_questions = json.load(f)
        
        # 샘플링
        if num_samples < len(all_questions):
            import random
            random.seed(42)
            sampled = random.sample(all_questions, num_samples)
        else:
            sampled = all_questions[:num_samples]
        
        return sampled
    
    def _setup_rag_systems(self, dataset_key: str) -> Tuple[VanillaRAGSystem, ImprovedProposedRAG]:
        """RAG 시스템 설정"""
        config = self.datasets_config[dataset_key]
        
        # Passages 로드
        print(f"Loading passages for {config['name']}...")
        with open(config["passages_path"], 'r', encoding='utf-8') as f:
            passages_data = json.load(f)
        
        # Documents 딕셔너리 생성
        documents = {
            str(i): {"text": p, "doc_id": str(i)} 
            for i, p in enumerate(passages_data)
        }
        
        # 컴포넌트 초기화
        retriever = Retriever(faiss_index_path=config["index_path"])
        reranker = SimpleReranker()
        data_loader = DataLoader()
        data_loader.documents = documents
        
        # Vanilla RAG 초기화
        vanilla_rag = VanillaRAGSystem(
            retriever=retriever,
            reranker=reranker,
            data_loader=data_loader,
            llm_provider=self.llm_provider_name
        )
        
        # Improved Proposed RAG 초기화
        improved_rag = ImprovedProposedRAG(
            retriever=retriever,
            llm_provider=self.llm_provider,
            documents=documents,
            num_paraphrases=3
        )
        
        print(f"✅ RAG systems initialized with {len(documents)} documents")
        
        return vanilla_rag, improved_rag
    
    def run_dataset_experiment(self, dataset_key: str) -> Dict[str, Any]:
        """단일 데이터셋에서 실험 실행"""
        config = self.datasets_config[dataset_key]
        dataset_name = config["name"]
        
        print(f"\n{'='*80}")
        print(f"🔬 Experimenting on {dataset_name} (REAL DATA)")
        print(f"{'='*80}")
        
        # 데이터셋 준비 상태 확인
        if not self._check_dataset_ready(dataset_key):
            print(f"❌ {dataset_name} is not ready. Skipping...")
            return None
        
        # 질문 로드
        questions = config["loader_func"](self.num_samples)
        if not questions:
            print(f"❌ No questions loaded for {dataset_name}")
            return None
        
        print(f"✅ Loaded {len(questions)} questions")
        
        # RAG 시스템 설정
        vanilla_rag, improved_rag = self._setup_rag_systems(dataset_key)
        
        # 결과 저장
        dataset_results = {
            "dataset": dataset_name,
            "num_questions": len(questions),
            "data_type": "REAL",
            "vanilla": {
                "answers": [],
                "f1_scores": [],
                "latencies": [],
                "errors": []
            },
            "improved": {
                "answers": [],
                "f1_scores": [],
                "latencies": [],
                "errors": []
            }
        }
        
        # Vanilla RAG 실험
        print(f"\n📊 Running Vanilla RAG on {dataset_name}...")
        for q_data in tqdm(questions, desc="Vanilla RAG"):
            question = q_data["question"]
            gold_answers = q_data["answers"]
            
            start_time = time.time()
            try:
                answer, details = vanilla_rag.run(question, return_details=True)
                latency = details.get('latency', time.time() - start_time)
                error = None
            except Exception as e:
                print(f"\nError in Vanilla RAG: {e}")
                answer = "Error generating answer"
                latency = time.time() - start_time
                error = str(e)
            
            f1_score = self.evaluator.f1_score_multi(answer, gold_answers)
            
            dataset_results["vanilla"]["answers"].append(answer)
            dataset_results["vanilla"]["f1_scores"].append(f1_score)
            dataset_results["vanilla"]["latencies"].append(latency)
            dataset_results["vanilla"]["errors"].append(error)
        
        # Improved RAG 실험
        print(f"\n🚀 Running Improved Proposed RAG on {dataset_name}...")
        for q_data in tqdm(questions, desc="Improved RAG"):
            question = q_data["question"]
            gold_answers = q_data["answers"]
            
            try:
                result = improved_rag.run(question)
                answer = result['answer']
                latency = result['latency']
                error = None
            except Exception as e:
                print(f"\nError in Improved RAG: {e}")
                answer = "Error generating answer"
                latency = 0
                error = str(e)
            
            f1_score = self.evaluator.f1_score_multi(answer, gold_answers)
            
            dataset_results["improved"]["answers"].append(answer)
            dataset_results["improved"]["f1_scores"].append(f1_score)
            dataset_results["improved"]["latencies"].append(latency)
            dataset_results["improved"]["errors"].append(error)
        
        # 통계 계산
        dataset_results["vanilla"]["avg_f1"] = np.mean(dataset_results["vanilla"]["f1_scores"])
        dataset_results["vanilla"]["avg_latency"] = np.mean(dataset_results["vanilla"]["latencies"])
        dataset_results["vanilla"]["error_rate"] = sum(1 for e in dataset_results["vanilla"]["errors"] if e) / len(questions)
        
        dataset_results["improved"]["avg_f1"] = np.mean(dataset_results["improved"]["f1_scores"])
        dataset_results["improved"]["avg_latency"] = np.mean(dataset_results["improved"]["latencies"])
        dataset_results["improved"]["error_rate"] = sum(1 for e in dataset_results["improved"]["errors"] if e) / len(questions)
        
        # 개선율 계산
        f1_improvement = ((dataset_results["improved"]["avg_f1"] - dataset_results["vanilla"]["avg_f1"]) 
                         / dataset_results["vanilla"]["avg_f1"] * 100) if dataset_results["vanilla"]["avg_f1"] > 0 else 0
        
        dataset_results["improvement"] = {
            "f1_improvement_percent": f1_improvement,
            "latency_increase_factor": dataset_results["improved"]["avg_latency"] / dataset_results["vanilla"]["avg_latency"]
        }
        
        # 결과 출력
        print(f"\n📈 {dataset_name} Results:")
        print(f"   Vanilla RAG: F1={dataset_results['vanilla']['avg_f1']:.3f}, "
              f"Latency={dataset_results['vanilla']['avg_latency']:.2f}s, "
              f"Errors={dataset_results['vanilla']['error_rate']:.1%}")
        print(f"   Improved RAG: F1={dataset_results['improved']['avg_f1']:.3f}, "
              f"Latency={dataset_results['improved']['avg_latency']:.2f}s, "
              f"Errors={dataset_results['improved']['error_rate']:.1%}")
        print(f"   Improvement: {f1_improvement:+.1f}%")
        
        return dataset_results
    
    def run_all_experiments(self):
        """모든 데이터셋에서 실험 실행"""
        print("\n" + "="*100)
        print("🚀 MULTI-DATASET RAG COMPARISON WITH REAL DATA")
        print("="*100)
        print(f"LLM Provider: {self.llm_provider_name}")
        print(f"Samples per dataset: {self.num_samples}")
        print("Data Type: REAL (No simulation!)")
        print("Data Integrity: Train/Validation strictly separated")
        
        # 각 데이터셋에서 실험 실행
        for dataset_key in ["squad", "natural_questions", "trivia_qa"]:
            try:
                results = self.run_dataset_experiment(dataset_key)
                if results:
                    self.results["datasets"][dataset_key] = results
            except Exception as e:
                print(f"❌ Failed to run experiment on {dataset_key}: {e}")
                continue
        
        # 전체 요약 생성
        self._generate_summary()
        
        # 시각화 생성
        self._create_visualizations()
        
        return self.results
    
    def _generate_summary(self):
        """실험 결과 요약"""
        print("\n" + "="*100)
        print("📊 OVERALL SUMMARY (REAL DATA)")
        print("="*100)
        
        summary = {
            "overall_vanilla_f1": [],
            "overall_improved_f1": [],
            "dataset_improvements": {},
            "successful_datasets": []
        }
        
        # 메트릭 수집
        for dataset_key, results in self.results["datasets"].items():
            if results:
                vanilla_f1 = results["vanilla"]["avg_f1"]
                improved_f1 = results["improved"]["avg_f1"]
                
                summary["overall_vanilla_f1"].append(vanilla_f1)
                summary["overall_improved_f1"].append(improved_f1)
                summary["dataset_improvements"][dataset_key] = results["improvement"]["f1_improvement_percent"]
                summary["successful_datasets"].append(self.datasets_config[dataset_key]["name"])
                
                print(f"\n{self.datasets_config[dataset_key]['name']}:")
                print(f"  Vanilla F1: {vanilla_f1:.3f}")
                print(f"  Improved F1: {improved_f1:.3f}")
                print(f"  Improvement: {results['improvement']['f1_improvement_percent']:+.1f}%")
        
        # 전체 통계
        if summary["overall_vanilla_f1"]:
            overall_vanilla = np.mean(summary["overall_vanilla_f1"])
            overall_improved = np.mean(summary["overall_improved_f1"])
            overall_improvement = ((overall_improved - overall_vanilla) / overall_vanilla * 100) if overall_vanilla > 0 else 0
            
            print(f"\n🎯 Overall Performance (Across {len(summary['successful_datasets'])} datasets):")
            print(f"  Average Vanilla F1: {overall_vanilla:.3f}")
            print(f"  Average Improved F1: {overall_improved:.3f}")
            print(f"  Average Improvement: {overall_improvement:+.1f}%")
            
            summary["overall_metrics"] = {
                "avg_vanilla_f1": overall_vanilla,
                "avg_improved_f1": overall_improved,
                "avg_improvement_percent": overall_improvement
            }
        
        self.results["summary"] = summary
    
    def _create_visualizations(self):
        """시각화 생성"""
        output_dir = "experiments/real_multi_dataset_results"
        os.makedirs(output_dir, exist_ok=True)
        
        # 데이터 준비
        datasets = []
        vanilla_f1s = []
        improved_f1s = []
        improvements = []
        
        for dataset_key, results in self.results["datasets"].items():
            if results:
                datasets.append(self.datasets_config[dataset_key]["name"])
                vanilla_f1s.append(results["vanilla"]["avg_f1"])
                improved_f1s.append(results["improved"]["avg_f1"])
                improvements.append(results["improvement"]["f1_improvement_percent"])
        
        if not datasets:
            print("⚠️ No successful experiments to visualize")
            return
        
        # 1. F1 Score 비교
        plt.figure(figsize=(10, 6))
        x = np.arange(len(datasets))
        width = 0.35
        
        plt.bar(x - width/2, vanilla_f1s, width, label='Vanilla RAG', color='#ff7f0e')
        plt.bar(x + width/2, improved_f1s, width, label='Improved RAG', color='#2ca02c')
        
        plt.xlabel('Dataset')
        plt.ylabel('F1 Score')
        plt.title('F1 Score Comparison: Vanilla vs Improved RAG (REAL DATA)')
        plt.xticks(x, datasets)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        # 값 표시
        for i in range(len(datasets)):
            plt.text(i - width/2, vanilla_f1s[i] + 0.01, f'{vanilla_f1s[i]:.3f}', 
                    ha='center', va='bottom', fontsize=9)
            plt.text(i + width/2, improved_f1s[i] + 0.01, f'{improved_f1s[i]:.3f}', 
                    ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'f1_comparison_real.png'), dpi=300)
        plt.close()
        
        # 2. 개선율
        plt.figure(figsize=(10, 6))
        colors = ['#2ca02c' if imp > 0 else '#d62728' for imp in improvements]
        bars = plt.bar(datasets, improvements, color=colors)
        plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        
        plt.xlabel('Dataset')
        plt.ylabel('Improvement (%)')
        plt.title('Performance Improvement: Improved RAG vs Vanilla RAG (REAL DATA)')
        
        # 값 표시
        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -1),
                    f'{imp:+.1f}%', ha='center', va='bottom' if height > 0 else 'top')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'improvement_percentage_real.png'), dpi=300)
        plt.close()
        
        # 3. 상세 메트릭 테이블
        metrics_data = []
        for dataset_key, results in self.results["datasets"].items():
            if results:
                metrics_data.append({
                    'Dataset': self.datasets_config[dataset_key]["name"],
                    'Vanilla F1': f"{results['vanilla']['avg_f1']:.3f}",
                    'Improved F1': f"{results['improved']['avg_f1']:.3f}",
                    'Improvement': f"{results['improvement']['f1_improvement_percent']:+.1f}%",
                    'Vanilla Latency': f"{results['vanilla']['avg_latency']:.2f}s",
                    'Improved Latency': f"{results['improved']['avg_latency']:.2f}s",
                    'Speed Factor': f"{results['improvement']['latency_increase_factor']:.1f}x"
                })
        
        if metrics_data:
            df = pd.DataFrame(metrics_data)
            
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.axis('tight')
            ax.axis('off')
            
            table = ax.table(cellText=df.values, colLabels=df.columns, 
                           cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            
            # 헤더 스타일
            for i in range(len(df.columns)):
                table[(0, i)].set_facecolor('#4CAF50')
                table[(0, i)].set_text_props(weight='bold', color='white')
            
            plt.title('Detailed Performance Metrics (REAL DATA)', fontsize=14, pad=20)
            plt.savefig(os.path.join(output_dir, 'metrics_table_real.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"\n📈 Visualizations saved to {output_dir}/")
    
    def save_results(self):
        """결과 저장"""
        output_dir = "experiments/real_multi_dataset_results"
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # JSON 결과 저장
        json_file = os.path.join(output_dir, f"real_results_{timestamp}.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        # CSV 요약 저장
        csv_data = []
        for dataset_key, results in self.results["datasets"].items():
            if results:
                csv_data.append({
                    "Dataset": self.datasets_config[dataset_key]["name"],
                    "Data_Type": "REAL",
                    "Num_Questions": results["num_questions"],
                    "Vanilla_F1": results["vanilla"]["avg_f1"],
                    "Improved_F1": results["improved"]["avg_f1"],
                    "F1_Improvement_%": results["improvement"]["f1_improvement_percent"],
                    "Vanilla_Latency_s": results["vanilla"]["avg_latency"],
                    "Improved_Latency_s": results["improved"]["avg_latency"],
                    "Latency_Factor": results["improvement"]["latency_increase_factor"],
                    "Vanilla_Error_Rate": results["vanilla"]["error_rate"],
                    "Improved_Error_Rate": results["improved"]["error_rate"]
                })
        
        if csv_data:
            df = pd.DataFrame(csv_data)
            csv_file = os.path.join(output_dir, f"real_summary_{timestamp}.csv")
            df.to_csv(csv_file, index=False)
            
            print(f"\n💾 Results saved:")
            print(f"   JSON: {json_file}")
            print(f"   CSV: {csv_file}")
        
        return json_file


def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description="Multi-Dataset RAG Comparison with REAL Data")
    parser.add_argument("--llm-provider", default="openai", 
                       choices=["openai", "gemini", "claude"],
                       help="LLM provider to use")
    parser.add_argument("--num-samples", type=int, default=100,
                       help="Number of samples per dataset")
    parser.add_argument("--prepare-data", action="store_true",
                       help="Prepare datasets before running experiments")
    
    args = parser.parse_args()
    
    # 데이터 준비 확인
    if args.prepare_data:
        print("🔧 Preparing datasets first...")
        os.system("python src/scripts/prepare_real_datasets.py")
    
    # 실험 실행
    experiment = RealDatasetExperiment(
        llm_provider=args.llm_provider,
        num_samples=args.num_samples
    )
    
    results = experiment.run_all_experiments()
    
    if results["datasets"]:
        experiment.save_results()
        print("\n✅ Multi-dataset experiment with REAL DATA completed successfully!")
    else:
        print("\n❌ No experiments completed successfully.")
        print("\nPlease ensure datasets are prepared:")
        print("  python src/scripts/prepare_real_datasets.py")


if __name__ == "__main__":
    main()
"""
evaluation.py

Comprehensive evaluation module with standard metrics and advanced answer extraction.
"""

import numpy as np
from datasets import load_dataset
from typing import Dict, List, Tuple, Optional
import time
from tqdm import tqdm
import json
import os
from datetime import datetime
from collections import defaultdict
import re

# For RAGAS metrics
try:
    import ragas

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


class Evaluator:
    def __init__(
        self,
        dataset_name: str = "squad_v2",
        split="validation",
        use_answer_extraction: bool = False,
    ):
        """
        Comprehensive evaluator with multiple metrics support.

        Args:
            dataset_name: Name of the dataset to evaluate on
            split: Dataset split to use
            use_answer_extraction: Whether to use advanced answer extraction
        """
        self.dataset_name = dataset_name
        self.split = split
        self.use_answer_extraction = use_answer_extraction
        self.results_history = []

        # Create results directory
        self.results_dir = "src/data/results"
        os.makedirs(self.results_dir, exist_ok=True)

        # Initialize answer extractor if needed
        if use_answer_extraction:
            from src.modules.advanced_rag import AnswerExtractor

            self.answer_extractor = AnswerExtractor()
        else:
            self.answer_extractor = None

    @staticmethod
    def normalize_answer(s):
        """Normalize answer for evaluation."""

        def remove_articles(text):
            return re.sub(r"\b(a|an|the)\b", " ", text)

        def white_space_fix(text):
            return " ".join(text.split())

        def remove_punc(text):
            exclude = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
            return "".join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def evaluate_comprehensive(
        self,
        rag_pipeline,
        data_loader,
        max_samples: int = 100,
        metrics: List[str] = ["EM", "F1", "latency"],
        use_extraction: bool = None,
    ) -> Dict:
        """
        Comprehensive evaluation with multiple metrics and detailed tracking.
        """
        if use_extraction is None:
            use_extraction = self.use_answer_extraction

        print(f"\n=== Evaluating {self.dataset_name} on {max_samples} samples ===")
        if use_extraction:
            print("Using advanced answer extraction")

        # Load QA dataset
        qa_data = data_loader.load_qa_dataset(
            self.dataset_name, self.split, max_samples
        )

        # Initialize metrics storage
        results = defaultdict(list)
        detailed_results = []
        extraction_improvements = []

        # Progress bar
        pbar = tqdm(qa_data[:max_samples], desc="Evaluating")

        for idx, sample in enumerate(pbar):
            question = sample["question"]
            gold_answers = sample["answers"] if sample["answers"] else [""]

            # Time the RAG pipeline
            start_time = time.time()
            try:
                predicted_answer = rag_pipeline(question)
            except Exception as e:
                print(f"Error processing question {idx}: {e}")
                predicted_answer = ""
            latency = time.time() - start_time

            # Calculate metrics
            sample_metrics = {}

            # Traditional metrics
            if "EM" in metrics:
                if use_extraction and self.answer_extractor:
                    em_score, em_extracted = self.exact_match_with_extraction(
                        predicted_answer, gold_answers, question
                    )
                    sample_metrics["EM_extracted"] = em_extracted
                    if em_score > 0 and predicted_answer != em_extracted:
                        extraction_improvements.append(
                            {
                                "question": question,
                                "original": predicted_answer,
                                "extracted": em_extracted,
                                "gold": gold_answers[0],
                            }
                        )
                else:
                    em_score = self.exact_match_multi(predicted_answer, gold_answers)

                results["EM"].append(em_score)
                sample_metrics["EM"] = em_score

            if "F1" in metrics:
                if use_extraction and self.answer_extractor:
                    f1_score, f1_extracted = self.f1_score_with_extraction(
                        predicted_answer, gold_answers, question
                    )
                    sample_metrics["F1_extracted"] = f1_extracted
                else:
                    f1_score = self.f1_score_multi(predicted_answer, gold_answers)

                results["F1"].append(f1_score)
                sample_metrics["F1"] = f1_score

            if "latency" in metrics:
                results["latency"].append(latency)
                sample_metrics["latency"] = latency

            # Has Answer metric
            has_answer = (
                1.0
                if any(
                    self.normalize_answer(gold)
                    in self.normalize_answer(predicted_answer)
                    for gold in gold_answers
                )
                else 0.0
            )
            results["has_answer"].append(has_answer)
            sample_metrics["has_answer"] = has_answer

            # Answer length ratio
            avg_gold_length = np.mean([len(gold.split()) for gold in gold_answers])
            pred_length = len(predicted_answer.split())
            length_ratio = pred_length / avg_gold_length if avg_gold_length > 0 else 0
            results["length_ratio"].append(length_ratio)
            sample_metrics["length_ratio"] = length_ratio

            # Store detailed result
            detailed_results.append(
                {
                    "question_id": sample.get("id", idx),
                    "question": question,
                    "gold_answers": gold_answers,
                    "predicted_answer": predicted_answer,
                    "metrics": sample_metrics,
                    "is_impossible": sample.get("is_impossible", False),
                }
            )

            # Update progress bar
            if len(results["EM"]) > 0:
                pbar.set_postfix(
                    {
                        "EM": f"{np.mean(results['EM']):.3f}",
                        "F1": (
                            f"{np.mean(results['F1']):.3f}"
                            if "F1" in results
                            else "N/A"
                        ),
                    }
                )

        # Calculate aggregate metrics
        aggregate_results = {}
        for metric, values in results.items():
            if metric == "latency":
                aggregate_results[f"{metric}_mean"] = np.mean(values)
                aggregate_results[f"{metric}_p50"] = np.percentile(values, 50)
                aggregate_results[f"{metric}_p95"] = np.percentile(values, 95)
            else:
                aggregate_results[f"{metric}_mean"] = np.mean(values)
                aggregate_results[f"{metric}_std"] = np.std(values)

        # Add metadata
        aggregate_results["dataset"] = self.dataset_name
        aggregate_results["split"] = self.split
        aggregate_results["num_samples"] = len(detailed_results)
        aggregate_results["timestamp"] = datetime.now().isoformat()
        aggregate_results["use_answer_extraction"] = use_extraction

        # Add extraction analysis if used
        if use_extraction and extraction_improvements:
            aggregate_results["extraction_improvement_count"] = len(
                extraction_improvements
            )
            aggregate_results["extraction_improvement_rate"] = (
                len(extraction_improvements) / max_samples
            )

            print(f"\n=== Extraction Improvements ===")
            print(
                f"Total improvements: {len(extraction_improvements)} ({aggregate_results['extraction_improvement_rate']:.1%})"
            )

            if extraction_improvements:
                print(f"\n=== Sample Extraction Improvements ===")
                for i, imp in enumerate(extraction_improvements[:3]):
                    print(f"\nExample {i+1}:")
                    print(f"Question: {imp['question']}")
                    print(f"Original: {imp['original'][:100]}...")
                    print(f"Extracted: {imp['extracted']}")
                    print(f"Gold: {imp['gold']}")

        # Save results
        self._save_results(aggregate_results, detailed_results)

        return aggregate_results, detailed_results

    def evaluate_with_ragas(
        self, rag_pipeline, data_loader, max_samples: int = 50
    ) -> Dict:
        """
        Evaluate using RAGAS metrics for RAG-specific assessment.
        """
        if not RAGAS_AVAILABLE:
            print("RAGAS not available. Skipping RAGAS evaluation.")
            return {}

        print(f"\n=== RAGAS Evaluation on {max_samples} samples ===")

        # Prepare data for RAGAS
        qa_data = data_loader.load_qa_dataset(
            self.dataset_name, self.split, max_samples
        )

        questions = []
        answers = []
        contexts = []
        ground_truths = []

        for sample in tqdm(qa_data[:max_samples], desc="Preparing RAGAS data"):
            question = sample["question"]
            gold_answer = sample["answers"][0] if sample["answers"] else ""

            # Get RAG response with context
            # Note: This assumes the pipeline returns both answer and context
            # You may need to modify based on your pipeline
            predicted_answer = rag_pipeline(question)

            questions.append(question)
            answers.append(predicted_answer)
            contexts.append([sample["context"]])  # RAGAS expects list of contexts
            ground_truths.append(gold_answer)

        # Create dataset for RAGAS
        from datasets import Dataset

        eval_dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truths": ground_truths,
            }
        )

        # Run RAGAS evaluation
        result = evaluate(
            eval_dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_relevancy,
                context_recall,
                context_precision,
            ],
        )

        return result

    @staticmethod
    def exact_match_multi(pred: str, gold_list: List[str]) -> float:
        """Exact match against multiple possible answers."""
        pred_normalized = pred.strip().lower()
        for gold in gold_list:
            if pred_normalized == gold.strip().lower():
                return 1.0
        return 0.0

    @staticmethod
    def f1_score_multi(pred: str, gold_list: List[str]) -> float:
        """F1 score against multiple possible answers (take max)."""
        pred_tokens = set(pred.lower().split())

        if not pred_tokens:
            return 0.0

        max_f1 = 0.0
        for gold in gold_list:
            gold_tokens = set(gold.lower().split())

            if not gold_tokens:
                continue

            common = pred_tokens.intersection(gold_tokens)

            precision = len(common) / len(pred_tokens)
            recall = len(common) / len(gold_tokens)

            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
                max_f1 = max(max_f1, f1)

        return max_f1

    def exact_match_with_extraction(
        self, pred: str, gold_list: List[str], question: str = ""
    ) -> Tuple[float, str]:
        """
        Exact match with answer extraction.
        Returns (score, extracted_answer)
        """
        # First try direct match
        direct_score = self.exact_match_multi(pred, gold_list)
        if direct_score == 1.0:
            return 1.0, pred

        # If extraction is enabled and we have a question, try extraction
        if self.use_answer_extraction and self.answer_extractor and question:
            extracted = self.answer_extractor.extract_answer(question, pred)
            extracted_normalized = self.normalize_answer(extracted)

            for gold in gold_list:
                gold_normalized = self.normalize_answer(gold)
                if extracted_normalized == gold_normalized:
                    return 1.0, extracted

            # Also check if gold answer is contained in extracted
            for gold in gold_list:
                gold_normalized = self.normalize_answer(gold)
                if (
                    gold_normalized in extracted_normalized
                    or extracted_normalized in gold_normalized
                ):
                    return 0.5, extracted  # Partial credit for containment

        return 0.0, pred

    def f1_score_with_extraction(
        self, pred: str, gold_list: List[str], question: str = ""
    ) -> Tuple[float, str]:
        """
        F1 score with answer extraction.
        Returns (score, extracted_answer)
        """
        # First calculate direct F1
        direct_f1 = self.f1_score_multi(pred, gold_list)

        # If extraction is enabled and score is low, try extraction
        if (
            self.use_answer_extraction
            and self.answer_extractor
            and question
            and direct_f1 < 0.5
        ):
            extracted = self.answer_extractor.extract_answer(question, pred)
            extracted_f1 = self.f1_score_multi(extracted, gold_list)

            if extracted_f1 > direct_f1:
                return extracted_f1, extracted

        return direct_f1, pred

    def _save_results(self, aggregate_results: Dict, detailed_results: List[Dict]):
        """Save evaluation results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save aggregate results
        agg_path = os.path.join(
            self.results_dir, f"{self.dataset_name}_{timestamp}_aggregate.json"
        )
        with open(agg_path, "w") as f:
            json.dump(aggregate_results, f, indent=2)

        # Save detailed results
        detail_path = os.path.join(
            self.results_dir, f"{self.dataset_name}_{timestamp}_detailed.json"
        )
        with open(detail_path, "w") as f:
            json.dump(detailed_results, f, indent=2)

        print(f"\nResults saved to:")
        print(f"  - {agg_path}")
        print(f"  - {detail_path}")

        # Update history
        self.results_history.append(
            {
                "timestamp": timestamp,
                "aggregate": aggregate_results,
                "paths": {"aggregate": agg_path, "detailed": detail_path},
            }
        )

        return agg_path, detail_path

    def get_results_history(self) -> List[Dict]:
        """Get history of evaluation results."""
        return self.results_history

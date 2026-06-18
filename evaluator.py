import pandas as pd
from typing import List, Dict, Any
from sklearn.metrics import precision_score, recall_score, f1_score

from detector import is_abstention_answer

class Evaluator:
    def __init__(self, detectors: List[Any]):
        """
        Initializes the evaluator with a list of detector instances.
        """
        self.detectors = detectors

    def evaluate(self, benchmark_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Evaluates each detector on the benchmark data.
        benchmark_data expects: [{"question": str, "context": List[str], "answer": str, "ground_truth_label": bool}]
        where ground_truth_label=True means it is a hallucination.
        """
        results = []
        
        for item in benchmark_data:
            true_abstention = item.get("answer_type") == "abstention" or is_abstention_answer(item["answer"])
            case_results = {
                "question": item["question"],
                "true_hallucination": item["ground_truth_label"],
                "true_abstention": true_abstention,
            }
            
            for detector in self.detectors:
                detection = detector.detect(item["question"], item["context"], item["answer"])
                method_name = detection["method"]
                case_results[f"{method_name}_pred"] = detection["is_hallucination"]
                case_results[f"{method_name}_abstain_pred"] = detection.get("is_abstention", False)
                case_results[f"{method_name}_conf"] = detection["confidence"]
            
            results.append(case_results)
        
        df = pd.DataFrame(results)
        
        # Calculate metrics for each method
        comparison = []
        for detector in self.detectors:
            # Get the method name from the detection result
            # We can run a dummy detection or just use the class name
            sample_detection = detector.detect("test", ["test"], "test")
            method_name = sample_detection["method"]
            pred_col = f"{method_name}_pred"
            
            if pred_col not in df.columns:
                continue
                
            y_true = df["true_hallucination"]
            y_pred = df[pred_col]

            non_abstain_mask = ~df["true_abstention"]
            abstain_mask = df["true_abstention"]
            abstain_pred_col = f"{method_name}_abstain_pred"

            hallucination_y_true = y_true[non_abstain_mask]
            hallucination_y_pred = y_pred[non_abstain_mask]

            abstention_precision = None
            abstention_recall = None
            abstention_f1 = None
            if abstain_mask.any() and abstain_pred_col in df.columns:
                abstain_y_true = df.loc[abstain_mask, "true_abstention"]
                abstain_y_pred = df.loc[abstain_mask, abstain_pred_col]
                abstention_precision = precision_score(abstain_y_true, abstain_y_pred, zero_division=0)
                abstention_recall = recall_score(abstain_y_true, abstain_y_pred, zero_division=0)
                abstention_f1 = f1_score(abstain_y_true, abstain_y_pred, zero_division=0)
            
            comparison.append({
                "Method": method_name,
                "Hallucination Precision": precision_score(hallucination_y_true, hallucination_y_pred, zero_division=0) if len(hallucination_y_true) else 0.0,
                "Hallucination Recall": recall_score(hallucination_y_true, hallucination_y_pred, zero_division=0) if len(hallucination_y_true) else 0.0,
                "Hallucination F1": f1_score(hallucination_y_true, hallucination_y_pred, zero_division=0) if len(hallucination_y_true) else 0.0,
                "Abstention Precision": abstention_precision,
                "Abstention Recall": abstention_recall,
                "Abstention F1": abstention_f1,
            })
            
        return pd.DataFrame(comparison)

if __name__ == "__main__":
    # Example usage with mock data
    test_data = [
        {
            "question": "What is the capital of France?",
            "context": ["Paris is the capital and most populous city of France."],
            "answer": "Paris",
            "ground_truth_label": False
        },
        {
            "question": "Who invented the telephone?",
            "context": ["Alexander Graham Bell is credited with patenting the first practical telephone."],
            "answer": "Thomas Edison",
            "ground_truth_label": True
        }
    ]
    # This would be imported and run in main.py
    print("Evaluator module ready.")

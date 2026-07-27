from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevance
from datasets import Dataset
import pandas as pd
from typing import List, Dict, Any

def run_ragas_evaluation(questions: List[str], answers: List[str], contexts: List[List[str]], ground_truths: List[str]):
    """Run Ragas evaluation for faithfulness and relevance."""
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevance]
    )
    return result.to_pandas()

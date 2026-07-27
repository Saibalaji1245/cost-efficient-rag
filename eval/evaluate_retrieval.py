import numpy as np
from typing import List, Set

def compute_recall_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Compute Recall@k for a single query."""
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(gold_ids)
    if not relevant_set:
        return 0.0
    hits = len(top_k_retrieved.intersection(relevant_set))
    return hits / len(relevant_set)

def compute_mrr(retrieved_ids: List[str], gold_ids: List[str]) -> float:
    """Compute Mean Reciprocal Rank (MRR) for a single query."""
    relevant_set = set(gold_ids)
    for index, item_id in enumerate(retrieved_ids):
        if item_id in relevant_set:
            return 1.0 / (index + 1)
    return 0.0

def compute_hit_rate(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Compute Hit Rate@k (did any relevant item appear in top k)."""
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(gold_ids)
    return 1.0 if len(top_k_retrieved.intersection(relevant_set)) > 0 else 0.0

def compute_ndcg_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Compute nDCG@k for a single query."""
    relevant_set = set(gold_ids)
    dcg = 0.0
    for i, item_id in enumerate(retrieved_ids[:k]):
        if item_id in relevant_set:
            dcg += 1.0 / np.log2(i + 2)
    
    idcg = 0.0
    for i in range(min(len(relevant_set), k)):
        idcg += 1.0 / np.log2(i + 2)
        
    return dcg / idcg if idcg > 0 else 0.0

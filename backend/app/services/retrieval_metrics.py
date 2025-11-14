"""
Retrieval Quality Metrics

Computes metrics to evaluate retrieval effectiveness:
- recall@k: Fraction of relevant documents retrieved
- precision@k: Fraction of retrieved documents that are relevant
- MRR: Mean Reciprocal Rank of first relevant document
- nDCG@k: Normalized Discounted Cumulative Gain
- hit_rate@k: Whether at least one relevant document is retrieved
- average_similarity: Average similarity score of retrieved documents
- redundancy: Semantic overlap between retrieved documents
- latency: Retrieval time in milliseconds
"""
from typing import List, Dict, Optional
import numpy as np


def compute_recall_at_k(
    retrieved_docs: List[int], 
    relevant_docs: List[int], 
    k: int
) -> float:
    """
    Compute Recall@k.
    
    Args:
        retrieved_docs: List of document IDs retrieved (in order)
        relevant_docs: List of truly relevant document IDs
        k: Number of top documents to consider
        
    Returns:
        Recall@k score (0.0 to 1.0)
    """
    if len(relevant_docs) == 0:
        return 0.0
    
    retrieved_at_k = set(retrieved_docs[:k])
    relevant_set = set(relevant_docs)
    
    num_relevant_retrieved = len(retrieved_at_k.intersection(relevant_set))
    recall = num_relevant_retrieved / len(relevant_set)
    
    return recall


def compute_precision_at_k(
    retrieved_docs: List[int], 
    relevant_docs: List[int], 
    k: int
) -> float:
    """
    Compute Precision@k.
    
    Args:
        retrieved_docs: List of document IDs retrieved (in order)
        relevant_docs: List of truly relevant document IDs
        k: Number of top documents to consider
        
    Returns:
        Precision@k score (0.0 to 1.0)
    """
    if k == 0:
        return 0.0
    
    retrieved_at_k = set(retrieved_docs[:k])
    relevant_set = set(relevant_docs)
    
    num_relevant_retrieved = len(retrieved_at_k.intersection(relevant_set))
    precision = num_relevant_retrieved / k
    
    return precision


def compute_mrr(
    retrieved_docs: List[int], 
    relevant_docs: List[int]
) -> float:
    """
    Compute Mean Reciprocal Rank.
    
    Args:
        retrieved_docs: List of document IDs retrieved (in order)
        relevant_docs: List of truly relevant document IDs
        
    Returns:
        MRR score (0.0 to 1.0)
    """
    relevant_set = set(relevant_docs)
    
    for rank, doc_id in enumerate(retrieved_docs, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    
    return 0.0


def compute_ndcg_at_k(
    retrieved_docs: List[int], 
    relevance_scores: Dict[int, float], 
    k: int
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain@k.
    
    Args:
        retrieved_docs: List of document IDs retrieved (in order)
        relevance_scores: Dictionary mapping document ID to relevance score (0.0 to 1.0)
        k: Number of top documents to consider
        
    Returns:
        nDCG@k score (0.0 to 1.0)
    """
    if k == 0 or len(relevance_scores) == 0:
        return 0.0
    
    # Compute DCG@k for retrieved documents
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_docs[:k], start=1):
        relevance = relevance_scores.get(doc_id, 0.0)
        dcg += relevance / np.log2(i + 1)
    
    # Compute ideal DCG@k (documents sorted by relevance)
    sorted_relevances = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = 0.0
    for i, relevance in enumerate(sorted_relevances, start=1):
        idcg += relevance / np.log2(i + 1)
    
    if idcg == 0.0:
        return 0.0
    
    ndcg = dcg / idcg
    return ndcg


def compute_hit_rate_at_k(
    retrieved_docs: List[int], 
    relevant_docs: List[int], 
    k: int
) -> float:
    """
    Compute Hit Rate@k (whether at least one relevant document is retrieved).
    
    Args:
        retrieved_docs: List of document IDs retrieved (in order)
        relevant_docs: List of truly relevant document IDs
        k: Number of top documents to consider
        
    Returns:
        Hit rate (0.0 or 1.0)
    """
    retrieved_at_k = set(retrieved_docs[:k])
    relevant_set = set(relevant_docs)
    
    has_hit = len(retrieved_at_k.intersection(relevant_set)) > 0
    return 1.0 if has_hit else 0.0


def compute_average_similarity(
    similarities: List[float]
) -> float:
    """
    Compute average similarity of retrieved documents.
    
    Args:
        similarities: List of similarity scores for retrieved documents
        
    Returns:
        Average similarity (0.0 to 1.0)
    """
    if len(similarities) == 0:
        return 0.0
    
    return float(np.mean(similarities))


def compute_redundancy(
    embeddings: np.ndarray,
    similarity_metric: str = "cosine"
) -> float:
    """
    Compute redundancy (semantic overlap) between retrieved documents.
    Lower redundancy means more diverse results.
    
    Args:
        embeddings: Array of embeddings for retrieved documents (n_docs, embedding_dim)
        similarity_metric: Similarity metric to use
        
    Returns:
        Redundancy score (0.0 to 1.0, lower is better)
    """
    if len(embeddings) < 2:
        return 0.0
    
    # Compute pairwise similarities
    if similarity_metric == "cosine":
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        normalized = embeddings / norms
        
        # Compute cosine similarity matrix
        similarity_matrix = np.dot(normalized, normalized.T)
    elif similarity_metric == "dot":
        similarity_matrix = np.dot(embeddings, embeddings.T)
    elif similarity_metric == "euclidean":
        # Convert euclidean distance to similarity (0 = identical, higher = more different)
        from scipy.spatial.distance import pdist, squareform
        distances = squareform(pdist(embeddings, metric='euclidean'))
        # Normalize to 0-1 and invert (0 = different, 1 = similar)
        max_dist = distances.max()
        if max_dist > 0:
            similarity_matrix = 1 - (distances / max_dist)
        else:
            similarity_matrix = np.ones_like(distances)
    else:
        raise ValueError(f"Unknown similarity metric: {similarity_metric}")
    
    # Extract upper triangle (excluding diagonal)
    upper_triangle = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
    
    if len(upper_triangle) == 0:
        return 0.0
    
    # Average pairwise similarity
    redundancy = float(np.mean(upper_triangle))
    
    return redundancy


def normalize_metrics(
    metrics: Dict[str, float],
    all_metrics: List[Dict[str, float]]
) -> Dict[str, float]:
    """
    Normalize metrics to [0, 1] scale using min-max normalization.
    Higher values are always better after normalization.
    
    Args:
        metrics: Metrics dict for a single configuration
        all_metrics: List of metrics dicts for all configurations (for normalization range)
        
    Returns:
        Normalized metrics dict
    """
    normalized = {}
    
    # Extract min/max for each metric across all configurations
    metric_keys = ['recall_at_k', 'precision_at_k', 'f1_at_k', 'mrr', 'ndcg_at_k', 
                   'hit_rate_at_k', 'average_similarity', 'redundancy', 'latency_ms']
    
    for key in metric_keys:
        values = [m[key] for m in all_metrics if key in m]
        
        if len(values) == 0:
            normalized[key] = 0.0
            continue
        
        min_val = min(values)
        max_val = max(values)
        
        if max_val == min_val:
            # All values are the same
            normalized[key] = 1.0 if key != 'latency_ms' and key != 'redundancy' else 0.0
        else:
            # Min-max normalization
            normalized_val = (metrics[key] - min_val) / (max_val - min_val)
            
            # Invert for metrics where lower is better
            if key == 'latency_ms' or key == 'redundancy':
                normalized_val = 1.0 - normalized_val
            
            normalized[key] = normalized_val
    
    return normalized


def aggregate_retrieval_quality_score(
    normalized_metrics: Dict[str, float],
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Aggregate normalized retrieval metrics into a single quality score.
    
    Args:
        normalized_metrics: Dict of normalized metrics (all in [0, 1] range)
        weights: Optional dict of weights for each metric (default: equal weights)
        
    Returns:
        Retrieval quality score (0.0 to 1.0)
    """
    if weights is None:
        # F1 already captures precision/recall balance - don't double count
        weights = {
            'f1_at_k': 3.0,          # Highest - balances precision & recall
            'mrr': 2.0,
            'ndcg_at_k': 2.0,
            'hit_rate_at_k': 1.0,
            'average_similarity': 1.0
        }
    
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0
    
    weighted_sum = 0.0
    for metric, weight in weights.items():
        if metric in normalized_metrics:
            weighted_sum += normalized_metrics[metric] * weight
    
    quality_score = weighted_sum / total_weight
    
    return quality_score


def compute_absolute_quality_score(
    raw_metrics: Dict[str, float],
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Compute an absolute quality score from raw metrics (0-100).
    This score is comparable across different benchmark runs.
    Does NOT include latency - pure quality metrics only.
    
    The score is a weighted average of the raw metrics, where:
    - recall, precision, MRR, nDCG, hit_rate are already 0-1 (higher is better)
    - average_similarity is 0-1 (higher is better)
    - redundancy is 0-1 (lower is better, so we invert it)
    - latency is excluded from quality score
    
    Args:
        raw_metrics: Dict of raw metrics
        weights: Optional dict of weights for each metric
        
    Returns:
        Absolute quality score (0.0 to 100.0)
    """
    if weights is None:
        # F1 already captures precision/recall balance - don't double count
        weights = {
            'f1_at_k': 4.0,          # Highest weight - balances precision & recall
            'mrr': 2.0,              # Very important - relevant docs should rank high
            'ndcg_at_k': 2.0,        # Very important - ranking quality
            'hit_rate_at_k': 0.5,    # Basic success metric
            'average_similarity': 0.5,  # Nice to have
            'redundancy': 1.0        # Diversity bonus (inverted) - penalize duplicates
        }
    
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0
    
    weighted_sum = 0.0
    
    for metric, weight in weights.items():
        if metric not in raw_metrics:
            continue
            
        value = raw_metrics[metric]
        
        # Invert redundancy (lower is better)
        if metric == 'redundancy':
            value = 1.0 - value
        
        weighted_sum += value * weight
    
    # Scale to 0-100
    quality_score = (weighted_sum / total_weight) * 100.0
    
    return quality_score


def compute_performance_score(
    raw_metrics: Dict[str, float],
    quality_weight: float = 0.7,
    latency_weight: float = 0.3,
    max_acceptable_latency_ms: float = 1000.0
) -> float:
    """
    Compute a performance score that combines quality and latency (0-100).
    
    This score balances retrieval quality with speed:
    - Quality (70% by default): Core retrieval metrics
    - Latency (30% by default): Speed penalty (lower latency = higher score)
    
    Args:
        raw_metrics: Dict of raw metrics including 'latency_ms'
        quality_weight: Weight for quality component (0-1)
        latency_weight: Weight for latency component (0-1)
        max_acceptable_latency_ms: Latency threshold (ms) where score becomes 0
        
    Returns:
        Performance score (0.0 to 100.0)
    """
    # Get quality score (0-100)
    quality_score = compute_absolute_quality_score(raw_metrics)
    
    # Get latency score (0-100, lower latency = higher score)
    latency_ms = raw_metrics.get('latency_ms', 0.0)
    
    # Normalize latency: 0ms = 100, max_acceptable_latency_ms = 0
    # Using exponential decay for more realistic scoring
    if latency_ms <= 0:
        latency_score = 100.0
    elif latency_ms >= max_acceptable_latency_ms:
        latency_score = 0.0
    else:
        # Linear scoring: higher latency = lower score
        latency_score = (1.0 - (latency_ms / max_acceptable_latency_ms)) * 100.0
    
    # Combine scores
    performance_score = (quality_score * quality_weight) + (latency_score * latency_weight)
    
    return performance_score


def compute_all_retrieval_metrics(
    retrieved_docs: List[int],
    relevant_docs: List[int],
    relevance_scores: Dict[int, float],
    similarities: List[float],
    embeddings: np.ndarray,
    k: int,
    similarity_metric: str = "cosine",
    latency_ms: float = 0.0
) -> Dict[str, float]:
    """
    Compute all retrieval metrics for a single configuration.
    
    Args:
        retrieved_docs: List of document IDs retrieved (in order)
        relevant_docs: List of truly relevant document IDs
        relevance_scores: Dictionary mapping document ID to relevance score
        similarities: List of similarity scores for retrieved documents
        embeddings: Array of embeddings for retrieved documents
        k: Number of top documents to consider
        similarity_metric: Similarity metric used
        latency_ms: Retrieval latency in milliseconds
        
    Returns:
        Dictionary of all metrics
    """
    # Compute F1 score (harmonic mean of precision and recall)
    precision = compute_precision_at_k(retrieved_docs, relevant_docs, k)
    recall = compute_recall_at_k(retrieved_docs, relevant_docs, k)
    
    if precision + recall > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0.0
    
    metrics = {
        'recall_at_k': recall,
        'precision_at_k': precision,
        'f1_at_k': f1_score,  # Balances precision and recall
        'mrr': compute_mrr(retrieved_docs, relevant_docs),
        'ndcg_at_k': compute_ndcg_at_k(retrieved_docs, relevance_scores, k),
        'hit_rate_at_k': compute_hit_rate_at_k(retrieved_docs, relevant_docs, k),
        'average_similarity': compute_average_similarity(similarities),
        'redundancy': compute_redundancy(embeddings, similarity_metric),
        'latency_ms': latency_ms
    }
    
    return metrics

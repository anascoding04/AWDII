"""
Embedding Quality Metrics Computation Module

Computes normalized embedding quality scores (0-1 range, higher = better):
- redundancy_score: Measures lack of redundant/duplicate embeddings (useful)
- separability_score: Measures clear separation between different concepts (if labels available)
- stability_score: Measures consistency of embeddings for similar inputs (if perturbations available)
- geometry_score: Measures healthy geometric properties of the embedding space

Note: Removed coverage_score and compactness_score as they were not well-validated
and didn't correlate well with downstream performance.
"""
import numpy as np
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy


def compute_redundancy_score(embeddings: np.ndarray, threshold: float = 0.95) -> float:
    """
    Compute redundancy score: Penalizes highly similar (redundant) embeddings.
    
    Higher score means lower redundancy (better).
    
    Args:
        embeddings: Array of shape (n_samples, n_features)
        threshold: Cosine similarity threshold for considering embeddings redundant (should match user's dedup_threshold)
        
    Returns:
        Normalized score between 0 and 1
    """
    if len(embeddings) < 2:
        return 1.0  # Single embedding has no redundancy
    
    try:
        # Compute pairwise cosine similarities
        similarities = cosine_similarity(embeddings)
        
        # Count pairs with similarity above threshold (excluding diagonal)
        n = len(embeddings)
        upper_triangle = np.triu(similarities, k=1)
        redundant_pairs = np.sum(upper_triangle > threshold)
        
        # Total possible pairs
        total_pairs = n * (n - 1) / 2
        
        # Redundancy ratio (0 = no redundancy, 1 = all redundant)
        redundancy_ratio = redundant_pairs / total_pairs if total_pairs > 0 else 0.0
        
        # Return inverse (higher score = lower redundancy)
        return float(1.0 - redundancy_ratio)
    except Exception as e:
        print(f"Error computing redundancy score: {e}")
        return 0.5


def compute_separability_score(embeddings: np.ndarray, labels: np.ndarray = None) -> float:
    """
    Compute separability score: Measures how well different concepts are separated.
    
    If labels are provided, uses within-cluster vs between-cluster distances.
    Otherwise, uses distribution of pairwise distances.
    
    Args:
        embeddings: Array of shape (n_samples, n_features)
        labels: Optional array of cluster labels
        
    Returns:
        Normalized score between 0 and 1
    """
    if len(embeddings) < 2:
        return 0.5
    
    try:
        # Compute pairwise distance matrix
        distances = squareform(pdist(embeddings, metric='cosine'))
        
        if labels is not None and len(np.unique(labels)) > 1:
            # Compute within-cluster and between-cluster distances
            within_distances = []
            between_distances = []
            
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    if labels[i] == labels[j]:
                        within_distances.append(distances[i, j])
                    else:
                        between_distances.append(distances[i, j])
            
            if len(within_distances) > 0 and len(between_distances) > 0:
                # Silhouette-like score
                mean_within = np.mean(within_distances)
                mean_between = np.mean(between_distances)
                
                # Higher between/within ratio = better separability
                ratio = mean_between / (mean_within + 1e-8)
                score = min(1.0, ratio / 3.0)  # Normalize to 0-1
                return float(score)
        
        # Without labels, use entropy of distance distribution
        # Higher entropy = more varied distances = better separability
        hist, _ = np.histogram(distances[np.triu_indices_from(distances, k=1)], bins=20)
        hist = hist / np.sum(hist) if np.sum(hist) > 0 else hist
        dist_entropy = entropy(hist + 1e-10)
        
        # Normalize by maximum possible entropy
        max_entropy = np.log(20)
        score = dist_entropy / max_entropy if max_entropy > 0 else 0.5
        
        return float(np.clip(score, 0.0, 1.0))
    except Exception as e:
        print(f"Error computing separability score: {e}")
        return 0.5


def compute_stability_score(embeddings: np.ndarray, perturbations: List[np.ndarray] = None) -> float:
    """
    Compute stability score: Measures consistency of embeddings.
    
    If perturbations provided, measures how stable embeddings are to small input changes.
    Otherwise, measures local neighborhood consistency.
    
    Args:
        embeddings: Array of shape (n_samples, n_features)
        perturbations: Optional list of perturbed embedding arrays
        
    Returns:
        Normalized score between 0 and 1
    """
    if len(embeddings) < 2:
        return 0.5
    
    try:
        if perturbations is not None and len(perturbations) > 0:
            # Compute average cosine similarity between original and perturbed
            stabilities = []
            for perturbed in perturbations:
                if len(perturbed) == len(embeddings):
                    similarities = np.diag(cosine_similarity(embeddings, perturbed))
                    stabilities.extend(similarities)
            
            if len(stabilities) > 0:
                return float(np.mean(stabilities))
        
        # Without perturbations, use local consistency
        # Embeddings should have stable nearest neighbors
        similarities = cosine_similarity(embeddings)
        
        # For each embedding, check if its top-k neighbors have similar neighborhoods
        k = min(5, len(embeddings) - 1)
        if k < 1:
            return 0.5
        
        stability_scores = []
        for i in range(len(embeddings)):
            # Get top-k neighbors
            neighbors = np.argsort(similarities[i])[-k-1:-1]  # Exclude self
            
            # Check overlap in neighbors' neighborhoods
            neighbor_overlaps = []
            for n in neighbors:
                n_neighbors = set(np.argsort(similarities[n])[-k-1:-1])
                overlap = len(set(neighbors) & n_neighbors) / k
                neighbor_overlaps.append(overlap)
            
            stability_scores.append(np.mean(neighbor_overlaps))
        
        return float(np.mean(stability_scores))
    except Exception as e:
        print(f"Error computing stability score: {e}")
        return 0.5


def compute_geometry_score(embeddings: np.ndarray) -> float:
    """
    Compute geometry score: Measures healthy geometric properties.
    
    Checks for degenerate cases like embeddings collapsing to a low-dimensional manifold.
    
    Args:
        embeddings: Array of shape (n_samples, n_features)
        
    Returns:
        Normalized score between 0 and 1
    """
    if len(embeddings) < 2:
        return 0.5
    
    # Small samples (<10) don't have meaningful geometry - return neutral score
    if len(embeddings) < 10:
        return 0.5
    
    try:
        # Check effective dimensionality using PCA
        n_components = min(len(embeddings) - 1, embeddings.shape[1])
        if n_components < 1:
            return 0.5
        
        pca = PCA(n_components=n_components)
        pca.fit(embeddings)
        
        # Compute intrinsic dimensionality
        # Use 90% explained variance threshold
        cumsum_var = np.cumsum(pca.explained_variance_ratio_)
        intrinsic_dim = np.searchsorted(cumsum_var, 0.90) + 1
        
        # Score based on intrinsic dimensionality relative to sample size
        # Too low = degenerate, too high = noisy
        # Adjust expectations based on sample size
        if len(embeddings) < 30:
            # Small samples: expect moderate dimensionality
            expected_dim = min(n_components, max(5, int(len(embeddings) * 0.4)))
        elif len(embeddings) < 100:
            # Medium samples: use square root heuristic with floor
            expected_dim = min(n_components, max(8, int(np.sqrt(len(embeddings)))))
        else:
            # Large samples: standard square root heuristic
            expected_dim = min(n_components, int(np.sqrt(len(embeddings))))
        
        print(f"[Geometry] n_embeddings={len(embeddings)}, intrinsic_dim={intrinsic_dim}, expected_dim={expected_dim}")
        
        # Calculate ratio for smoother scoring
        dim_ratio = intrinsic_dim / expected_dim if expected_dim > 0 else 0
        
        if dim_ratio < 0.4:
            # Very low dimensional (collapsed) - linear penalty
            score = dim_ratio / 0.4
            print(f"[Geometry] Collapsed (ratio={dim_ratio:.2f}): score={score:.3f}")
        elif dim_ratio > 2.5:
            # Too high dimensional (noisy/overfitting) - exponential decay
            excess = dim_ratio - 2.5
            score = max(0.4, 1.0 - 0.3 * excess)  # Gentler penalty, min 0.4
            print(f"[Geometry] Too high (ratio={dim_ratio:.2f}): score={score:.3f}")
        elif dim_ratio < 0.7 or dim_ratio > 1.8:
            # Slightly off - small penalty
            if dim_ratio < 0.7:
                score = 0.7 + 0.3 * (dim_ratio / 0.7)
            else:
                score = 0.7 + 0.3 * (1.0 - (dim_ratio - 1.8) / 0.7)
            print(f"[Geometry] Suboptimal (ratio={dim_ratio:.2f}): score={score:.3f}")
        else:
            # Good range (0.7-1.8x expected)
            score = 1.0
            print(f"[Geometry] Good range (ratio={dim_ratio:.2f}): score={score:.3f}")
        
        # Also check for numerical issues (NaN, Inf)
        has_issues = np.any(~np.isfinite(embeddings))
        if has_issues:
            score *= 0.5
            print(f"[Geometry] Has numerical issues, score reduced to {score}")
        
        final_score = float(np.clip(score, 0.0, 1.0))
        print(f"[Geometry] Final score: {final_score}")
        return final_score
    except Exception as e:
        print(f"Error computing geometry score: {e}")
        import traceback
        traceback.print_exc()
        return 0.5


def compute_all_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray = None,
    perturbations: List[np.ndarray] = None,
    redundancy_threshold: float = 0.95
) -> Dict[str, float]:
    """
    Compute all embedding quality metrics.
    
    Args:
        embeddings: Array of shape (n_samples, n_features)
        labels: Optional cluster labels for separability
        perturbations: Optional perturbed embeddings for stability
        redundancy_threshold: Threshold for redundancy detection (should match dedup_threshold)
        
    Returns:
        Dictionary with all metric scores (0-1 range)
    """
    metrics = {
        'redundancy_score': compute_redundancy_score(embeddings, threshold=redundancy_threshold),
        'geometry_score': compute_geometry_score(embeddings)
    }
    
    # Only compute separability if labels are available
    if labels is not None:
        metrics['separability_score'] = compute_separability_score(embeddings, labels)
    else:
        metrics['separability_score'] = 0.5  # Neutral score when no labels
    
    # Only compute stability if perturbations are available
    if perturbations is not None:
        metrics['stability_score'] = compute_stability_score(embeddings, perturbations)
    else:
        metrics['stability_score'] = 0.5  # Neutral score when no perturbations
    
    return metrics


def compute_correlation_with_retrieval(
    embedding_metrics: Dict[str, float],
    retrieval_quality_score: float
) -> Dict[str, float]:
    """
    Compute correlation between embedding metrics and downstream retrieval performance.
    
    This helps validate which embedding metrics actually predict retrieval quality.
    
    Args:
        embedding_metrics: Dictionary of embedding metric scores (0-1 range)
        retrieval_quality_score: Retrieval quality score (0-100 range)
        
    Returns:
        Dictionary with correlation insights (for single data point, returns normalized scores)
    """
    # Normalize retrieval score to 0-1 range for comparison
    normalized_retrieval = retrieval_quality_score / 100.0
    
    # Compute how well each embedding metric aligns with retrieval performance
    # For a single data point, we compute the absolute difference
    correlations = {}
    for metric_name, metric_value in embedding_metrics.items():
        # Lower difference = better correlation
        difference = abs(metric_value - normalized_retrieval)
        # Convert to correlation-like score (1.0 = perfect match, 0.0 = no match)
        correlation_score = max(0.0, 1.0 - difference)
        correlations[f"{metric_name}_alignment"] = correlation_score
    
    return correlations


def aggregate_embedding_quality_score(metrics: Dict[str, float]) -> float:
    """
    Aggregate individual metrics into a single embedding quality score.
    
    Uses weighted average of validated metrics:
    - redundancy_score: 2.0 (most important - directly impacts retrieval)
    - geometry_score: 1.5 (important - checks for degenerate cases)
    - separability_score: 1.0 (if available, otherwise neutral)
    - stability_score: 0.5 (if available, otherwise neutral)
    
    Returns score in 0-100 range for storage.
    
    Args:
        metrics: Dictionary with individual metric scores (0-1 range)
        
    Returns:
        Aggregated score in 0-100 range
    """
    # Core metrics (always computed)
    weights = {
        'redundancy_score': 2.0,
        'geometry_score': 1.5
    }
    
    # Optional metrics (may be neutral if not available)
    optional_weights = {
        'separability_score': 1.0,
        'stability_score': 0.5
    }
    
    # Only include optional metrics if they're not neutral (0.5)
    for metric, weight in optional_weights.items():
        value = metrics.get(metric, 0.5)
        if value != 0.5:  # Not the neutral/default value
            weights[metric] = weight
    
    # Compute weighted average
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0
    
    weighted_sum = sum(metrics.get(metric, 0.0) * weight for metric, weight in weights.items())
    mean_score = weighted_sum / total_weight
    
    # Convert to 0-100 range
    return float(mean_score * 100)

"""
Reranking Service

Reranks retrieved documents using cross-encoder models for improved relevance.
Cross-encoders jointly encode query and document for more accurate relevance scoring.
"""
from typing import List, Tuple, Optional
import numpy as np
from sentence_transformers import CrossEncoder
from app.services.model_manager import ModelManager


class RerankerService:
    """
    Service for reranking retrieved documents using cross-encoder models.
    """
    
    def __init__(
        self,
        reranker_model: Optional[str] = None,
        use_local_model: bool = False
    ):
        """
        Initialize the reranker service.
        
        Args:
            reranker_model: Name/path of cross-encoder model
            use_local_model: Whether to load model from local storage
        """
        self.reranker_model = reranker_model
        self.use_local_model = use_local_model
        self.model = None
        self.model_manager = ModelManager()
        
        if reranker_model:
            self._load_model()
    
    def _load_model(self):
        """Load the cross-encoder reranker model."""
        try:
            # For cross-encoders, we use the CrossEncoder class
            # which is optimized for query-document pair scoring
            if self.use_local_model:
                model_path = self.model_manager.local_models_dir / self.reranker_model
                self.model = CrossEncoder(str(model_path))
                print(f"Loaded local cross-encoder model: {self.reranker_model}")
            else:
                self.model = CrossEncoder(self.reranker_model)
                print(f"Loaded online cross-encoder model: {self.reranker_model}")
        except Exception as e:
            print(f"Error loading reranker model {self.reranker_model}: {e}")
            raise
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        doc_ids: List[int],
        top_k: Optional[int] = None
    ) -> Tuple[List[int], List[float]]:
        """
        Rerank documents based on query-document relevance scores.
        
        Args:
            query: Query text
            documents: List of document texts to rerank
            doc_ids: Original document IDs
            top_k: Number of top documents to return (None = return all reranked)
            
        Returns:
            Tuple of (reranked_doc_ids, reranked_scores)
        """
        if self.model is None:
            print("WARNING: Reranker model is None, returning original order")
            # No reranker loaded, return original order
            if top_k:
                return doc_ids[:top_k], [1.0] * min(top_k, len(doc_ids))
            return doc_ids, [1.0] * len(doc_ids)
        
        if len(documents) == 0:
            return [], []
        
        print(f"DEBUG Reranker: Processing {len(documents)} documents for query: '{query[:50]}...'")
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get relevance scores from cross-encoder
        scores = self.model.predict(pairs)
        
        print(f"DEBUG Reranker: Raw scores - min: {np.min(scores):.4f}, max: {np.max(scores):.4f}, mean: {np.mean(scores):.4f}")
        
        # Check if cross-encoder thinks ANY documents are relevant (positive scores)
        max_raw_score = float(np.max(scores))
        
        # If ALL scores are strongly negative (< -1.0), cross-encoder doesn't think any docs are relevant
        # In this case, skip reranking to preserve the original bi-encoder order
        if max_raw_score < -1.0:
            print(f"WARNING Reranker: All scores < -1.0 (max={max_raw_score:.4f}), cross-encoder doesn't find docs relevant. SKIPPING reranking.")
            # Return original order
            return doc_ids[:top_k] if top_k else doc_ids, [1.0] * (min(top_k, len(doc_ids)) if top_k else len(doc_ids))
        
        # Use sigmoid normalization instead of min-max to preserve confidence
        # Sigmoid maps scores to [0, 1] while preserving relative magnitudes
        # This prevents artificially inflating low-confidence predictions
        scores = 1 / (1 + np.exp(-scores))
        print(f"DEBUG Reranker: Applied sigmoid normalization - min: {np.min(scores):.4f}, max: {np.max(scores):.4f}, mean: {np.mean(scores):.4f}")
        
        # Sort by score (descending)
        sorted_indices = np.argsort(scores)[::-1]
        
        print(f"DEBUG Reranker: Original order: {doc_ids[:5]}")
        
        # Reorder document IDs and scores
        reranked_doc_ids = [doc_ids[i] for i in sorted_indices]
        reranked_scores = [float(scores[i]) for i in sorted_indices]
        
        print(f"DEBUG Reranker: Reranked order: {reranked_doc_ids[:5]}")
        print(f"DEBUG Reranker: Top 5 scores: {reranked_scores[:5]}")
        
        # Return top-k if specified
        if top_k:
            reranked_doc_ids = reranked_doc_ids[:top_k]
            reranked_scores = reranked_scores[:top_k]
        
        return reranked_doc_ids, reranked_scores
    
    def is_available(self) -> bool:
        """Check if reranker is available."""
        return self.model is not None


def get_default_reranker_model() -> str:
    """
    Get default cross-encoder model for reranking.
    
    Returns:
        Model name for default reranker
    """
    # SBERT MS MARCO model - good general purpose reranker
    # NOTE: May not work well for technical/scientific documents
    return "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_recommended_reranker_models() -> List[Tuple[str, str, str]]:
    """
    Get list of recommended cross-encoder models for reranking.
    
    Returns:
        List of (model_name, description, size_category) tuples
    """
    return [
        (
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "Fast MS MARCO model for web queries (80MB) - May struggle with technical docs",
            "small"
        ),
        (
            "cross-encoder/ms-marco-MiniLM-L-12-v2",
            "Better MS MARCO model for web queries (130MB) - May struggle with technical docs",
            "medium"
        ),
        (
            "BAAI/bge-reranker-base",
            "BGE reranker - BEST for technical/scientific docs (440MB) - RECOMMENDED",
            "large"
        ),
        (
            "BAAI/bge-reranker-large",
            "BGE large - EXCELLENT for technical docs, highest quality (1.3GB)",
            "xlarge"
        ),
        (
            "cross-encoder/ms-marco-electra-base",
            "ELECTRA-based model for general queries (440MB)",
            "large"
        ),
        (
            "cross-encoder/ms-marco-TinyBERT-L-2-v2",
            "Tiny model for very fast reranking - web queries only (17MB)",
            "tiny"
        )
    ]

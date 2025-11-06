"""
Embedding Benchmark Runner

Handles:
1. Text chunking with configurable chunk_size and overlap
2. Embedding generation using HuggingFace models
3. Computing embedding quality metrics
4. Testing multiple configurations and finding optimal parameters
"""
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
from app.services.embedding_metrics import compute_all_metrics, aggregate_embedding_quality_score


class EmbeddingBenchmarkRunner:
    """
    Runs embedding benchmarks with different configurations.
    """
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize_embeddings: bool = True,
        enable_deduplication: bool = False,
        dedup_strategy: str = "exact",
        dedup_threshold: float = 0.95
    ):
        """
        Initialize the benchmark runner with an embedding model.
        
        Args:
            model_name: HuggingFace model name or path
            normalize_embeddings: Whether to L2 normalize embeddings
            enable_deduplication: Whether to remove duplicate chunks
            dedup_strategy: Deduplication method (exact, fuzzy, embedding)
            dedup_threshold: Similarity threshold for deduplication (0.0-1.0)
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.enable_deduplication = enable_deduplication
        self.dedup_strategy = dedup_strategy
        self.dedup_threshold = dedup_threshold
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model."""
        try:
            self.model = SentenceTransformer(self.model_name)
            print(f"Loaded embedding model: {self.model_name}")
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            raise
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 512,
        overlap: int = 50
    ) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            chunk_size: Number of characters per chunk
            overlap: Number of overlapping characters between chunks
            
        Returns:
            List of text chunks
        """
        if not text or chunk_size <= 0:
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            
            # Only add non-empty chunks
            if chunk.strip():
                chunks.append(chunk.strip())
            
            # Move to next chunk with overlap
            start = end - overlap
            
            # Prevent infinite loop if overlap >= chunk_size
            if overlap >= chunk_size:
                start = end
        
        return chunks
    
    def deduplicate_chunks(self, chunks: List[str]) -> List[str]:
        """
        Remove duplicate or highly similar chunks.
        
        Args:
            chunks: Input text chunks
            
        Returns:
            Deduplicated list of chunks
        """
        if not chunks or len(chunks) <= 1:
            return chunks
        
        if self.dedup_strategy == "exact":
            # Use dict to preserve order while removing duplicates
            return list(dict.fromkeys(chunks))
        
        elif self.dedup_strategy == "fuzzy":
            # Use fuzzy string matching
            from difflib import SequenceMatcher
            unique = []
            for chunk in chunks:
                is_duplicate = False
                for existing in unique:
                    similarity = SequenceMatcher(None, chunk, existing).ratio()
                    if similarity >= self.dedup_threshold:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique.append(chunk)
            return unique
        
        elif self.dedup_strategy == "embedding":
            # Generate embeddings and compare
            embeddings = self.model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
            unique_indices = []
            
            for i, emb in enumerate(embeddings):
                is_duplicate = False
                for j in unique_indices:
                    # Cosine similarity (dot product when normalized)
                    similarity = np.dot(emb, embeddings[j])
                    if similarity >= self.dedup_threshold:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_indices.append(i)
            
            return [chunks[i] for i in unique_indices]
        
        return chunks
    
    def generate_embeddings(self, chunks: List[str]) -> np.ndarray:
        """
        Generate embeddings for text chunks.
        
        Args:
            chunks: List of text chunks
            
        Returns:
            Array of embeddings, shape (n_chunks, embedding_dim)
        """
        if not chunks:
            return np.array([])
        
        try:
            embeddings = self.model.encode(
                chunks, 
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings
            )
            return embeddings
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            return np.array([])
    
    def run_single_config(
        self,
        text: str,
        chunk_size: int,
        overlap: int
    ) -> Dict:
        """
        Run benchmark for a single configuration.
        
        Args:
            text: Input text to process
            chunk_size: Chunk size parameter
            overlap: Overlap parameter
            
        Returns:
            Dictionary with configuration, metrics, and score
        """
        # Chunk the text
        chunks = self.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        original_chunk_count = len(chunks)
        
        if len(chunks) == 0:
            return {
                'config': {
                    'chunk_size': chunk_size, 
                    'overlap': overlap, 
                    'model_name': self.model_name,
                    'normalize_embeddings': self.normalize_embeddings,
                    'enable_deduplication': self.enable_deduplication,
                    'dedup_strategy': self.dedup_strategy,
                    'dedup_threshold': self.dedup_threshold
                },
                'metrics': None,
                'embedding_quality_score': 0,
                'num_chunks': 0,
                'error': 'No chunks generated'
            }
        
        # Deduplicate if enabled
        if self.enable_deduplication:
            chunks = self.deduplicate_chunks(chunks)
            print(f"Deduplication: {original_chunk_count} → {len(chunks)} chunks ({self.dedup_strategy})")
        
        # Generate embeddings
        embeddings = self.generate_embeddings(chunks)
        
        if len(embeddings) == 0:
            return {
                'config': {
                    'chunk_size': chunk_size, 
                    'overlap': overlap, 
                    'model_name': self.model_name,
                    'normalize_embeddings': self.normalize_embeddings,
                    'enable_deduplication': self.enable_deduplication,
                    'dedup_strategy': self.dedup_strategy,
                    'dedup_threshold': self.dedup_threshold
                },
                'metrics': None,
                'embedding_quality_score': 0,
                'num_chunks': len(chunks),
                'error': 'Failed to generate embeddings'
            }
        
        # Compute all metrics
        metrics = compute_all_metrics(embeddings)
        
        # Aggregate into final score
        quality_score = aggregate_embedding_quality_score(metrics)
        
        return {
            'config': {
                'chunk_size': chunk_size,
                'overlap': overlap,
                'model_name': self.model_name,
                'normalize_embeddings': self.normalize_embeddings,
                'enable_deduplication': self.enable_deduplication,
                'dedup_strategy': self.dedup_strategy,
                'dedup_threshold': self.dedup_threshold
            },
            'metrics': metrics,
            'embedding_quality_score': quality_score,
            'num_chunks': len(chunks),
            'num_chunks_after_dedup': len(chunks),
            'num_chunks_before_dedup': original_chunk_count,
            'embedding_dim': embeddings.shape[1]
        }
    
    def run_grid_search(
        self,
        text: str,
        chunk_sizes: List[int],
        overlap_pcts: List[int]
    ) -> List[Dict]:
        """
        Run benchmark across multiple configurations.
        
        Args:
            text: Input text to process
            chunk_sizes: List of chunk sizes to test
            overlap_pcts: List of overlap percentages to test (0-100)
            
        Returns:
            List of results for each configuration
        """
        results = []
        
        for chunk_size in chunk_sizes:
            for overlap_pct in overlap_pcts:
                # Calculate absolute overlap from percentage
                overlap = int(chunk_size * (overlap_pct / 100.0))
                
                # Skip invalid configurations
                if overlap >= chunk_size:
                    continue
                
                print(f"Testing config: chunk_size={chunk_size}, overlap={overlap} ({overlap_pct}%)")
                result = self.run_single_config(text, chunk_size, overlap)
                
                # Add overlap percentage to result config for clarity
                result['config']['overlap_pct'] = overlap_pct
                
                results.append(result)
        
        # Sort by quality score (descending)
        results.sort(key=lambda x: x['embedding_quality_score'], reverse=True)
        
        return results
    
    def find_optimal_config(
        self,
        text: str,
        chunk_size_range: Tuple[int, int, int] = (256, 1024, 256),
        overlap_pct_range: Tuple[int, int, int] = (0, 20, 10)
    ) -> Dict:
        """
        Find optimal embedding configuration through grid search.
        
        Args:
            text: Input text to process
            chunk_size_range: (min, max, step) for chunk size
            overlap_pct_range: (min, max, step) for overlap percentage (0-100)
            
        Returns:
            Dictionary with optimal configuration and results
        """
        # Generate parameter grids
        chunk_sizes = list(range(chunk_size_range[0], chunk_size_range[1] + 1, chunk_size_range[2]))
        overlap_pcts = list(range(overlap_pct_range[0], overlap_pct_range[1] + 1, overlap_pct_range[2]))
        
        # Run grid search
        results = self.run_grid_search(text, chunk_sizes, overlap_pcts)
        
        if not results:
            return {
                'optimal_config': None,
                'all_results': [],
                'error': 'No valid configurations tested'
            }
        
        # Best result is first (sorted by score)
        optimal = results[0]
        
        return {
            'optimal_config': optimal['config'],
            'optimal_metrics': optimal['metrics'],
            'optimal_score': optimal['embedding_quality_score'],
            'num_configs_tested': len(results),
            'all_results': results[:10]  # Return top 10 for analysis
        }


def run_embedding_benchmark(
    text: str,
    model_name: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
    overlap_pct: Optional[int] = None,
    find_optimal: bool = False,
    chunk_size_range: Optional[Tuple[int, int, int]] = None,
    overlap_pct_range: Optional[Tuple[int, int, int]] = None,
    normalize_embeddings: bool = True,
    enable_deduplication: bool = False,
    dedup_strategy: str = "exact",
    dedup_threshold: float = 0.95
) -> Dict:
    """
    Convenience function to run embedding benchmark.
    
    Args:
        text: Input text to process
        model_name: HuggingFace model name
        chunk_size: Fixed chunk size (if not finding optimal)
        overlap: Fixed overlap in characters (deprecated, use overlap_pct)
        overlap_pct: Fixed overlap as percentage (0-100)
        find_optimal: Whether to search for optimal configuration
        chunk_size_range: Range for chunk size search (min, max, step)
        overlap_pct_range: Range for overlap percentage search (min, max, step)
        normalize_embeddings: Whether to L2 normalize embeddings
        enable_deduplication: Whether to remove duplicate chunks
        dedup_strategy: Deduplication method (exact, fuzzy, embedding)
        dedup_threshold: Similarity threshold for deduplication
        
    Returns:
        Benchmark results including metrics and scores
    """
    runner = EmbeddingBenchmarkRunner(
        model_name=model_name,
        normalize_embeddings=normalize_embeddings,
        enable_deduplication=enable_deduplication,
        dedup_strategy=dedup_strategy,
        dedup_threshold=dedup_threshold
    )
    
    if find_optimal:
        # Use default ranges if not provided
        chunk_size_range = chunk_size_range or (256, 1024, 256)
        overlap_pct_range = overlap_pct_range or (0, 20, 10)
        
        return runner.find_optimal_config(
            text=text,
            chunk_size_range=chunk_size_range,
            overlap_pct_range=overlap_pct_range
        )
    else:
        # Use provided or default single configuration
        chunk_size = chunk_size or 512
        if overlap_pct is not None:
            overlap = int(chunk_size * (overlap_pct / 100.0))
        else:
            overlap = overlap or int(chunk_size * 0.1)  # Default 10%
        
        result = runner.run_single_config(text, chunk_size, overlap)
        return {
            'config': result['config'],
            'metrics': result['metrics'],
            'embedding_quality_score': result['embedding_quality_score'],
            'num_chunks': result.get('num_chunks', 0),
            'embedding_dim': result.get('embedding_dim', 0)
        }

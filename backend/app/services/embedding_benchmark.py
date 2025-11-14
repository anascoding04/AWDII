"""
Embedding Benchmark Runner

Handles:
1. Text chunking with configurable chunk_size and overlap
2. Embedding generation using HuggingFace models (local or online)
3. Computing embedding quality metrics
4. Testing multiple configurations and finding optimal parameters
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from app.services.embedding_metrics import compute_all_metrics, aggregate_embedding_quality_score
from app.services.model_manager import ModelManager


class EmbeddingBenchmarkRunner:
    """
    Runs embedding benchmarks with different configurations.
    """
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_local_model: bool = False,
        normalize_embeddings: bool = True,
        enable_deduplication: bool = False,
        dedup_strategy: str = "exact",
        dedup_threshold: float = 0.95
    ):
        """
        Initialize the benchmark runner with an embedding model.
        
        Args:
            model_name: HuggingFace model name or local model directory name
            use_local_model: Whether to load model from local storage
            normalize_embeddings: Whether to L2 normalize embeddings
            enable_deduplication: Whether to remove duplicate chunks
            dedup_strategy: Deduplication method (exact, fuzzy, embedding)
            dedup_threshold: Similarity threshold for deduplication (0.0-1.0)
        """
        self.model_name = model_name
        self.use_local_model = use_local_model
        self.normalize_embeddings = normalize_embeddings
        self.enable_deduplication = enable_deduplication
        self.dedup_strategy = dedup_strategy
        self.dedup_threshold = dedup_threshold
        self.model = None
        self.model_manager = ModelManager()
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model using ModelManager."""
        try:
            self.model = self.model_manager.load_model(
                model_name=self.model_name,
                use_local=self.use_local_model
            )
            source = "local storage" if self.use_local_model else "HuggingFace Hub"
            print(f"Loaded embedding model from {source}: {self.model_name}")
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            raise
    
    def cleanup(self):
        """
        Clean up GPU memory and release model resources.
        Call this after benchmark completion to free CUDA memory.
        """
        import gc
        import torch
        
        print(f"Cleaning up GPU memory for model: {self.model_name}")
        
        # Delete model reference
        if self.model is not None:
            del self.model
            self.model = None
        
        # Force garbage collection
        gc.collect()
        
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print(f"✓ GPU memory cleared (CUDA cache emptied)")
        else:
            print(f"✓ Model memory cleared (CPU only)")
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 512,
        overlap: int = 50
    ) -> List[str]:
        """
        Split text into overlapping chunks using token-based chunking.
        
        Args:
            text: Input text to chunk
            chunk_size: Number of tokens per chunk
            overlap: Number of overlapping tokens between chunks
            
        Returns:
            List of text chunks
        """
        if not text or chunk_size <= 0:
            return []
        
        # Get the tokenizer from the model (robustly)
        tokenizer = None
        try:
            if hasattr(self.model, 'tokenizer') and self.model.tokenizer is not None:
                tokenizer = self.model.tokenizer
            elif hasattr(self.model, '_first_module'):
                tokenizer = self.model._first_module().tokenizer
        except Exception:
            tokenizer = None

        if tokenizer is None:
            # Fallback: naive character-based chunking
            print("Warning: Could not access tokenizer; falling back to character-based chunking")
            chunks = []
            start = 0
            stride = max(1, chunk_size - overlap)
            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunk = text[start:end]
                if chunk.strip():
                    chunks.append(chunk.strip())
                if end >= len(text):
                    break
                start = start + stride
            return chunks

        # Tokenize the entire text; we will window over tokens to respect chunk_size
        tokens = tokenizer.encode(text, add_special_tokens=False)

        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            if chunk.strip():
                chunks.append(chunk.strip())

            # Move window forward with overlap
            if overlap >= chunk_size:
                # Avoid infinite loop: treat as no overlap
                start = end
            else:
                start = end - overlap

            if end >= len(tokens):
                break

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
        overlap: int,
        store_embeddings: bool = False,
        chroma_collection_name: str = None
    ) -> Dict:
        """
        Run benchmark for a single configuration.
        
        Args:
            text: Input text to process
            chunk_size: Chunk size parameter
            overlap: Overlap parameter (absolute number of tokens)
            store_embeddings: Whether to store embeddings in ChromaDB
            chroma_collection_name: ChromaDB collection name for storage
            
        Returns:
            Dictionary with configuration, metrics, and score
        """
        # Calculate overlap percentage for display
        overlap_pct = int((overlap / chunk_size * 100)) if chunk_size > 0 else 0
        
        # Chunk the text
        chunks = self.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        original_chunk_count = len(chunks)
        
        if len(chunks) == 0:
            return {
                'config': {
                    'chunk_size': chunk_size, 
                    'overlap': overlap,
                    'overlap_pct': overlap_pct,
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
                    'overlap_pct': overlap_pct,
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
        
        # Compute all metrics (pass user's dedup_threshold to redundancy metric)
        metrics = compute_all_metrics(embeddings, redundancy_threshold=self.dedup_threshold)
        
        # Aggregate into final score
        quality_score = aggregate_embedding_quality_score(metrics)
        
        # Store embeddings in ChromaDB if requested
        embeddings_stored = False
        if store_embeddings and chroma_collection_name:
            try:
                from app.services.chroma_service import get_chroma_service
                chroma_service = get_chroma_service()
                
                # Prepare metadata for each chunk
                metadata_list = [
                    {
                        "chunk_size": chunk_size,
                        "overlap": overlap,
                        "model_name": self.model_name,
                        "normalize_embeddings": self.normalize_embeddings,
                        "chunk_length": len(chunk)
                    }
                    for chunk in chunks
                ]
                
                embeddings_stored = chroma_service.store_embeddings(
                    collection_name=chroma_collection_name,
                    embeddings=embeddings,
                    chunks=chunks,
                    metadata_list=metadata_list
                )
                print(f"Stored embeddings in ChromaDB collection: {chroma_collection_name}")
            except Exception as e:
                print(f"Failed to store embeddings in ChromaDB: {e}")
                embeddings_stored = False
        
        result = {
            'config': {
                'chunk_size': chunk_size,
                'overlap': overlap,
                'overlap_pct': overlap_pct,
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
            'embedding_dim': embeddings.shape[1],
            'embeddings_stored': embeddings_stored
        }
        # If model exposes max_seq_length, include for transparency
        if hasattr(self.model, 'max_seq_length') and self.model.max_seq_length:
            result['config']['model_max_seq_length'] = self.model.max_seq_length
        return result
    
    def run_grid_search(
        self,
        text: str,
        chunk_sizes: List[int],
        overlap_pcts: List[int],
        store_embeddings: bool = False,
        chroma_collection_name: str = None
    ) -> List[Dict]:
        """
        Run benchmark across multiple configurations.
        
        Args:
            text: Input text to process
            chunk_sizes: List of chunk sizes to test
            overlap_pcts: List of overlap percentages to test (0-100)
            store_embeddings: Whether to store embeddings (only for best config)
            chroma_collection_name: ChromaDB collection name for storage
            
        Returns:
            List of results for each configuration
        """
        results = []
        
        # Respect model max sequence length to avoid excessive warnings / truncation
        model_max = getattr(self.model, 'max_seq_length', None)
        if model_max is None:
            # Some sentence-transformers expose via model[0].max_seq_length
            try:
                model_max = getattr(self.model, 'max_seq_length', None) or getattr(self.model, 'tokenizer', {}).model_max_length
            except Exception:
                model_max = None

        for original_chunk_size in chunk_sizes:
            # Cap chunk size at model max if defined
            if model_max and original_chunk_size > model_max:
                print(f"Requested chunk_size={original_chunk_size} exceeds model max_seq_length={model_max}; using {model_max} instead.")
                chunk_size = model_max
            else:
                chunk_size = original_chunk_size
            for overlap_pct in overlap_pcts:
                # Calculate absolute overlap from percentage
                overlap = int(chunk_size * (overlap_pct / 100.0))
                
                # Skip invalid configurations
                if overlap >= chunk_size:
                    continue
                
                print(f"Testing config: chunk_size={chunk_size}, overlap={overlap} ({overlap_pct}%)")
                # Don't store embeddings during grid search (will store best config only)
                result = self.run_single_config(text, chunk_size, overlap, store_embeddings=False)
                
                # Add overlap percentage to result config for clarity
                result['config']['overlap_pct'] = overlap_pct
                if original_chunk_size != chunk_size:
                    # Record the originally requested size and rationale
                    result['config']['requested_chunk_size'] = original_chunk_size
                    result['config']['model_max_seq_length'] = model_max
                    result['config']['capped'] = True
                    # Surface a user-friendly warning
                    result['warnings'] = [
                        f"Requested chunk_size={original_chunk_size} exceeded model max_seq_length={model_max}. Used {chunk_size} instead."
                    ]
                
                results.append(result)
        
        # Sort by quality score (descending)
        results.sort(key=lambda x: x['embedding_quality_score'], reverse=True)
        
        return results
    
    def find_optimal_config(
        self,
        text: str,
        chunk_size_range: Tuple[int, int, int] = (256, 1024, 256),
        overlap_pct_range: Tuple[int, int, int] = (0, 20, 10),
        store_embeddings: bool = False,
        chroma_collection_name: str = None
    ) -> Dict:
        """
        Find optimal embedding configuration through grid search.
        
        Args:
            text: Input text to process
            chunk_size_range: (min, max, step) for chunk size
            overlap_pct_range: (min, max, step) for overlap percentage (0-100)
            store_embeddings: Whether to store optimal embeddings in ChromaDB
            chroma_collection_name: ChromaDB collection name for storage
            
        Returns:
            Dictionary with optimal configuration and results
        """
        # Generate parameter grids
        chunk_sizes = list(range(chunk_size_range[0], chunk_size_range[1] + 1, chunk_size_range[2]))
        overlap_pcts = list(range(overlap_pct_range[0], overlap_pct_range[1] + 1, overlap_pct_range[2]))
        
        # Run grid search
        results = self.run_grid_search(text, chunk_sizes, overlap_pcts, store_embeddings=False)
        
        if not results:
            return {
                'optimal_config': None,
                'all_results': [],
                'error': 'No valid configurations tested'
            }
        
        # Best result is first (sorted by score)
        optimal = results[0]
        
        # Store embeddings for the optimal configuration if requested
        embeddings_stored = False
        if store_embeddings and chroma_collection_name:
            print(f"Storing embeddings for optimal config in ChromaDB...")
            optimal_chunk_size = optimal['config']['chunk_size']
            optimal_overlap = optimal['config']['overlap']
            
            # Re-run optimal config with embedding storage
            optimal_with_storage = self.run_single_config(
                text=text,
                chunk_size=optimal_chunk_size,
                overlap=optimal_overlap,
                store_embeddings=True,
                chroma_collection_name=chroma_collection_name
            )
            embeddings_stored = optimal_with_storage.get('embeddings_stored', False)
        
        # Aggregate any warnings from the optimal result
        warnings = optimal.get('warnings', [])
        
        result = {
            'optimal_config': optimal['config'],
            'optimal_metrics': optimal['metrics'],
            'optimal_score': optimal['embedding_quality_score'],
            'num_configs_tested': len(results),
            'all_results': results[:10],  # Return top 10 for analysis
            'embeddings_stored': embeddings_stored,
            'warnings': warnings  # Propagate warnings to user
        }
        
        # Clean up GPU memory after benchmark completion
        self.cleanup()
        
        return result


def run_embedding_benchmark(
    text: str,
    model_name: str,
    use_local_model: bool = False,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
    overlap_pct: Optional[int] = None,
    find_optimal: bool = False,
    chunk_size_range: Optional[Tuple[int, int, int]] = None,
    overlap_pct_range: Optional[Tuple[int, int, int]] = None,
    normalize_embeddings: bool = True,
    enable_deduplication: bool = False,
    dedup_strategy: str = "exact",
    dedup_threshold: float = 0.95,
    store_embeddings: bool = False,
    chroma_collection_name: str = None
) -> Dict:
    """
    Convenience function to run embedding benchmark.
    
    Args:
        text: Input text to process
        model_name: HuggingFace model name or local model directory name
        use_local_model: Whether to load model from local storage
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
        store_embeddings: Whether to store embeddings in ChromaDB
        chroma_collection_name: ChromaDB collection name for storage
        
    Returns:
        Benchmark results including metrics and scores
    """
    # Early validation of text
    if not text or len(text.strip()) < 10:
        return {
            'error': 'Text too short for meaningful embedding analysis (minimum 10 characters)',
            'text_length': len(text.strip()) if text else 0,
            'min_length': 10
        }
    
    runner = EmbeddingBenchmarkRunner(
        model_name=model_name,
        use_local_model=use_local_model,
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
            overlap_pct_range=overlap_pct_range,
            store_embeddings=store_embeddings,
            chroma_collection_name=chroma_collection_name
        )
    else:
        # Use provided or default single configuration
        chunk_size = chunk_size or 512
        if overlap_pct is not None:
            overlap = int(chunk_size * (overlap_pct / 100.0))
        else:
            overlap = overlap or int(chunk_size * 0.1)  # Default 10%
        
        result = runner.run_single_config(
            text, 
            chunk_size, 
            overlap,
            store_embeddings=store_embeddings,
            chroma_collection_name=chroma_collection_name
        )
        return {
            'config': result['config'],
            'metrics': result['metrics'],
            'embedding_quality_score': result['embedding_quality_score'],
            'num_chunks': result.get('num_chunks', 0),
            'embedding_dim': result.get('embedding_dim', 0),
            'embeddings_stored': result.get('embeddings_stored', False)
        }

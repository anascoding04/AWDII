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
        dedup_threshold: float = 0.95,
        api_url: Optional[str] = None
    ):
        """
        Initialize the benchmark runner with an embedding model.
        
        Args:
            model_name: HuggingFace model name, local model directory name, or Ollama model name
            use_local_model: Whether to load model from local storage or use Ollama API
            normalize_embeddings: Whether to L2 normalize embeddings
            enable_deduplication: Whether to remove duplicate chunks
            dedup_strategy: Deduplication method (exact, fuzzy, embedding)
            dedup_threshold: Similarity threshold for deduplication (0.0-1.0)
            api_url: API URL for Ollama (e.g., http://localhost:11434)
        """
        # Ensure model name includes :latest if not specified (for Ollama compatibility)
        if use_local_model and api_url and model_name and ':' not in model_name:
            self.model_name = f"{model_name}:latest"
            print(f"DEBUG: Added :latest suffix to model name: {self.model_name}")
        else:
            self.model_name = model_name
        self.use_local_model = use_local_model
        self.api_url = api_url
        self.normalize_embeddings = normalize_embeddings
        self.enable_deduplication = enable_deduplication
        self.dedup_strategy = dedup_strategy
        self.dedup_threshold = dedup_threshold
        self.model = None
        self.model_manager = ModelManager()
        self.chunking_tokenizer = None  # Cached tokenizer for chunking when using Ollama
        
        # Detect Ollama model names (contain ':')
        is_ollama_model = ':' in self.model_name
        
        # Only load model if NOT using Ollama API
        # When use_local_model=True and api_url is provided, use Ollama API instead
        # Also treat models with ':' as Ollama models
        print(f"DEBUG: EmbeddingBenchmarkRunner init - use_local_model={use_local_model}, api_url={api_url}, model_name={self.model_name}, is_ollama={is_ollama_model}")
        
        if is_ollama_model and not api_url:
            raise ValueError(
                f"Model name '{self.model_name}' appears to be an Ollama model (contains ':'). "
                f"Ollama models require an 'api_url' to be provided. "
                f"Please set 'api_url' (e.g., 'http://localhost:11434') and 'use_local_model=True' to use Ollama models."
            )
        
        # Determine if we should use Ollama API
        should_use_ollama = (use_local_model and api_url) or is_ollama_model
        print(f"DEBUG: should_use_ollama={should_use_ollama} (use_local_model={use_local_model}, api_url={bool(api_url)}, is_ollama={is_ollama_model})")
        
        if should_use_ollama:
            # Using Ollama API - don't load model, will use API calls
            if is_ollama_model and not api_url:
                # This should have been caught above, but just in case
                api_url = "http://localhost:11434"  # Default Ollama URL
                print(f"WARNING: Using default Ollama URL: {api_url}")
            # Ensure api_url is set for Ollama models
            if is_ollama_model and api_url:
                self.api_url = api_url  # Make sure it's set
            print(f"Using Ollama API at {self.api_url} with model: {self.model_name}")
            # Pre-load a lightweight tokenizer for chunking
            try:
                from transformers import AutoTokenizer
                print("Loading lightweight tokenizer for chunking...")
                self.chunking_tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
                print("✓ Tokenizer loaded for chunking")
            except Exception as e:
                print(f"Warning: Could not pre-load tokenizer for chunking: {e}")
                print("Will use character-based chunking as fallback")
        else:
            # Load from HuggingFace or local_models folder
            print(f"DEBUG: Loading model (not using Ollama) - use_local_model={use_local_model}, api_url={api_url}")
            self._load_model()
    
    def _load_model(self):
        """Load the embedding model using ModelManager (HuggingFace or local_models folder)."""
        try:
            # When use_local_model is True but no api_url, load from local_models folder
            # When use_local_model is False, load from HuggingFace
            self.model = self.model_manager.load_model(
                model_name=self.model_name,
                use_local=self.use_local_model and not self.api_url  # Only use local folder if no API URL
            )
            source = "local storage" if (self.use_local_model and not self.api_url) else "HuggingFace Hub"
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
            if self.model is not None:
                # We have a loaded model, try to get its tokenizer
                if hasattr(self.model, 'tokenizer') and self.model.tokenizer is not None:
                    tokenizer = self.model.tokenizer
                elif hasattr(self.model, '_first_module'):
                    tokenizer = self.model._first_module().tokenizer
        except Exception:
            tokenizer = None

        # If no tokenizer from model (e.g., using Ollama), use cached chunking tokenizer
        if tokenizer is None:
            if self.chunking_tokenizer is not None:
                # Use the pre-loaded tokenizer for Ollama mode
                tokenizer = self.chunking_tokenizer
            else:
                # Fallback: approximate token-based chunking using character count
                # Rough estimate: 1 token ≈ 4 characters for English text
                print("Using character-based chunking (no tokenizer available)")
                char_per_token = 4
                char_chunk_size = chunk_size * char_per_token
                char_overlap = overlap * char_per_token
                chunks = []
                start = 0
                stride = max(1, char_chunk_size - char_overlap)
                while start < len(text):
                    end = min(start + char_chunk_size, len(text))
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
    
    def get_embeddings_via_api(self, texts: List[str], use_python_client: bool = False) -> np.ndarray:
        """
        Get embeddings from a local model server (Ollama) via API.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Array of embeddings (n_texts, embedding_dim)
        """
        import requests
        import numpy as np
        
        if not self.api_url:
            raise ValueError("API URL for local model is not set.")
        
        if not self.model_name:
            raise ValueError("Model name is not set.")
        
        try:
            # Try Python ollama client first (more reliable than HTTP API)
            try:
                import ollama
                print(f"Using Python ollama client for embeddings (more reliable than HTTP API)...")
                all_embeddings = []
                total_texts = len(texts)
                
                for i, text in enumerate(texts, 1):
                    if i % 10 == 0 or i == 1:
                        print(f"Processing text {i}/{total_texts}...")
                    result = ollama.embeddings(model=self.model_name, prompt=text)
                    # Python ollama client returns a Pydantic model
                    if hasattr(result, 'embedding'):
                        embedding = result.embedding
                    elif isinstance(result, dict) and 'embedding' in result:
                        embedding = result['embedding']
                    else:
                        raise ValueError("Python client returned unexpected format")
                    
                    if not embedding or len(embedding) == 0:
                        raise ValueError(f"Python client returned empty embedding for text {i}")
                    
                    all_embeddings.append(embedding)
                
                print(f"✓ Generated {len(all_embeddings)} embeddings via Python ollama client")
            except ImportError:
                # Fallback to HTTP API if Python client not available
                print(f"Python ollama client not available, using HTTP API...")
                import requests
                # Ollama embeddings API endpoint
                # Process in batches to avoid overwhelming the API
                all_embeddings = []
                batch_size = 10  # Process 10 texts at a time
                total_texts = len(texts)
                
                print(f"Generating embeddings via Ollama HTTP API for {total_texts} texts...")
                
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    batch_num = (i // batch_size) + 1
                    total_batches = (total_texts + batch_size - 1) // batch_size
                    
                    # Ollama doesn't support batch, so process each text separately
                    embeddings = []
                    for j, text in enumerate(batch):
                        text_num = i + j + 1
                        print(f"Processing text {text_num}/{total_texts} (batch {batch_num}/{total_batches})...")
                        try:
                            response = requests.post(
                                f"{self.api_url}/api/embeddings",
                                json={
                                    "model": self.model_name,
                                    "input": text
                                },
                                timeout=300  # Increased timeout to 5 minutes for large texts
                            )
                            response.raise_for_status()
                            data = response.json()
                            
                            # Debug: print response structure for first request
                            if text_num == 1:
                                print(f"DEBUG: Ollama API response keys: {list(data.keys()) if isinstance(data, dict) else 'not a dict'}")
                                if isinstance(data, dict) and "embedding" in data:
                                    emb = data["embedding"]
                                    print(f"DEBUG: Embedding type: {type(emb)}, length: {len(emb) if hasattr(emb, '__len__') else 'N/A'}")
                                    if isinstance(emb, list) and len(emb) > 0:
                                        print(f"DEBUG: First embedding value: {emb[0]}, dtype: {type(emb[0])}")
                            
                            # Ollama returns {"embedding": [...]}
                            if isinstance(data, dict) and "embedding" in data:
                                embedding = data["embedding"]
                                # Ensure it's a list/array
                                if not isinstance(embedding, (list, np.ndarray)):
                                    raise ValueError(f"Embedding is not a list/array: {type(embedding)}")
                                if len(embedding) == 0:
                                    # Try using Python ollama client as fallback
                                    print(f"WARNING: HTTP API returned empty embedding, trying Python ollama client...")
                                    try:
                                        import ollama
                                        result = ollama.embeddings(model=self.model_name, prompt=text)
                                        # Python ollama client returns a Pydantic model, not a dict
                                        if hasattr(result, 'embedding'):
                                            embedding = result.embedding
                                        elif isinstance(result, dict) and 'embedding' in result:
                                            embedding = result['embedding']
                                        else:
                                            raise ValueError("Python client returned unexpected format")
                                        
                                        if embedding and len(embedding) > 0:
                                            print(f"✓ Got embedding via Python client (length: {len(embedding)})")
                                        else:
                                            raise ValueError("Python client also returned empty embedding")
                                    except ImportError:
                                        print("Python ollama client not available, install with: pip install ollama")
                                        error_msg = (
                                            f"Ollama HTTP API returned empty embedding for text {text_num}. "
                                            f"This is a known Ollama bug. Try:\n"
                                            f"1. Install Python ollama client: pip install ollama\n"
                                            f"2. Restart Ollama: sudo systemctl restart ollama\n"
                                            f"3. Re-pull the model: ollama pull {self.model_name}\n"
                                            f"4. Check if model supports embeddings: ollama show {self.model_name}\n"
                                            f"Text: {text[:100]}..."
                                        )
                                        raise ValueError(error_msg)
                                    except Exception as e:
                                        error_msg = (
                                            f"Both HTTP API and Python client failed for text {text_num}. "
                                            f"Error: {str(e)}\n"
                                            f"Model: {self.model_name}\n"
                                            f"Text: {text[:100]}..."
                                        )
                                        raise ValueError(error_msg)
                                embeddings.append(embedding)
                            else:
                                raise ValueError(f"Unexpected response format from Ollama API. Expected 'embedding' key. Got: {list(data.keys()) if isinstance(data, dict) else type(data)}")
                        except requests.exceptions.Timeout:
                            raise ValueError(f"Ollama API request timed out for text {text_num}. The text may be too long or Ollama may be overloaded.")
                        except requests.exceptions.RequestException as e:
                            raise ValueError(f"Ollama API error for text {text_num}: {str(e)}")
                    
                    all_embeddings.extend(embeddings)
                    print(f"✓ Completed batch {batch_num}/{total_batches}")
            
            if not all_embeddings:
                raise ValueError("No embeddings were generated from Ollama API")
            
            embeddings_array = np.array(all_embeddings)
            
            # Validate embeddings
            if embeddings_array.size == 0:
                raise ValueError("Embeddings array is empty")
            
            if embeddings_array.shape[0] == 0:
                raise ValueError("No embeddings in array")
            
            # Check for NaN or Inf values
            if np.any(np.isnan(embeddings_array)) or np.any(np.isinf(embeddings_array)):
                print(f"Warning: Embeddings contain NaN or Inf values. Shape: {embeddings_array.shape}")
                # Replace NaN with 0 and Inf with large finite values
                embeddings_array = np.nan_to_num(embeddings_array, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # Check if all embeddings are zeros
            if np.all(embeddings_array == 0):
                raise ValueError("All embeddings are zeros - Ollama API may not be returning valid embeddings")
            
            print(f"Generated embeddings array: shape={embeddings_array.shape}, dtype={embeddings_array.dtype}")
            print(f"Embedding stats: min={np.min(embeddings_array):.4f}, max={np.max(embeddings_array):.4f}, mean={np.mean(embeddings_array):.4f}, std={np.std(embeddings_array):.4f}")
            
            # Normalize if requested
            if self.normalize_embeddings:
                norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
                embeddings_array = embeddings_array / norms
                print(f"After normalization: min={np.min(embeddings_array):.4f}, max={np.max(embeddings_array):.4f}, mean={np.mean(embeddings_array):.4f}")
            
            return embeddings_array
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Failed to get embeddings from Ollama API at {self.api_url}: {str(e)}")
    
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
        
        # Use Ollama API if configured
        if self.use_local_model and self.api_url:
            return self.get_embeddings_via_api(chunks)
        
        # Otherwise use loaded model
        if self.model is None:
            raise ValueError("Model not loaded and Ollama API not configured")
        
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
        # Only check model max_seq_length if we have a loaded model (not using Ollama API)
        model_max = None
        if self.model is not None:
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
    chroma_collection_name: str = None,
    api_url: Optional[str] = None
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
        dedup_threshold=dedup_threshold,
        api_url=api_url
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

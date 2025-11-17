"""
Retrieval Benchmark Runner

Runs retrieval benchmarks with different configurations.
Tests top_k, similarity metrics, and retriever models to find optimal settings.
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
import time
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import faiss

from app.services.retrieval_metrics import (
    compute_all_retrieval_metrics,
    normalize_metrics,
    aggregate_retrieval_quality_score,
    compute_absolute_quality_score,
    compute_performance_score
)
from app.services.chroma_service import get_chroma_service
from app.services.model_manager import ModelManager


class SimpleVectorStore:
    """
    Simple in-memory vector store using FAISS or sklearn.
    Supports cosine, dot product, and euclidean distance.
    """
    
    def __init__(
        self, 
        similarity_metric: str = "cosine",
        backend: str = "faiss"
    ):
        """
        Initialize vector store.
        
        Args:
            similarity_metric: 'cosine', 'dot', or 'euclidean'
            backend: 'faiss' or 'sklearn'
        """
        self.similarity_metric = similarity_metric
        self.backend = backend
        self.embeddings = None
        self.index = None
        self.doc_ids = []
    
    def add_documents(self, embeddings: np.ndarray, doc_ids: List[int]):
        """
        Add document embeddings to the store.
        
        Args:
            embeddings: Array of embeddings (n_docs, embedding_dim)
            doc_ids: List of document IDs
        """
        self.embeddings = embeddings.astype('float32')
        self.doc_ids = doc_ids
        
        if self.backend == "faiss":
            dimension = embeddings.shape[1]
            
            if self.similarity_metric == "cosine":
                # L2 normalize for cosine similarity
                faiss.normalize_L2(self.embeddings)
                self.index = faiss.IndexFlatIP(dimension)  # Inner product
            elif self.similarity_metric == "dot":
                self.index = faiss.IndexFlatIP(dimension)  # Inner product
            elif self.similarity_metric == "euclidean":
                self.index = faiss.IndexFlatL2(dimension)  # L2 distance
            else:
                raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
            
            self.index.add(self.embeddings)
    
    def search(self, query_embedding: np.ndarray, k: int) -> Tuple[List[int], List[float]]:
        """
        Search for top-k most similar documents.
        
        Args:
            query_embedding: Query embedding (1D array)
            k: Number of results to return
            
        Returns:
            Tuple of (doc_ids, similarity_scores)
        """
        query = query_embedding.reshape(1, -1).astype('float32')
        
        if self.backend == "faiss":
            if self.similarity_metric == "cosine":
                faiss.normalize_L2(query)
            
            start_time = time.time()
            distances, indices = self.index.search(query, min(k, len(self.doc_ids)))
            latency_ms = (time.time() - start_time) * 1000
            
            # Convert to similarities (FAISS returns distances)
            if self.similarity_metric == "euclidean":
                # Convert L2 distance to similarity (lower distance = higher similarity)
                max_dist = distances[0].max() if len(distances[0]) > 0 else 1.0
                similarities = 1 - (distances[0] / max_dist) if max_dist > 0 else np.ones_like(distances[0])
            else:
                # For inner product, higher is better
                similarities = distances[0]
            
            retrieved_doc_ids = [self.doc_ids[idx] for idx in indices[0]]
            
            return retrieved_doc_ids, similarities.tolist(), latency_ms
        
        else:  # sklearn
            start_time = time.time()
            
            if self.similarity_metric == "cosine":
                similarities = cosine_similarity(query, self.embeddings)[0]
            elif self.similarity_metric == "dot":
                similarities = np.dot(self.embeddings, query.T).flatten()
            elif self.similarity_metric == "euclidean":
                distances = euclidean_distances(query, self.embeddings)[0]
                max_dist = distances.max() if len(distances) > 0 else 1.0
                similarities = 1 - (distances / max_dist) if max_dist > 0 else np.ones_like(distances)
            else:
                raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
            
            latency_ms = (time.time() - start_time) * 1000
            
            # Get top-k indices
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            retrieved_doc_ids = [self.doc_ids[idx] for idx in top_k_indices]
            top_similarities = [similarities[idx] for idx in top_k_indices]
            
            return retrieved_doc_ids, top_similarities, latency_ms


class RetrievalBenchmarkRunner:
    """
    Runs retrieval benchmarks with different configurations.
    Supports grid search over top_k values and similarity metrics.
    """
    
    def __init__(
        self,
        retriever_model: str = "tfidf",
        use_local_retriever: bool = False,
        vector_store_backend: str = "faiss",
        linked_embedding_collection_id: Optional[str] = None,
        custom_test_questions: Optional[str] = None,
        api_url: Optional[str] = None
    ):
        """
        Initialize the retrieval benchmark runner.
        
        Args:
            retriever_model: Model name for embeddings (e.g., 'tfidf', 'all-MiniLM-L6-v2')
            use_local_retriever: Whether to load retriever model from local storage
            vector_store_backend: 'faiss' or 'sklearn'
            linked_embedding_collection_id: Optional ChromaDB collection ID to use existing embeddings
            custom_test_questions: Optional JSON string with custom test questions
        """
        self.retriever_model = retriever_model
        self.use_local_retriever = use_local_retriever
        self.vector_store_backend = vector_store_backend
        self.vectorizer = None
        self.document_embeddings = None
        self.linked_embedding_collection_id = linked_embedding_collection_id
        self.custom_test_questions = custom_test_questions
        self.chroma_service = get_chroma_service() if linked_embedding_collection_id else None
        self.model_manager = ModelManager()
        self.api_url = api_url
        
        # If using linked embeddings, we'll need sentence transformer for queries
        # UNLESS we're using Ollama API, in which case we'll use the API for queries too
        self.sentence_transformer_model = None
        if self.linked_embedding_collection_id and not (use_local_retriever and api_url):
            print("DEBUG: Initializing sentence transformer for queries...")
            # Use default model or specified retriever model
            model_name = retriever_model if retriever_model != "tfidf" else "sentence-transformers/all-MiniLM-L6-v2"
            # Only use local_models folder if use_local_retriever is True AND api_url is None
            # If api_url is provided, we're using Ollama API, not local_models folder
            self.sentence_transformer_model = self.model_manager.load_model(
                model_name=model_name,
                use_local=use_local_retriever and not api_url  # Only use local folder if no API URL
            )
            source = "local storage" if (use_local_retriever and not api_url) else "HuggingFace Hub"
            print(f"DEBUG: Sentence transformer loaded from {source}: {model_name}")
        elif use_local_retriever and api_url:
            print(f"DEBUG: Using Ollama API at {api_url} for retriever queries with model: {retriever_model}")
    
    def cleanup(self):
        """
        Clean up GPU memory and release model resources.
        Call this after benchmark completion to free CUDA memory.
        """
        import gc
        import torch
        
        print(f"Cleaning up GPU memory for retrieval benchmark")
        
        # Delete model references
        if self.sentence_transformer_model is not None:
            del self.sentence_transformer_model
            self.sentence_transformer_model = None
        
        if self.vectorizer is not None:
            del self.vectorizer
            self.vectorizer = None
        
        if self.document_embeddings is not None:
            del self.document_embeddings
            self.document_embeddings = None
        
        # Force garbage collection
        gc.collect()
        
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print(f"✓ GPU memory cleared (CUDA cache emptied)")
        else:
            print(f"✓ Model memory cleared (CPU only)")
    
    def chunk_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text
            chunk_size: Size of each chunk in characters
            overlap: Overlap between chunks in characters
            
        Returns:
            List of text chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            
            if len(chunk.strip()) > 0:
                chunks.append(chunk)
            
            # Move start position
            if end >= text_length:
                break
            start = end - overlap
            if start < 0:
                start = 0
        
        return chunks
    
    def load_embeddings_from_linked_benchmark(self) -> Tuple[np.ndarray, List[str]]:
        """
        Load embeddings from a linked embedding benchmark's ChromaDB collection.
        
        Returns:
            Tuple of (embeddings array, list of text chunks)
        """
        if not self.linked_embedding_collection_id or not self.chroma_service:
            raise ValueError("No linked embedding collection ID provided")
        
        try:
            # Get all embeddings from ChromaDB collection
            result = self.chroma_service.get_embeddings(
                self.linked_embedding_collection_id,
                limit=10000  # Get all embeddings
            )
            
            # Check if embeddings and documents exist (be careful with array truth values)
            if result.get('embeddings') is None or result.get('documents') is None:
                raise ValueError("No embeddings found in linked collection")
            
            if len(result['embeddings']) == 0 or len(result['documents']) == 0:
                raise ValueError("Linked collection is empty")
            
            embeddings = np.array(result['embeddings'])
            chunks = result['documents']
            
            return embeddings, chunks
            
        except Exception as e:
            raise ValueError(f"Failed to load embeddings from linked benchmark: {str(e)}")
    
    def parse_custom_test_questions(self, chunks: List[str], chunk_embeddings: Optional[np.ndarray] = None) -> List[Tuple[str, List[int], Dict[int, float]]]:
        """
        Parse custom test questions from JSON format.
        
        Expected JSON format:
        [
            {
                "question": "What is...",
                "ground_truth": "The answer is..."
            }
        ]
        
        For each question, we'll:
        1. Generate embedding for the ground truth
        2. Find which chunks contain information similar to ground truth
        3. Mark those as relevant chunks with scores
        
        Args:
            chunks: List of text chunks
            chunk_embeddings: Pre-computed embeddings for chunks (when using linked embeddings)
        
        Returns:
            List of (query_text, relevant_doc_ids, relevance_scores)
        """
        if not self.custom_test_questions:
            return []
        
        print(f"DEBUG: Parsing custom test questions. Has linked_embedding_collection_id: {self.linked_embedding_collection_id is not None}")
        print(f"DEBUG: chunk_embeddings shape: {chunk_embeddings.shape if chunk_embeddings is not None else 'None'}")
        print(f"DEBUG: Number of chunks: {len(chunks)}")
        
        try:
            questions_data = json.loads(self.custom_test_questions)
            
            if not isinstance(questions_data, list):
                raise ValueError("Test questions must be a JSON array")
            
            print(f"DEBUG: Loaded {len(questions_data)} questions")
            
            parsed_questions = []
            
            # For linked embeddings: use sentence transformer (same model as embedding benchmarks)
            # For local embeddings: use TF-IDF
            if self.linked_embedding_collection_id and chunk_embeddings is not None:
                # Check if we're using Ollama API - if so, don't load a model
                if self.use_local_retriever and self.api_url:
                    print("DEBUG: Using Ollama API for queries, no model loading needed")
                    model = None  # Will use API calls instead
                else:
                    # Use the model from initialization or load a new one
                    try:
                        print("DEBUG: Using sentence transformer model for queries...")
                        if self.sentence_transformer_model is None:
                            # Fallback: load default model from HuggingFace (not local_models)
                            model = self.model_manager.load_model(
                                model_name="sentence-transformers/all-MiniLM-L6-v2",
                                use_local=False
                            )
                        else:
                            model = self.sentence_transformer_model
                        print(f"DEBUG: Model loaded successfully. Device: {model.device}")
                    except Exception as e:
                        raise ValueError(f"Failed to load sentence transformer model: {str(e)}")
                
                for item in questions_data:
                    if not isinstance(item, dict):
                        continue
                    
                    question = item.get('question', '')
                    ground_truth = item.get('ground_truth', '')
                    
                    if not question or not ground_truth:
                        continue
                    
                    try:
                        # Generate embedding for ground truth
                        print(f"DEBUG: Encoding ground truth: {ground_truth[:50]}...")
                        if self.use_local_retriever and self.api_url:
                            # Use Ollama API
                            ground_truth_embedding = self.get_embeddings_via_api([ground_truth])[0]
                        else:
                            # Use sentence transformer
                            ground_truth_embedding = model.encode([ground_truth])[0]
                        print(f"DEBUG: Ground truth embedding shape: {ground_truth_embedding.shape}")
                    except Exception as e:
                        print(f"ERROR: Failed to encode ground truth: {str(e)}")
                        raise ValueError(f"Failed to encode ground truth text: {str(e)}")
                    
                    # Find chunks semantically similar to ground truth
                    similarities = cosine_similarity(
                        ground_truth_embedding.reshape(1, -1),
                        chunk_embeddings
                    )[0]
                    
                    # Use adaptive threshold: top 30% of similarity scores or 0.5 minimum
                    # This ensures we only mark truly relevant chunks
                    sorted_sims = sorted(similarities, reverse=True)
                    top_30_percent_index = max(1, int(len(sorted_sims) * 0.3))
                    adaptive_threshold = max(0.5, sorted_sims[top_30_percent_index])
                    
                    relevant_doc_ids = []
                    relevance_scores = {}
                    
                    for doc_id, sim in enumerate(similarities):
                        if sim >= adaptive_threshold:
                            relevant_doc_ids.append(doc_id)
                            relevance_scores[doc_id] = float(sim)
                    
                    print(f"DEBUG: Found {len(relevant_doc_ids)} relevant chunks (threshold={adaptive_threshold:.3f}, max_sim={max(similarities):.3f})")
                    
                    # Only add if we found relevant chunks
                    if relevant_doc_ids:
                        parsed_questions.append((question, relevant_doc_ids, relevance_scores))
            else:
                # For non-linked embeddings (using TF-IDF), generate embeddings locally
                # Generate embeddings for all chunks if not already done
                if chunk_embeddings is None:
                    chunk_embeddings = self.generate_embeddings(chunks)
                
                for item in questions_data:
                    if not isinstance(item, dict):
                        continue
                    
                    question = item.get('question', '')
                    ground_truth = item.get('ground_truth', '')
                    
                    if not question or not ground_truth:
                        continue
                    
                    # Generate embedding for ground truth answer
                    ground_truth_embedding = self.generate_embeddings([ground_truth])[0]
                    
                    # Find chunks that are semantically similar to the ground truth
                    # These are the "relevant" chunks that should be retrieved
                    similarities = cosine_similarity(
                        ground_truth_embedding.reshape(1, -1),
                        chunk_embeddings
                    )[0]
                    
                    # Use adaptive threshold: top 30% of similarity scores or 0.5 minimum
                    sorted_sims = sorted(similarities, reverse=True)
                    top_30_percent_index = max(1, int(len(sorted_sims) * 0.3))
                    adaptive_threshold = max(0.5, sorted_sims[top_30_percent_index])
                    
                    relevant_doc_ids = []
                    relevance_scores = {}
                    
                    for doc_id, sim in enumerate(similarities):
                        if sim >= adaptive_threshold:
                            relevant_doc_ids.append(doc_id)
                            relevance_scores[doc_id] = float(sim)
                    
                    # Only add if we found relevant chunks
                    if relevant_doc_ids:
                        parsed_questions.append((question, relevant_doc_ids, relevance_scores))
            
            return parsed_questions
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format for test questions: {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to parse test questions: {str(e)}")
    
    def get_embeddings_via_api(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings from a local model server (Ollama) via API.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Array of embeddings (n_texts, embedding_dim)
        """
        import numpy as np
        
        if not self.api_url:
            raise ValueError("API URL for local retriever model is not set.")
        
        if not self.retriever_model:
            raise ValueError("Retriever model name is not set.")
        
        try:
            # Use Python ollama client (more reliable than HTTP API)
            import ollama
            print(f"Using Python ollama client for retrieval embeddings...")
            embeddings = []
            total_texts = len(texts)
            
            for i, text in enumerate(texts, 1):
                if i % 10 == 0 or i == 1:
                    print(f"Processing text {i}/{total_texts}...")
                result = ollama.embeddings(model=self.retriever_model, prompt=text)
                # Python ollama client returns a Pydantic model
                if hasattr(result, 'embedding'):
                    embedding = result.embedding
                elif isinstance(result, dict) and 'embedding' in result:
                    embedding = result['embedding']
                else:
                    raise ValueError("Python client returned unexpected format")
                
                if not embedding or len(embedding) == 0:
                    raise ValueError(f"Python client returned empty embedding for text {i}")
                
                embeddings.append(embedding)
            
            embeddings_array = np.array(embeddings)
            print(f"✓ Generated {len(embeddings)} embeddings via Python ollama client")
            
            # Validate embeddings
            if embeddings_array.size == 0:
                raise ValueError("Embeddings array is empty")
            
            if embeddings_array.shape[0] == 0:
                raise ValueError("No embeddings in array")
            
            # Check for NaN or Inf values
            if np.any(np.isnan(embeddings_array)) or np.any(np.isinf(embeddings_array)):
                print(f"Warning: Embeddings contain NaN or Inf values. Shape: {embeddings_array.shape}")
                embeddings_array = np.nan_to_num(embeddings_array, nan=0.0, posinf=1.0, neginf=-1.0)
            
            return embeddings_array
        except ImportError:
            # Fallback to HTTP API if Python client not available
            print(f"Python ollama client not available, using HTTP API...")
            import requests
            embeddings = []
            for text in texts:
                response = requests.post(
                    f"{self.api_url}/api/embeddings",
                    json={
                        "model": self.retriever_model,
                        "input": text
                    },
                    timeout=300
                )
                response.raise_for_status()
                data = response.json()
                
                # Ollama returns {"embedding": [...]}
                if isinstance(data, dict) and "embedding" in data:
                    embedding = data["embedding"]
                    if len(embedding) == 0:
                        raise ValueError(f"HTTP API returned empty embedding. This is a known Ollama bug. Install Python ollama client: pip install ollama")
                    embeddings.append(embedding)
                else:
                    raise ValueError(f"Unexpected response format from Ollama API: {data}")
            
            return np.array(embeddings)
        except Exception as e:
            raise ValueError(f"Failed to get embeddings from Ollama: {str(e)}")
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for text chunks.
        
        Args:
            texts: List of text chunks
            
        Returns:
            Array of embeddings (n_chunks, embedding_dim)
        """
        if self.use_local_retriever and self.api_url:
            return self.get_embeddings_via_api(texts)
        if self.retriever_model == "tfidf":
            if self.vectorizer is None:
                self.vectorizer = TfidfVectorizer(
                    max_features=512,
                    ngram_range=(1, 2),
                    min_df=1
                )
                embeddings = self.vectorizer.fit_transform(texts).toarray()
            else:
                embeddings = self.vectorizer.transform(texts).toarray()
            
            return embeddings
        else:
            raise ValueError(f"Unsupported retriever model: {self.retriever_model}")
    
    def create_synthetic_queries(
        self, 
        chunks: List[str], 
        num_queries: int = 10
    ) -> List[Tuple[str, List[int], Dict[int, float]]]:
        """
        Create synthetic queries for testing retrieval quality.
        
        For each query, we:
        1. Select a random chunk as the "query"
        2. Mark similar chunks as relevant
        3. Assign relevance scores based on similarity
        
        Args:
            chunks: List of text chunks
            num_queries: Number of queries to generate
            
        Returns:
            List of (query, relevant_doc_ids, relevance_scores)
        """
        queries = []
        num_chunks = len(chunks)
        
        if num_chunks == 0:
            return queries
        
        # Generate embeddings for all chunks
        chunk_embeddings = self.generate_embeddings(chunks)
        
        # Select query indices (evenly spaced)
        query_indices = np.linspace(0, num_chunks - 1, min(num_queries, num_chunks), dtype=int)
        
        for query_idx in query_indices:
            query_text = chunks[query_idx]
            query_embedding = chunk_embeddings[query_idx]
            
            # Compute similarities to all chunks
            similarities = cosine_similarity(
                query_embedding.reshape(1, -1), 
                chunk_embeddings
            )[0]
            
            # Define relevant documents (similarity > 0.3, excluding the query itself)
            relevant_threshold = 0.3
            relevant_doc_ids = []
            relevance_scores = {}
            
            for doc_id, sim in enumerate(similarities):
                if doc_id != query_idx and sim > relevant_threshold:
                    relevant_doc_ids.append(doc_id)
                    relevance_scores[doc_id] = float(sim)
            
            # Always include the query document as highly relevant
            relevant_doc_ids.append(query_idx)
            relevance_scores[query_idx] = 1.0
            
            queries.append((query_text, relevant_doc_ids, relevance_scores))
        
        return queries
    
    def run_single_config(
        self,
        chunks: List[str],
        chunk_embeddings: np.ndarray,
        queries: List[Tuple[str, List[int], Dict[int, float]]],
        top_k: int,
        similarity_metric: str
    ) -> Dict:
        """
        Run retrieval benchmark for a single configuration.
        
        Args:
            chunks: List of text chunks
            chunk_embeddings: Embeddings for all chunks
            queries: List of (query_text, relevant_docs, relevance_scores)
            top_k: Number of documents to retrieve
            similarity_metric: Similarity metric to use
            
        Returns:
            Dictionary with configuration and metrics
        """
        # Create vector store
        vector_store = SimpleVectorStore(
            similarity_metric=similarity_metric,
            backend=self.vector_store_backend
        )
        
        doc_ids = list(range(len(chunks)))
        vector_store.add_documents(chunk_embeddings, doc_ids)
        
        # Run queries and collect metrics
        all_metrics = []
        detailed_results = []  # Store detailed results for each query
        
        for query_text, relevant_docs, relevance_scores in queries:
            # Generate query embedding
            # Use Ollama API if configured, otherwise use sentence transformer if we have linked embeddings, otherwise use TF-IDF
            if self.use_local_retriever and self.api_url:
                # Use Ollama API for query embedding
                query_embedding = self.get_embeddings_via_api([query_text])[0]
            elif self.sentence_transformer_model is not None:
                query_embedding = self.sentence_transformer_model.encode([query_text])[0]
            else:
                query_embedding = self.generate_embeddings([query_text])[0]
            
            # Retrieve documents
            retrieved_docs, similarities, latency_ms = vector_store.search(
                query_embedding, 
                top_k
            )
            
            # Get embeddings for retrieved docs
            retrieved_embeddings = chunk_embeddings[retrieved_docs]
            
            # Compute metrics
            metrics = compute_all_retrieval_metrics(
                retrieved_docs=retrieved_docs,
                relevant_docs=relevant_docs,
                relevance_scores=relevance_scores,
                similarities=similarities,
                embeddings=retrieved_embeddings,
                k=top_k,
                similarity_metric=similarity_metric,
                latency_ms=latency_ms
            )
            
            all_metrics.append(metrics)
            
            # Store detailed results for this query
            retrieved_chunks = []
            for doc_id, similarity in zip(retrieved_docs, similarities):
                retrieved_chunks.append({
                    'chunk_id': int(doc_id),
                    'chunk_text': chunks[doc_id][:200] + '...' if len(chunks[doc_id]) > 200 else chunks[doc_id],
                    'similarity_score': float(similarity),
                    'is_relevant': int(doc_id) in relevant_docs,
                    'relevance_score': relevance_scores.get(int(doc_id), 0.0)
                })
            
            detailed_results.append({
                'query': query_text,
                'retrieved_chunks': retrieved_chunks,
                'metrics': {k: float(v) for k, v in metrics.items()},
                'ground_truth': {
                    'relevant_chunk_ids': [int(x) for x in relevant_docs],
                    'total_relevant': len(relevant_docs)
                }
            })
        
        # Average metrics across all queries
        avg_metrics = {}
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics]
            avg_metrics[key] = float(np.mean(values))
        
        # Debug output for k selection
        print(f"\n📊 Config: top_k={top_k}, metric={similarity_metric}")
        print(f"   Recall={avg_metrics.get('recall_at_k', 0):.3f}, Precision={avg_metrics.get('precision_at_k', 0):.3f}, F1={avg_metrics.get('f1_at_k', 0):.3f}")
        print(f"   MRR={avg_metrics.get('mrr', 0):.3f}, nDCG={avg_metrics.get('ndcg_at_k', 0):.3f}")
        
        # Build result
        result = {
            'config': {
                'top_k': top_k,
                'similarity_metric': similarity_metric,
                'retriever_model': self.retriever_model,
                'vector_store_backend': self.vector_store_backend
            },
            'metrics': avg_metrics,
            'detailed_results': detailed_results  # Include detailed query-by-query results
        }
        
        return result
    
    def run_grid_search(
        self,
        text: str,
        chunk_size: int,
        overlap: int,
        top_k_range: Tuple[int, int, int],
        similarity_metrics: List[str]
    ) -> List[Dict]:
        """
        Run grid search over retrieval configurations.
        
        Args:
            text: Input document text (ignored if using linked embeddings)
            chunk_size: Chunk size for splitting text (ignored if using linked embeddings)
            overlap: Overlap between chunks (ignored if using linked embeddings)
            top_k_range: (min, max, step) for top_k values
            similarity_metrics: List of similarity metrics to test
            
        Returns:
            List of results for each configuration
        """
        # Use linked embeddings if available, otherwise generate from text
        if self.linked_embedding_collection_id:
            try:
                chunk_embeddings, chunks = self.load_embeddings_from_linked_benchmark()
            except Exception as e:
                raise ValueError(f"Failed to load linked embeddings: {str(e)}")
        else:
            # Chunk the text
            chunks = self.chunk_text(text, chunk_size, overlap)
            
            if len(chunks) == 0:
                return []
            
            # Generate embeddings once
            chunk_embeddings = self.generate_embeddings(chunks)
        
        # Use custom test questions if provided, otherwise create synthetic queries
        if self.custom_test_questions:
            try:
                queries = self.parse_custom_test_questions(chunks, chunk_embeddings)
                if len(queries) == 0:
                    raise ValueError("No valid test questions found")
            except Exception as e:
                raise ValueError(f"Failed to parse custom test questions: {str(e)}")
        else:
            # Create synthetic queries
            queries = self.create_synthetic_queries(chunks, num_queries=10)
        
        if len(queries) == 0:
            return []
        
        # Generate top_k values
        top_k_min, top_k_max, top_k_step = top_k_range
        
        # Validate top_k range against number of chunks
        num_chunks = len(chunks)
        
        if top_k_min > num_chunks:
            raise ValueError(
                f"Top-k minimum ({top_k_min}) exceeds available chunks ({num_chunks}). "
                f"Your linked embedding benchmark only has {num_chunks} chunks. "
                f"Please set top-k minimum to {num_chunks} or less, or create a new embedding benchmark with more chunks."
            )
        
        # Cap top_k_max to number of chunks available
        effective_top_k_max = min(top_k_max, num_chunks)
        
        if effective_top_k_max < top_k_min:
            raise ValueError(
                f"Not enough chunks ({num_chunks}) for the specified top-k range ({top_k_min}-{top_k_max}). "
                f"Your embedding benchmark needs at least {top_k_min} chunks."
            )
        
        # Warn if we had to cap the range
        if effective_top_k_max < top_k_max:
            print(f"INFO: top_k_max automatically adjusted from {top_k_max} to {effective_top_k_max} (only {num_chunks} chunks available)")
        
        top_k_values = list(range(top_k_min, effective_top_k_max + 1, top_k_step))
        
        if len(top_k_values) == 0:
            raise ValueError(
                f"No valid top-k values to test. Range: {top_k_min}-{top_k_max}, Step: {top_k_step}, Available chunks: {num_chunks}"
            )
        
        print(f"DEBUG: Testing top_k values: {top_k_values} (from {num_chunks} total chunks)")
        
        # Run grid search
        results = []
        
        for top_k in top_k_values:
            for similarity_metric in similarity_metrics:
                result = self.run_single_config(
                    chunks=chunks,
                    chunk_embeddings=chunk_embeddings,
                    queries=queries,
                    top_k=top_k,  # Use top_k directly since we validated it
                    similarity_metric=similarity_metric
                )
                
                results.append(result)
        
        # Normalize metrics across all configurations
        all_metrics = [r['metrics'] for r in results]
        
        for result in results:
            normalized = normalize_metrics(result['metrics'], all_metrics)
            result['normalized_metrics'] = normalized
            result['quality_score'] = aggregate_retrieval_quality_score(normalized)
            # Add absolute quality score (pure quality, no latency)
            result['absolute_quality_score'] = compute_absolute_quality_score(result['metrics'])
            # Add performance score (quality + latency)
            result['performance_score'] = compute_performance_score(result['metrics'])
        
        # Debug: Show scoring for each config
        print(f"\n🏆 FINAL SCORES (Absolute Quality Score used for selection):")
        for result in sorted(results, key=lambda x: x['absolute_quality_score'], reverse=True):
            print(f"   k={result['config']['top_k']:2d}: Abs={result['absolute_quality_score']:.2f}, "
                  f"F1={result['metrics']['f1_at_k']:.3f}, "
                  f"Recall={result['metrics']['recall_at_k']:.3f}, "
                  f"Precision={result['metrics']['precision_at_k']:.3f}")
        
        return results
    
    def find_optimal_config(
        self,
        text: str,
        chunk_size: int,
        overlap: int,
        top_k_range: Tuple[int, int, int],
        similarity_metrics: List[str]
    ) -> Dict:
        """
        Find the optimal retrieval configuration.
        
        Args:
            text: Input document text
            chunk_size: Chunk size for splitting text
            overlap: Overlap between chunks
            top_k_range: (min, max, step) for top_k values
            similarity_metrics: List of similarity metrics to test
            
        Returns:
            Dictionary with best configuration and results
        """
        results = self.run_grid_search(
            text=text,
            chunk_size=chunk_size,
            overlap=overlap,
            top_k_range=top_k_range,
            similarity_metrics=similarity_metrics
        )
        
        if len(results) == 0:
            return {
                'best_config': None,
                'best_score': 0.0,
                'all_results': []
            }
        
        # Find configuration with highest ABSOLUTE quality score (for cross-run comparison)
        best_result = max(results, key=lambda x: x['absolute_quality_score'])
        
        result = {
            'best_config': best_result['config'],
            'best_score': best_result['quality_score'],
            'best_absolute_score': best_result['absolute_quality_score'],
            'best_performance_score': best_result['performance_score'],
            'best_metrics': best_result['metrics'],
            'best_normalized_metrics': best_result['normalized_metrics'],
            'all_results': results,
            'num_configurations': len(results)
        }
        
        # Clean up GPU memory after benchmark completion
        self.cleanup()
        
        return result

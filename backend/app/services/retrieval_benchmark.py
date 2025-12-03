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
from app.services.ragas_service import RagasService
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
        custom_test_questions: Optional[str] = None,
        api_url: Optional[str] = None,
        use_ragas: bool = True,
        ragas_model: str = "mistral",
        ragas_num_questions: int = 10
    ):
        """
        Initialize the retrieval benchmark runner.
        
        Args:
            retriever_model: Model name for embeddings (e.g., 'tfidf', 'all-MiniLM-L6-v2')
            use_local_retriever: Whether to load retriever model from local storage
            vector_store_backend: 'faiss' or 'sklearn'
            custom_test_questions: Optional JSON string with custom test questions
        """
        self.retriever_model = retriever_model
        self.use_local_retriever = use_local_retriever
        self.vector_store_backend = vector_store_backend
        self.vectorizer = None
        self.document_embeddings = None
        self.custom_test_questions = custom_test_questions
        self.model_manager = ModelManager()
        self.api_url = api_url
        self.use_ragas = use_ragas
        self.ragas_model = ragas_model
        self.ragas_num_questions = ragas_num_questions
        self.ragas_service = None
        
        # Initialize sentence transformer for queries (if not using Ollama API)
        self.sentence_transformer_model = None
        if not (use_local_retriever and api_url) and retriever_model != "tfidf":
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
    
    def parse_custom_test_questions(self, chunks: List[str], chunk_embeddings: Optional[np.ndarray] = None) -> List[Tuple[str, List[int], Dict[int, float], str]]:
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
            List of (query_text, relevant_doc_ids, relevance_scores, ground_truth)
        """
        if not self.custom_test_questions:
            return []
        
        print(f"DEBUG: Parsing custom test questions")
        print(f"DEBUG: chunk_embeddings shape: {chunk_embeddings.shape if chunk_embeddings is not None else 'None'}")
        print(f"DEBUG: Number of chunks: {len(chunks)}")
        
        try:
            questions_data = json.loads(self.custom_test_questions)
            
            if not isinstance(questions_data, list):
                raise ValueError("Test questions must be a JSON array")
            
            print(f"DEBUG: Loaded {len(questions_data)} questions")
            
            parsed_questions = []
            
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
                        parsed_questions.append((question, relevant_doc_ids, relevance_scores, ground_truth))
            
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
        elif self.retriever_model == "tfidf":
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
            # Use sentence transformer model
            # Load model if not already loaded
            if self.sentence_transformer_model is None:
                print(f"DEBUG: Loading sentence transformer model for embeddings: {self.retriever_model}")
                use_local = self.use_local_retriever and not self.api_url
                self.sentence_transformer_model = self.model_manager.load_model(
                    model_name=self.retriever_model,
                    use_local=use_local
                )
                print(f"✓ Loaded model: {self.retriever_model}")
            
            # Generate embeddings
            embeddings = self.sentence_transformer_model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            
            return embeddings
    
    def create_synthetic_queries(
        self, 
        chunks: List[str], 
        num_queries: int = 10
    ) -> List[Tuple[str, List[int], Dict[int, float], str]]:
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
            List of (query, relevant_doc_ids, relevance_scores, ground_truth)
            Note: ground_truth is empty string for synthetic queries (no RAGAS metrics)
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
            
            queries.append((query_text, relevant_doc_ids, relevance_scores, ""))  # Empty ground_truth for synthetic
        
        return queries
    
    def _remap_queries_to_chunks(
        self,
        shared_queries: List[Tuple[str, List[int], Dict[int, float], str]],
        current_chunks: List[str],
        current_chunk_embeddings: np.ndarray
    ) -> List[Tuple[str, List[int], Dict[int, float], str]]:
        """
        Remap pre-generated queries to the current chunking configuration.
        
        The queries (questions and ground truth) remain the same, but we find
        which chunks in the current configuration are most relevant to each query.
        We use the question text to find semantically similar chunks.
        
        Args:
            shared_queries: Pre-generated queries from first chunking config
            current_chunks: Current chunking configuration's chunks
            current_chunk_embeddings: Embeddings for current chunks
            
        Returns:
            Remapped queries with relevant_doc_ids updated for current chunks
        """
        remapped_queries = []
        
        for query_text, _, _, ground_truth in shared_queries:
            # Use question text to find relevant chunks in current configuration
            # Generate embedding for question
            if self.use_local_retriever and self.api_url:
                query_embedding = self.get_embeddings_via_api([query_text])[0]
            elif self.sentence_transformer_model is not None:
                query_embedding = self.sentence_transformer_model.encode([query_text])[0]
            else:
                query_embedding = self.generate_embeddings([query_text])[0]
            
            # Find most similar chunks
            similarities = cosine_similarity(
                query_embedding.reshape(1, -1),
                current_chunk_embeddings
            )[0]
            
            # Get top-k most similar chunks as relevant (k = min(5, num_chunks))
            # Use a reasonable threshold to find relevant chunks
            k = min(5, len(current_chunks))
            top_indices = np.argsort(similarities)[::-1][:k]
            
            relevant_doc_ids = []
            relevance_scores = {}
            for idx in top_indices:
                if similarities[idx] > 0.3:  # Only include if similarity > threshold
                    relevant_doc_ids.append(int(idx))
                    relevance_scores[int(idx)] = float(similarities[idx])
            
            # Always include at least the top chunk (even if similarity is low)
            if not relevant_doc_ids and len(top_indices) > 0:
                top_idx = int(top_indices[0])
                relevant_doc_ids = [top_idx]
                relevance_scores = {top_idx: float(similarities[top_idx])}
            
            remapped_queries.append((query_text, relevant_doc_ids, relevance_scores, ground_truth))
        
        return remapped_queries
    
    def run_single_config(
        self,
        chunks: List[str],
        chunk_embeddings: np.ndarray,
        queries: List[Tuple[str, List[int], Dict[int, float], str]],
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
        
        # Initialize RAGAS metrics computer if we have ground truth
        from app.services.llm_metrics import LLMMetricsComputer
        ragas_metrics_computer = None
        has_ground_truth = any(len(q) > 3 and q[3] for q in queries)  # Check if any query has ground_truth
        if has_ground_truth:
            ragas_metrics_computer = LLMMetricsComputer(
                ollama_model=self.ragas_model if hasattr(self, 'ragas_model') else "mistral",
                ollama_base_url=self.api_url or "http://localhost:11434",
                ollama_embedding_model="nomic-embed-text"
            )
        
        # Collect data for batched RAGAS evaluation
        ragas_questions = []
        ragas_contexts = []
        ragas_ground_truths = []
        ragas_query_indices = []  # Track which query index each RAGAS entry corresponds to
        
        for query_idx, query_tuple in enumerate(queries):
            # Handle both old format (3 elements) and new format (4 elements with ground_truth)
            if len(query_tuple) == 4:
                query_text, relevant_docs, relevance_scores, ground_truth = query_tuple
            else:
                # Old format - no ground_truth
                query_text, relevant_docs, relevance_scores = query_tuple
                ground_truth = ""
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
            
            # Get retrieved chunks as text
            retrieved_chunks_text = [chunks[doc_id] for doc_id in retrieved_docs]
            
            # Compute standard IR metrics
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
            
            # Collect data for batched RAGAS evaluation (if we have ground_truth)
            if ground_truth and ragas_metrics_computer:
                contexts_list = retrieved_chunks_text if retrieved_chunks_text else [""]
                ragas_questions.append(query_text)
                ragas_contexts.append(contexts_list)
                ragas_ground_truths.append(ground_truth)
                ragas_query_indices.append(query_idx)
            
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
                    'answer': ground_truth,  # The ground truth answer text
                    'relevant_chunk_ids': [int(x) for x in relevant_docs],
                    'total_relevant': len(relevant_docs)
                }
            })
        
        # Batch RAGAS evaluation for all queries at once (much more efficient)
        if ragas_questions and ragas_metrics_computer:
            try:
                from ragas import evaluate
                from ragas.metrics import context_precision, context_recall
                from datasets import Dataset
                
                # Prepare batched data for RAGAS
                data_dict = {
                    "question": ragas_questions,
                    "contexts": ragas_contexts,
                    "ground_truth": ragas_ground_truths
                }
                
                dataset = Dataset.from_dict(data_dict)
                
                # Only compute retrieval metrics
                eval_kwargs = {"metrics": [context_precision, context_recall]}
                if ragas_metrics_computer.ragas_llm:
                    eval_kwargs["llm"] = ragas_metrics_computer.ragas_llm
                if ragas_metrics_computer.ragas_embeddings:
                    eval_kwargs["embeddings"] = ragas_metrics_computer.ragas_embeddings
                
                # Add RunConfig with timeout (matches tutorial notebook approach)
                # Use max_workers=1 to avoid parallel execution issues with Ollama models
                # Parallel workers can cause parsing errors when LLM doesn't produce consistent structured output
                from ragas.run_config import RunConfig
                run_config = RunConfig(
                    timeout=600,  # 10 minutes per operation (default is 180 seconds)
                    max_retries=3,
                    max_wait=30,
                    max_workers=1  # Use single worker to avoid parallel parsing errors with Ollama
                )
                eval_kwargs["run_config"] = run_config
                
                print(f"Evaluating {len(ragas_questions)} queries with RAGAS (batched, single worker for stability)...")
                result = evaluate(dataset, **eval_kwargs)
                
                # Extract scores for each query and add to corresponding metrics
                # RAGAS returns EvaluationResult which can be accessed as dict or converted to pandas
                try:
                    # Print detailed RAGAS evaluation results
                    print("\n" + "=" * 80)
                    print("📊 RAGAS EVALUATION RESULTS (Per Query):")
                    print("=" * 80)
                    
                    # Try to get per-query scores from DataFrame (if available)
                    if hasattr(result, 'to_pandas'):
                        df = result.to_pandas()
                        # Extract per-query scores
                        for i, query_idx in enumerate(ragas_query_indices):
                            if i < len(df):
                                precision_val = None
                                recall_val = None
                                
                                if 'context_precision' in df.columns:
                                    precision_val = df.iloc[i]['context_precision']
                                    if precision_val is not None and not np.isnan(precision_val):
                                        all_metrics[query_idx]['context_precision'] = float(precision_val)
                                        # Also add to detailed_results for this query
                                        if query_idx < len(detailed_results):
                                            if 'ragas_metrics' not in detailed_results[query_idx]:
                                                detailed_results[query_idx]['ragas_metrics'] = {}
                                            detailed_results[query_idx]['ragas_metrics']['context_precision'] = float(precision_val)
                                
                                if 'context_recall' in df.columns:
                                    recall_val = df.iloc[i]['context_recall']
                                    if recall_val is not None and not np.isnan(recall_val):
                                        all_metrics[query_idx]['context_recall'] = float(recall_val)
                                        # Also add to detailed_results for this query
                                        if query_idx < len(detailed_results):
                                            if 'ragas_metrics' not in detailed_results[query_idx]:
                                                detailed_results[query_idx]['ragas_metrics'] = {}
                                            detailed_results[query_idx]['ragas_metrics']['context_recall'] = float(recall_val)
                                
                                # Print per-query results
                                query_text = ragas_questions[i] if i < len(ragas_questions) else f"Query {i+1}"
                                print(f"\n[Query {i+1}/{len(ragas_query_indices)}]")
                                print(f"  ❓ Question: {query_text[:150]}{'...' if len(query_text) > 150 else ''}")
                                if precision_val is not None and not np.isnan(precision_val):
                                    print(f"  📍 Context Precision: {precision_val:.3f}")
                                else:
                                    print(f"  📍 Context Precision: N/A (evaluation failed)")
                                if recall_val is not None and not np.isnan(recall_val):
                                    print(f"  📍 Context Recall: {recall_val:.3f}")
                                else:
                                    print(f"  📍 Context Recall: N/A (evaluation failed)")
                    else:
                        # Fallback: Try to access as dict/array (for average scores or array format)
                        precision_scores = result.get('context_precision') if hasattr(result, 'get') else result['context_precision']
                        recall_scores = result.get('context_recall') if hasattr(result, 'get') else result['context_recall']
                        
                        # Check if it's an array (per-query) or scalar (average)
                        if isinstance(precision_scores, (list, np.ndarray)):
                            # Per-query scores
                            for i, query_idx in enumerate(ragas_query_indices):
                                precision_val = None
                                recall_val = None
                                
                                if i < len(precision_scores):
                                    if precision_scores[i] is not None:
                                        precision_val = float(precision_scores[i])
                                        all_metrics[query_idx]['context_precision'] = precision_val
                                        # Also add to detailed_results for this query
                                        if query_idx < len(detailed_results):
                                            if 'ragas_metrics' not in detailed_results[query_idx]:
                                                detailed_results[query_idx]['ragas_metrics'] = {}
                                            detailed_results[query_idx]['ragas_metrics']['context_precision'] = precision_val
                                if i < len(recall_scores):
                                    if recall_scores[i] is not None:
                                        recall_val = float(recall_scores[i])
                                        all_metrics[query_idx]['context_recall'] = recall_val
                                        # Also add to detailed_results for this query
                                        if query_idx < len(detailed_results):
                                            if 'ragas_metrics' not in detailed_results[query_idx]:
                                                detailed_results[query_idx]['ragas_metrics'] = {}
                                            detailed_results[query_idx]['ragas_metrics']['context_recall'] = recall_val
                                
                                # Print per-query results
                                query_text = ragas_questions[i] if i < len(ragas_questions) else f"Query {i+1}"
                                print(f"\n[Query {i+1}/{len(ragas_query_indices)}]")
                                print(f"  ❓ Question: {query_text[:150]}{'...' if len(query_text) > 150 else ''}")
                                if precision_val is not None:
                                    print(f"  📍 Context Precision: {precision_val:.3f}")
                                else:
                                    print(f"  📍 Context Precision: N/A (evaluation failed)")
                                if recall_val is not None:
                                    print(f"  📍 Context Recall: {recall_val:.3f}")
                                else:
                                    print(f"  📍 Context Recall: N/A (evaluation failed)")
                        else:
                            # Average scores - apply to all queries
                            precision_val = float(precision_scores) if precision_scores is not None else None
                            recall_val = float(recall_scores) if recall_scores is not None else None
                            
                            if precision_val is not None:
                                for query_idx in ragas_query_indices:
                                    all_metrics[query_idx]['context_precision'] = precision_val
                            if recall_val is not None:
                                for query_idx in ragas_query_indices:
                                    all_metrics[query_idx]['context_recall'] = recall_val
                            
                            # Print average scores (since we don't have per-query)
                            print(f"\n[Average Scores]")
                            if precision_val is not None:
                                print(f"  📍 Context Precision (avg): {precision_val:.3f}")
                            else:
                                print(f"  📍 Context Precision: N/A")
                            if recall_val is not None:
                                print(f"  📍 Context Recall (avg): {recall_val:.3f}")
                            else:
                                print(f"  📍 Context Recall: N/A")
                    
                    print("\n" + "=" * 80 + "\n")
                        
                except (KeyError, TypeError, AttributeError, IndexError) as e:
                    print(f"WARNING: Failed to extract RAGAS scores from batched result: {e}")
                    import traceback
                    traceback.print_exc()
                        
            except Exception as e:
                error_msg = str(e)
                # RAGAS is resilient - parsing errors are warnings, not fatal
                # Check if it's a parsing error (common with Ollama models)
                is_parsing_error = (
                    "fix_output_format" in error_msg or 
                    "OutputParserException" in error_msg or 
                    "RagasOutputParserException" in error_msg or 
                    "failed to parse" in error_msg.lower() or
                    "StringIO" in error_msg or
                    "validation error" in error_msg.lower() or
                    "Field required" in error_msg or
                    "Pydantic" in error_msg or
                    "Exception raised in Job" in error_msg or
                    "Job[" in error_msg
                )
                
                if is_parsing_error:
                    # These are non-fatal - RAGAS may still return partial results
                    print(f"\n{'='*80}")
                    print(f"WARNING: RAGAS encountered parsing errors (common with some Ollama models).")
                    print(f"{'='*80}")
                    print(f"   Error type: LLM structured output parsing failure")
                    print(f"   Error details: {error_msg[:300]}...")
                    print(f"   Impact: Some queries may not have RAGAS metrics, but benchmark will continue.")
                    print(f"   Tip: Try using 'llama3.2' or 'llama3.1' model for better structured output support.")
                    print(f"        Current model: {self.ragas_model}")
                    print(f"{'='*80}\n")
                    # Don't treat this as a fatal error - RAGAS may still work partially
                    # Continue without RAGAS metrics for this run
                else:
                    print(f"WARNING: Failed to compute batched RAGAS retrieval metrics: {e}")
                    import traceback
                    traceback.print_exc()
        
        # Average metrics across all queries
        # Collect all unique keys from all metrics (not all queries may have all metrics)
        all_keys = set()
        for m in all_metrics:
            all_keys.update(m.keys())
        
        avg_metrics = {}
        for key in all_keys:
            # Only average over queries that have this metric
            values = [m[key] for m in all_metrics if key in m]
            if values:  # Only compute average if we have at least one value
                avg_metrics[key] = float(np.mean(values))
        
        # Debug output for k selection
        print(f"\n📊 Config: top_k={top_k}, metric={similarity_metric}")
        if 'context_precision' in avg_metrics:
            print(f"   Context Precision (RAGAS)={avg_metrics.get('context_precision', 0):.3f}, Context Recall (RAGAS)={avg_metrics.get('context_recall', 0):.3f}")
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
        chunk_size_range: Optional[Tuple[int, int, int]] = None,
        overlap_pct_range: Optional[Tuple[int, int, int]] = None,
        top_k_range: Tuple[int, int, int] = (5, 20, 5),
        similarity_metrics: List[str] = ["cosine"],
        store_best_embeddings: bool = False,
        chroma_collection_name: Optional[str] = None
    ) -> List[Dict]:
        """
        Run grid search over retrieval configurations including chunking parameters.
        
        Tests different combinations of:
        - chunk_size and overlap (if ranges provided)
        - top_k values
        - similarity metrics
        
        Args:
            text: Input document text (required if not using linked embeddings)
            chunk_size_range: Optional (min, max, step) for chunk_size values. If None, uses single default.
            overlap_pct_range: Optional (min, max, step) for overlap percentage (0-100). If None, uses single default.
            top_k_range: (min, max, step) for top_k values
            similarity_metrics: List of similarity metrics to test
            store_best_embeddings: Whether to store best embeddings in ChromaDB
            chroma_collection_name: ChromaDB collection name for storage
            
        Returns:
            List of results for each configuration
        """
        # Text is required for retrieval benchmarks
        if not text:
            raise ValueError("'text' parameter is required for retrieval benchmarks")
        
        # Generate chunk_size and overlap values to test
        if chunk_size_range is None:
            chunk_sizes = [512]  # Default single value
        else:
            chunk_size_min, chunk_size_max, chunk_size_step = chunk_size_range
            chunk_sizes = list(range(chunk_size_min, chunk_size_max + 1, chunk_size_step))
        
        if overlap_pct_range is None:
            overlap_pcts = [10]  # Default 10% overlap
        else:
            overlap_pct_min, overlap_pct_max, overlap_pct_step = overlap_pct_range
            overlap_pcts = list(range(overlap_pct_min, overlap_pct_max + 1, overlap_pct_step))
        
        # Generate top_k values
        top_k_min, top_k_max, top_k_step = top_k_range
        top_k_values = list(range(top_k_min, top_k_max + 1, top_k_step))
        
        print(f"DEBUG: Testing configurations:")
        print(f"  Chunk sizes: {chunk_sizes}")
        print(f"  Overlap %: {overlap_pcts}")
        print(f"  Top-k values: {top_k_values}")
        print(f"  Similarity metrics: {similarity_metrics}")
        
        # Generate QA pairs ONCE before grid search (reuse for all configurations)
        # This is more efficient and avoids issues with multiple RAGAS calls
        shared_queries = None
        if not self.custom_test_questions and self.use_ragas:
            try:
                # Use first chunking configuration to generate QA pairs
                first_chunk_size = chunk_sizes[0] if chunk_sizes else 512
                first_overlap_pct = overlap_pcts[0] if overlap_pcts else 10
                first_overlap = int(first_chunk_size * (first_overlap_pct / 100.0))
                
                # Chunk text once for QA generation
                temp_chunks = self.chunk_text(text, first_chunk_size, first_overlap)
                
                if len(temp_chunks) > 0:
                    print(f"\n{'='*80}")
                    print(f"Generating QA pairs ONCE (will be reused for all configurations)...")
                    print(f"Using chunk_size={first_chunk_size}, overlap={first_overlap} for QA generation")
                    print(f"{'='*80}\n")
                    
                    if self.ragas_service is None:
                        self.ragas_service = RagasService(
                            ollama_model=self.ragas_model,
                            ollama_embedding_model="nomic-embed-text",
                            ollama_base_url=self.api_url or "http://localhost:11434"
                        )
                    
                    shared_queries = self.ragas_service.generate_qa_pairs_from_chunks(
                        chunks=temp_chunks,
                        num_questions=self.ragas_num_questions
                    )
                    print(f"✓ Generated {len(shared_queries)} QA pairs using RAGAS (will be reused)\n")
                    
                    # Print detailed QA pairs
                    print("=" * 80)
                    print("📝 GENERATED Q/A PAIRS (RAGAS):")
                    print("=" * 80)
                    for i, (query_text, relevant_docs, relevance_scores, ground_truth) in enumerate(shared_queries, 1):
                        print(f"\n[Q/A Pair {i}/{len(shared_queries)}]")
                        print(f"  ❓ Question: {query_text[:200]}{'...' if len(query_text) > 200 else ''}")
                        if ground_truth:
                            print(f"  ✅ Ground Truth: {ground_truth[:200]}{'...' if len(ground_truth) > 200 else ''}")
                        print(f"  📊 Relevant chunks: {len(relevant_docs)} chunks")
                        if relevant_docs:
                            print(f"     Chunk IDs: {sorted(relevant_docs)[:10]}{'...' if len(relevant_docs) > 10 else ''}")
                    print("\n" + "=" * 80 + "\n")
                else:
                    print(f"WARNING: No chunks generated for QA pair generation. Will use synthetic queries.")
            except Exception as e:
                print(f"WARNING: RAGAS generation failed: {e}. Will use synthetic queries for all configurations.")
                import traceback
                traceback.print_exc()
        
        # Run grid search
        results = []
        
        for chunk_size in chunk_sizes:
            for overlap_pct in overlap_pcts:
                # Calculate absolute overlap from percentage
                overlap = int(chunk_size * (overlap_pct / 100.0))
                
                # Skip invalid configurations
                if overlap >= chunk_size:
                    continue
                
                # Chunk the text
                chunks = self.chunk_text(text, chunk_size, overlap)
                
                if len(chunks) == 0:
                    print(f"WARNING: No chunks generated for chunk_size={chunk_size}, overlap={overlap} ({overlap_pct}%)")
                    continue
                
                # Generate embeddings for this chunking configuration
                chunk_embeddings = self.generate_embeddings(chunks)
                
                if len(chunk_embeddings) == 0:
                    print(f"WARNING: No embeddings generated for chunk_size={chunk_size}, overlap={overlap}")
                    continue
                
                # Use custom test questions if provided, otherwise use pre-generated RAGAS queries or create synthetic queries
                if self.custom_test_questions:
                    try:
                        queries = self.parse_custom_test_questions(chunks, chunk_embeddings)
                        if len(queries) == 0:
                            print(f"WARNING: No valid test questions for chunk_size={chunk_size}, overlap={overlap}")
                            continue
                    except Exception as e:
                        print(f"WARNING: Failed to parse test questions for chunk_size={chunk_size}: {e}")
                        continue
                elif shared_queries is not None:
                    # Reuse pre-generated RAGAS queries for all configurations
                    # Note: The relevant_doc_ids in shared_queries are from the first chunking config,
                    # but we'll remap them based on semantic similarity for this configuration
                    queries = self._remap_queries_to_chunks(shared_queries, chunks, chunk_embeddings)
                else:
                    # Create synthetic queries (fallback)
                    queries = self.create_synthetic_queries(chunks, num_queries=10)
                
                if len(queries) == 0:
                    print(f"WARNING: No queries generated for chunk_size={chunk_size}, overlap={overlap}")
                    continue
                
                # Validate top_k range against number of chunks
                num_chunks = len(chunks)
                effective_top_k_max = min(top_k_max, num_chunks)
                effective_top_k_values = [k for k in top_k_values if k <= num_chunks]
                
                if len(effective_top_k_values) == 0:
                    print(f"WARNING: No valid top_k values for chunk_size={chunk_size} (only {num_chunks} chunks)")
                    continue
                
                # Test each top_k and similarity_metric combination
                for top_k in effective_top_k_values:
                    for similarity_metric in similarity_metrics:
                        result = self.run_single_config(
                            chunks=chunks,
                            chunk_embeddings=chunk_embeddings,
                            queries=queries,
                            top_k=top_k,
                            similarity_metric=similarity_metric
                        )
                        
                        # Add chunking config to result
                        result['config']['chunk_size'] = chunk_size
                        result['config']['overlap'] = overlap
                        result['config']['overlap_pct'] = overlap_pct
                        result['config']['num_chunks'] = num_chunks
                        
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
        
        # Debug: Show scoring for top configs
        print(f"\n🏆 TOP 10 CONFIGURATIONS (Absolute Quality Score):")
        sorted_results = sorted(results, key=lambda x: x['absolute_quality_score'], reverse=True)
        for i, result in enumerate(sorted_results[:10], 1):
            config = result['config']
            metrics = result['metrics']
            
            # Use RAGAS metrics if available, otherwise use ranking metrics
            precision_str = f"Precision={metrics.get('context_precision', 0):.3f}" if 'context_precision' in metrics else ""
            recall_str = f"Recall={metrics.get('context_recall', 0):.3f}" if 'context_recall' in metrics else ""
            mrr_str = f"MRR={metrics.get('mrr', 0):.3f}" if 'mrr' in metrics else ""
            
            # Build metric string
            metric_parts = []
            if precision_str:
                metric_parts.append(precision_str)
            if recall_str:
                metric_parts.append(recall_str)
            if mrr_str and not precision_str:  # Only show MRR if RAGAS metrics not available
                metric_parts.append(mrr_str)
            
            metric_display = ", ".join(metric_parts) if metric_parts else "N/A"
            
            print(f"   {i}. chunk={config.get('chunk_size', 'N/A')}, "
                  f"overlap={config.get('overlap_pct', 'N/A')}%, "
                  f"k={config.get('top_k', 'N/A')}, "
                  f"metric={config.get('similarity_metric', 'N/A')}: "
                  f"Abs={result['absolute_quality_score']:.2f}, "
                  f"{metric_display}")
        
        return results
    
    def find_optimal_config(
        self,
        text: str,
        chunk_size_range: Optional[Tuple[int, int, int]] = None,
        overlap_pct_range: Optional[Tuple[int, int, int]] = None,
        top_k_range: Tuple[int, int, int] = (5, 20, 5),
        similarity_metrics: List[str] = ["cosine"],
        store_best_embeddings: bool = False,
        chroma_collection_name: Optional[str] = None
    ) -> Dict:
        """
        Find the optimal retrieval configuration including chunking parameters.
        
        Args:
            text: Input document text (required if not using linked embeddings)
            chunk_size_range: Optional (min, max, step) for chunk_size values
            overlap_pct_range: Optional (min, max, step) for overlap percentage (0-100)
            top_k_range: (min, max, step) for top_k values
            similarity_metrics: List of similarity metrics to test
            store_best_embeddings: Whether to store best embeddings in ChromaDB
            chroma_collection_name: ChromaDB collection name for storage
            
        Returns:
            Dictionary with best configuration and results
        """
        results = self.run_grid_search(
            text=text,
            chunk_size_range=chunk_size_range,
            overlap_pct_range=overlap_pct_range,
            top_k_range=top_k_range,
            similarity_metrics=similarity_metrics,
            store_best_embeddings=store_best_embeddings,
            chroma_collection_name=chroma_collection_name
        )
        
        if len(results) == 0:
            return {
                'best_config': None,
                'best_score': 0.0,
                'best_absolute_score': 0.0,
                'best_performance_score': 0.0,
                'best_metrics': {},
                'all_results': [],
                'num_configurations': 0,
                'embeddings_stored': False
            }
        
        # Find configuration with highest ABSOLUTE quality score (for cross-run comparison)
        best_result = max(results, key=lambda x: x['absolute_quality_score'])
        
        # Store best embeddings if requested
        embeddings_stored = False
        if store_best_embeddings and chroma_collection_name:
            try:
                # Get the chunks and embeddings for the best configuration
                best_chunk_size = best_result['config'].get('chunk_size')
                best_overlap_pct = best_result['config'].get('overlap_pct', 10)
                best_overlap = int(best_chunk_size * (best_overlap_pct / 100.0)) if best_chunk_size else 0
                
                if best_chunk_size and text:
                    # Re-generate chunks and embeddings for best config
                    chunks = self.chunk_text(text, best_chunk_size, best_overlap)
                    chunk_embeddings = self.generate_embeddings(chunks)
                    
                    # Store in ChromaDB
                    from app.services.chroma_service import get_chroma_service
                    chroma_service = get_chroma_service()
                    chroma_service.store_embeddings(
                        collection_name=chroma_collection_name,
                        embeddings=chunk_embeddings,
                        chunks=chunks,
                        metadata_list=[{"chunk_index": i} for i in range(len(chunks))]
                    )
                    embeddings_stored = True
                    print(f"✓ Stored best embeddings in ChromaDB collection: {chroma_collection_name}")
            except Exception as e:
                print(f"WARNING: Failed to store best embeddings: {e}")
        
        result = {
            'best_config': best_result['config'],
            'best_score': best_result['quality_score'],
            'best_absolute_score': best_result['absolute_quality_score'],
            'best_performance_score': best_result['performance_score'],
            'best_metrics': best_result['metrics'],
            'best_normalized_metrics': best_result['normalized_metrics'],
            'all_results': results,
            'num_configurations': len(results),
            'embeddings_stored': embeddings_stored
        }
        
        # Clean up GPU memory after benchmark completion
        self.cleanup()
        
        return result

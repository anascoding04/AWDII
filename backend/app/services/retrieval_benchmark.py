"""
Retrieval Benchmark Runner

Runs retrieval benchmarks with different configurations.
Tests top_k, similarity metrics, and retriever models to find optimal settings.
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import faiss

from app.services.retrieval_metrics import (
    compute_all_retrieval_metrics,
    normalize_metrics,
    aggregate_retrieval_quality_score
)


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
        vector_store_backend: str = "faiss",
        reranker_model: Optional[str] = None
    ):
        """
        Initialize the retrieval benchmark runner.
        
        Args:
            retriever_model: Model name for embeddings (currently only 'tfidf' supported)
            vector_store_backend: 'faiss' or 'sklearn'
            reranker_model: Optional reranker model name (not yet implemented)
        """
        self.retriever_model = retriever_model
        self.vector_store_backend = vector_store_backend
        self.reranker_model = reranker_model
        self.vectorizer = None
        self.document_embeddings = None
    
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
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for text chunks.
        
        Args:
            texts: List of text chunks
            
        Returns:
            Array of embeddings (n_chunks, embedding_dim)
        """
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
        
        for query_text, relevant_docs, relevance_scores in queries:
            # Generate query embedding
            query_embedding = self.generate_embeddings([query_text])[0]
            
            # Retrieve documents
            retrieved_docs, similarities, latency_ms = vector_store.search(
                query_embedding, 
                top_k
            )
            
            # Get embeddings for retrieved docs
            retrieved_embeddings = chunk_embeddings[retrieved_docs[:len(retrieved_docs)]]
            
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
        
        # Average metrics across all queries
        avg_metrics = {}
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics]
            avg_metrics[key] = float(np.mean(values))
        
        return {
            'config': {
                'top_k': top_k,
                'similarity_metric': similarity_metric,
                'retriever_model': self.retriever_model,
                'vector_store_backend': self.vector_store_backend
            },
            'metrics': avg_metrics
        }
    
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
            text: Input document text
            chunk_size: Chunk size for splitting text
            overlap: Overlap between chunks
            top_k_range: (min, max, step) for top_k values
            similarity_metrics: List of similarity metrics to test
            
        Returns:
            List of results for each configuration
        """
        # Chunk the text
        chunks = self.chunk_text(text, chunk_size, overlap)
        
        if len(chunks) == 0:
            return []
        
        # Generate embeddings once
        chunk_embeddings = self.generate_embeddings(chunks)
        
        # Create synthetic queries
        queries = self.create_synthetic_queries(chunks, num_queries=10)
        
        if len(queries) == 0:
            return []
        
        # Generate top_k values
        top_k_min, top_k_max, top_k_step = top_k_range
        top_k_values = list(range(top_k_min, top_k_max + 1, top_k_step))
        
        # Run grid search
        results = []
        
        for top_k in top_k_values:
            # Ensure top_k doesn't exceed number of chunks
            actual_top_k = min(top_k, len(chunks))
            
            for similarity_metric in similarity_metrics:
                result = self.run_single_config(
                    chunks=chunks,
                    chunk_embeddings=chunk_embeddings,
                    queries=queries,
                    top_k=actual_top_k,
                    similarity_metric=similarity_metric
                )
                
                results.append(result)
        
        # Normalize metrics across all configurations
        all_metrics = [r['metrics'] for r in results]
        
        for result in results:
            normalized = normalize_metrics(result['metrics'], all_metrics)
            result['normalized_metrics'] = normalized
            result['quality_score'] = aggregate_retrieval_quality_score(normalized)
        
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
        
        # Find configuration with highest quality score
        best_result = max(results, key=lambda x: x['quality_score'])
        
        return {
            'best_config': best_result['config'],
            'best_score': best_result['quality_score'],
            'best_metrics': best_result['metrics'],
            'best_normalized_metrics': best_result['normalized_metrics'],
            'all_results': results,
            'num_configurations': len(results)
        }

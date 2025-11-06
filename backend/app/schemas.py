"""
Pydantic schemas for request/response validation.
Defines data transfer objects for API endpoints.
"""
from datetime import datetime
from typing import Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict


# User schemas
class UserCreate(BaseModel):
    """Schema for user registration."""
    username: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6)


class UserRead(BaseModel):
    """Schema for user data responses."""
    id: int
    username: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# Authentication schemas
class TokenResponse(BaseModel):
    """Schema for JWT token response."""
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    """Schema for login request."""
    username: str
    password: str


# Benchmark schemas
class BenchmarkCreate(BaseModel):
    """Schema for creating a new benchmark."""
    model_config = ConfigDict(protected_namespaces=())
    
    name: str = Field(..., min_length=1, max_length=255)
    benchmark_type: Literal["embedding", "retrieval", "llm"] = Field(..., description="Type of benchmark")
    chunk_size_min: Optional[int] = Field(None, ge=50, le=5000, description="Minimum chunk size for grid search")
    chunk_size_max: Optional[int] = Field(None, ge=50, le=5000, description="Maximum chunk size for grid search")
    chunk_size_step: Optional[int] = Field(128, ge=1, le=1000, description="Step size for chunk size iteration")
    overlap_pct_min: Optional[int] = Field(None, ge=0, le=100, description="Minimum overlap percentage")
    overlap_pct_max: Optional[int] = Field(None, ge=0, le=100, description="Maximum overlap percentage")
    overlap_pct_step: Optional[int] = Field(10, ge=1, le=50, description="Step size for overlap percentage")
    model_name: Optional[str] = Field(None, max_length=500, description="Embedding model name or path")
    normalize_embeddings: Optional[bool] = Field(True, description="L2 normalize embedding vectors")
    enable_deduplication: Optional[bool] = Field(False, description="Remove duplicate/similar chunks")
    dedup_strategy: Optional[Literal["exact", "fuzzy", "embedding"]] = Field("exact", description="Deduplication strategy")
    dedup_threshold: Optional[float] = Field(0.95, ge=0.0, le=1.0, description="Similarity threshold for deduplication")
    
    # Retrieval configuration fields
    top_k_min: Optional[int] = Field(None, ge=1, le=100, description="Minimum number of documents to retrieve")
    top_k_max: Optional[int] = Field(None, ge=1, le=100, description="Maximum number of documents to retrieve")
    top_k_step: Optional[int] = Field(5, ge=1, le=20, description="Step size for top_k iteration")
    similarity_metric: Optional[Literal["cosine", "dot", "euclidean"]] = Field("cosine", description="Similarity metric for retrieval")
    retriever_model: Optional[str] = Field(None, max_length=500, description="Model name for retrieval embeddings")
    vector_store_backend: Optional[str] = Field("faiss", max_length=100, description="Vector store backend (faiss, chromadb, pinecone)")
    reranker_model: Optional[str] = Field(None, max_length=500, description="Optional reranker model name")


class BenchmarkUpdate(BaseModel):
    """Schema for updating benchmark configuration."""
    model_config = ConfigDict(protected_namespaces=())
    
    chunk_size_min: Optional[int] = Field(None, ge=50, le=5000)
    chunk_size_max: Optional[int] = Field(None, ge=50, le=5000)
    chunk_size_step: Optional[int] = Field(None, ge=1, le=1000)
    overlap_pct_min: Optional[int] = Field(None, ge=0, le=100)
    overlap_pct_max: Optional[int] = Field(None, ge=0, le=100)
    overlap_pct_step: Optional[int] = Field(None, ge=1, le=50)
    model_name: Optional[str] = Field(None, max_length=500)
    normalize_embeddings: Optional[bool] = None
    enable_deduplication: Optional[bool] = None
    dedup_strategy: Optional[Literal["exact", "fuzzy", "embedding"]] = None
    dedup_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    
    # Retrieval configuration fields
    top_k_min: Optional[int] = Field(None, ge=1, le=100)
    top_k_max: Optional[int] = Field(None, ge=1, le=100)
    top_k_step: Optional[int] = Field(None, ge=1, le=20)
    similarity_metric: Optional[Literal["cosine", "dot", "euclidean"]] = None
    retriever_model: Optional[str] = Field(None, max_length=500)
    vector_store_backend: Optional[str] = Field(None, max_length=100)
    reranker_model: Optional[str] = Field(None, max_length=500)


class BenchmarkRead(BaseModel):
    """Schema for benchmark data responses."""
    id: int
    name: str
    benchmark_type: str
    owner_id: int
    created_at: datetime
    chunk_size_min: Optional[int] = None
    chunk_size_max: Optional[int] = None
    chunk_size_step: Optional[int] = None
    overlap_pct_min: Optional[int] = None
    overlap_pct_max: Optional[int] = None
    overlap_pct_step: Optional[int] = None
    model_name: Optional[str] = None
    normalize_embeddings: Optional[bool] = None
    enable_deduplication: Optional[bool] = None
    dedup_strategy: Optional[str] = None
    dedup_threshold: Optional[float] = None
    
    # Retrieval configuration fields
    top_k_min: Optional[int] = None
    top_k_max: Optional[int] = None
    top_k_step: Optional[int] = None
    similarity_metric: Optional[str] = None
    retriever_model: Optional[str] = None
    vector_store_backend: Optional[str] = None
    reranker_model: Optional[str] = None

    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
    
    @classmethod
    def model_validate(cls, obj, *args, **kwargs):
        """Convert integer booleans, percentages, and threshold when reading from database."""
        if hasattr(obj, 'normalize_embeddings') and obj.normalize_embeddings is not None:
            obj.normalize_embeddings = bool(obj.normalize_embeddings)
        if hasattr(obj, 'enable_deduplication') and obj.enable_deduplication is not None:
            obj.enable_deduplication = bool(obj.enable_deduplication)
        if hasattr(obj, 'dedup_threshold') and obj.dedup_threshold is not None:
            obj.dedup_threshold = obj.dedup_threshold / 100.0
        # Note: overlap percentages are kept as integers (0-100) for display
        return super().model_validate(obj, *args, **kwargs)


# Embedding metrics schemas
class EmbeddingMetrics(BaseModel):
    """Schema for embedding quality metrics breakdown."""
    coverage_score: float = Field(..., ge=0.0, le=1.0, description="Coverage completeness score")
    redundancy_score: float = Field(..., ge=0.0, le=1.0, description="Low redundancy score")
    compactness_score: float = Field(..., ge=0.0, le=1.0, description="Balanced compactness score")
    separability_score: float = Field(..., ge=0.0, le=1.0, description="Clear separability score")
    stability_score: float = Field(..., ge=0.0, le=1.0, description="Stable embeddings score")
    geometry_score: float = Field(..., ge=0.0, le=1.0, description="Healthy geometry score")


# Retrieval metrics schemas
class RetrievalMetrics(BaseModel):
    """Schema for retrieval quality metrics breakdown."""
    recall_at_k: float = Field(..., ge=0.0, le=1.0, description="Recall@k score")
    precision_at_k: float = Field(..., ge=0.0, le=1.0, description="Precision@k score")
    mrr: float = Field(..., ge=0.0, le=1.0, description="Mean Reciprocal Rank")
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0, description="Normalized Discounted Cumulative Gain@k")
    hit_rate_at_k: float = Field(..., ge=0.0, le=1.0, description="Hit Rate@k")
    average_similarity: float = Field(..., ge=0.0, le=1.0, description="Average similarity of retrieved documents")
    redundancy: float = Field(..., ge=0.0, le=1.0, description="Semantic overlap between retrieved documents")
    latency_ms: float = Field(..., ge=0.0, description="Retrieval latency in milliseconds")


# Run schemas
class RunCreate(BaseModel):
    """Schema for creating a new benchmark run."""
    config: Dict[str, Any] = Field(..., description="Configuration for the benchmark run")


class RunRead(BaseModel):
    """Schema for run data responses."""
    id: int
    benchmark_id: int
    config: str  # JSON string
    results: Optional[str] = None  # JSON string
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    document_name: Optional[str] = None
    document_size: Optional[int] = None
    text_length: Optional[int] = None
    embedding_quality_score: Optional[int] = None
    embedding_metrics: Optional[str] = None  # JSON string
    
    # Retrieval quality metrics
    retrieval_config: Optional[str] = None  # JSON string
    retrieval_metrics: Optional[str] = None  # JSON string
    retrieval_quality_score: Optional[int] = None

    model_config = ConfigDict(from_attributes=True)


class RunUpdate(BaseModel):
    """Schema for updating run results."""
    results: Dict[str, Any] = Field(..., description="Results of the benchmark run")
    status: str = Field(..., pattern="^(completed|failed)$")
    completed_at: Optional[datetime] = None
    embedding_quality_score: Optional[int] = Field(None, ge=0, le=100)
    embedding_metrics: Optional[Dict[str, float]] = None


# Chat schemas
class ChatRequest(BaseModel):
    """Schema for chat requests."""
    benchmark_id: int
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    """Schema for chat responses."""
    reply: str
    sources: list = []

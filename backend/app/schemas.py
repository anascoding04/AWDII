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


# Document schemas
class DocumentCreate(BaseModel):
    """Schema for creating/uploading a document."""
    filename: str = Field(..., min_length=1, max_length=255)
    file_type: str = Field(..., max_length=50)
    file_size: int = Field(..., ge=0)
    extracted_text: Optional[str] = None
    character_count: Optional[int] = Field(None, ge=0)


class DocumentResponse(BaseModel):
    """Schema for document data responses."""
    id: int
    owner_id: int
    filename: str
    file_path: str
    file_size: int
    file_type: str
    character_count: Optional[int]
    created_at: datetime
    
    # Computed field - will be added when fetching with benchmarks
    benchmark_count: Optional[Dict[str, int]] = None  # {"embedding": 3, "retrieval": 2, "llm": 1}

    model_config = ConfigDict(from_attributes=True)


# Benchmark schemas
class BenchmarkCreate(BaseModel):
    """Schema for creating a new benchmark."""
    model_config = ConfigDict(protected_namespaces=())
    
    name: str = Field(..., min_length=1, max_length=255)
    benchmark_type: Literal["embedding", "retrieval", "llm"] = Field(..., description="Type of benchmark (embedding is deprecated - use retrieval)")
    document_id: Optional[int] = Field(None, description="ID of the document to benchmark")
    chunk_size_min: Optional[int] = Field(None, ge=50, le=5000, description="Minimum chunk size for grid search")
    chunk_size_max: Optional[int] = Field(None, ge=50, le=5000, description="Maximum chunk size for grid search")
    chunk_size_step: Optional[int] = Field(128, ge=1, le=1000, description="Step size for chunk size iteration")
    overlap_pct_min: Optional[int] = Field(None, ge=0, le=100, description="Minimum overlap percentage")
    overlap_pct_max: Optional[int] = Field(None, ge=0, le=100, description="Maximum overlap percentage")
    overlap_pct_step: Optional[int] = Field(10, ge=1, le=50, description="Step size for overlap percentage")
    model_name: Optional[str] = Field(None, max_length=500, description="Embedding model name or path")
    use_local_model: Optional[bool] = Field(False, description="Use local model from local_models directory")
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
    use_local_retriever: Optional[bool] = Field(False, description="Use local model for retriever")
    vector_store_backend: Optional[str] = Field("faiss", max_length=100, description="Vector store backend (faiss, chromadb, pinecone)")
    reranker_model: Optional[str] = Field(None, max_length=500, description="Optional reranker model name")
    use_local_reranker: Optional[bool] = Field(False, description="Use local model for reranker")
    linked_embedding_benchmark_id: Optional[int] = Field(None, description="DEPRECATED: ID of embedding benchmark to use embeddings from (retrieval benchmarks now work standalone)")
    test_questions: Optional[str] = Field(None, description="Optional JSON string with test questions and ground truth answers. If not provided, RAGAS will automatically generate QA pairs.")
    ragas_model: Optional[str] = Field(None, max_length=500, description="Ollama model name for RAGAS QA generation (e.g., 'llama3.2', 'mistral'). Defaults to retriever model.")
    ragas_num_questions: Optional[int] = Field(10, ge=1, le=100, description="Number of QA pairs to generate with RAGAS (default: 10)")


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
    use_local_model: Optional[bool] = None
    api_url: Optional[str] = Field(None, max_length=500)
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
    use_local_retriever: Optional[bool] = None
    vector_store_backend: Optional[str] = Field(None, max_length=100)
    reranker_model: Optional[str] = Field(None, max_length=500)
    use_local_reranker: Optional[bool] = None
    linked_embedding_benchmark_id: Optional[int] = None
    test_questions: Optional[str] = None
    ragas_model: Optional[str] = Field(None, max_length=500)
    ragas_num_questions: Optional[int] = Field(None, ge=1, le=100)
    
    # LLM configuration fields
    llm_model_provider: Optional[str] = Field(None, max_length=100)
    llm_model_name: Optional[str] = Field(None, max_length=500)
    llm_api_url: Optional[str] = Field(None, max_length=500)
    llm_temperature_min: Optional[float] = Field(None, ge=0.0, le=2.0)
    llm_temperature_max: Optional[float] = Field(None, ge=0.0, le=2.0)
    llm_temperature_step: Optional[float] = Field(None, ge=0.01, le=1.0)
    llm_top_p_min: Optional[float] = Field(None, ge=0.0, le=1.0)
    llm_top_p_max: Optional[float] = Field(None, ge=0.0, le=1.0)
    llm_top_p_step: Optional[float] = Field(None, ge=0.01, le=1.0)
    llm_max_tokens: Optional[int] = Field(None, ge=1, le=100000)
    llm_frequency_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    llm_presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    llm_system_prompt: Optional[str] = None
    llm_user_prompt_template: Optional[str] = None
    llm_mcq_questions: Optional[str] = None
    linked_retrieval_benchmark_id: Optional[int] = None


class BenchmarkRead(BaseModel):
    """Schema for benchmark data responses."""
    id: int
    name: str
    benchmark_type: str
    owner_id: int
    document_id: Optional[int] = None
    created_at: datetime
    chunk_size_min: Optional[int] = None
    chunk_size_max: Optional[int] = None
    chunk_size_step: Optional[int] = None
    overlap_pct_min: Optional[int] = None
    overlap_pct_max: Optional[int] = None
    overlap_pct_step: Optional[int] = None
    model_name: Optional[str] = None
    use_local_model: Optional[bool] = None
    api_url: Optional[str] = None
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
    use_local_retriever: Optional[bool] = None
    vector_store_backend: Optional[str] = None
    reranker_model: Optional[str] = None
    use_local_reranker: Optional[bool] = None
    linked_embedding_benchmark_id: Optional[int] = None
    test_questions: Optional[str] = None
    
    # LLM configuration fields
    llm_model_provider: Optional[str] = None
    llm_model_name: Optional[str] = None
    llm_api_url: Optional[str] = None
    llm_temperature_min: Optional[float] = None
    llm_temperature_max: Optional[float] = None
    llm_temperature_step: Optional[float] = None
    llm_top_p_min: Optional[float] = None
    llm_top_p_max: Optional[float] = None
    llm_top_p_step: Optional[float] = None
    llm_max_tokens: Optional[int] = None
    llm_frequency_penalty: Optional[float] = None
    llm_presence_penalty: Optional[float] = None
    llm_system_prompt: Optional[str] = None
    llm_user_prompt_template: Optional[str] = None
    llm_mcq_questions: Optional[str] = None
    linked_retrieval_benchmark_id: Optional[int] = None

    model_config = ConfigDict(from_attributes=True, protected_namespaces=())
    
    @classmethod
    def model_validate(cls, obj, *args, **kwargs):
        """Convert integer booleans, percentages, and threshold when reading from database."""
        if hasattr(obj, 'normalize_embeddings') and obj.normalize_embeddings is not None:
            obj.normalize_embeddings = bool(obj.normalize_embeddings)
        if hasattr(obj, 'enable_deduplication') and obj.enable_deduplication is not None:
            obj.enable_deduplication = bool(obj.enable_deduplication)
        if hasattr(obj, 'use_local_model') and obj.use_local_model is not None:
            obj.use_local_model = bool(obj.use_local_model)
        if hasattr(obj, 'use_local_retriever') and obj.use_local_retriever is not None:
            obj.use_local_retriever = bool(obj.use_local_retriever)
        if hasattr(obj, 'use_local_reranker') and obj.use_local_reranker is not None:
            obj.use_local_reranker = bool(obj.use_local_reranker)
        if hasattr(obj, 'dedup_threshold') and obj.dedup_threshold is not None:
            obj.dedup_threshold = obj.dedup_threshold / 100.0
        # Note: overlap percentages are kept as integers (0-100) for display
        return super().model_validate(obj, *args, **kwargs)


# Embedding metrics schemas
class EmbeddingMetrics(BaseModel):
    """Schema for embedding quality metrics breakdown."""
    redundancy_score: float = Field(..., ge=0.0, le=1.0, description="Low redundancy score (higher is better)")
    separability_score: float = Field(..., ge=0.0, le=1.0, description="Clear separability score (if labels available)")
    stability_score: float = Field(..., ge=0.0, le=1.0, description="Stable embeddings score (if perturbations available)")
    geometry_score: float = Field(..., ge=0.0, le=1.0, description="Healthy geometry score")


# Retrieval metrics schemas
class RetrievalMetrics(BaseModel):
    """Schema for retrieval quality metrics breakdown.
    
    Uses RAGAS metrics (context_precision, context_recall) for end-to-end evaluation,
    and standard IR metrics (MRR, nDCG) for ranking quality evaluation.
    """
    context_precision: Optional[float] = Field(None, ge=0.0, le=1.0, description="RAGAS: Precision of retrieved context for answering questions")
    context_recall: Optional[float] = Field(None, ge=0.0, le=1.0, description="RAGAS: Recall of retrieved context for answering questions")
    mrr: float = Field(..., ge=0.0, le=1.0, description="Mean Reciprocal Rank - position of first relevant document")
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0, description="Normalized Discounted Cumulative Gain@k - ranking quality with position weighting")
    map: Optional[float] = Field(None, ge=0.0, le=1.0, description="Mean Average Precision (if multiple queries available)")
    latency_ms: float = Field(..., ge=0.0, description="Retrieval latency in milliseconds")


# LLM metrics schemas
class LLMMetrics(BaseModel):
    """Schema for LLM quality metrics breakdown."""
    accuracy: float = Field(..., ge=0.0, le=1.0, description="MCQ accuracy score")
    avg_semantic_similarity: float = Field(..., ge=0.0, le=1.0, description="Average semantic similarity between LLM answers and ground truth")
    avg_faithfulness: float = Field(..., ge=0.0, le=1.0, description="Average faithfulness score (how well answers are supported by context)")
    avg_latency_ms: float = Field(..., ge=0.0, description="Average response latency in milliseconds")
    total_tokens: int = Field(..., ge=0, description="Total tokens used")
    calibration_metrics: Optional[Dict[str, float]] = Field(None, description="Confidence calibration metrics (ECE, Brier score, calibration accuracy)")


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
    
    # LLM quality metrics
    llm_config: Optional[str] = None  # JSON string
    llm_metrics: Optional[str] = None  # JSON string
    llm_quality_score: Optional[int] = None
    
    # ChromaDB collection reference
    chroma_collection_id: Optional[str] = None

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

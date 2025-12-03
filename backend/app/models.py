"""
SQLAlchemy ORM models for the RAG Benchmark application.
Defines User, Benchmark, and Run tables.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Enum, Float
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.orm import relationship
import enum
from app.database import Base


class RunStatus(str, enum.Enum):
    """Enumeration for benchmark run statuses."""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class BenchmarkType(str, enum.Enum):
    """Enumeration for benchmark types."""
    embedding = "embedding"
    retrieval = "retrieval"
    llm = "llm"


class User(Base):
    """
    User model representing application users.
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    benchmarks = relationship("Benchmark", back_populates="owner", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="owner", cascade="all, delete-orphan")


class Document(Base):
    """
    Document model representing uploaded documents.
    Stores the original file and extracted text for benchmarking.
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)  # Path to stored file
    file_size = Column(Integer, nullable=False)  # Size in bytes
    file_type = Column(String(50), nullable=False)  # MIME type or extension
    extracted_text = Column(Text, nullable=True)  # Extracted text content
    character_count = Column(Integer, nullable=True)  # Length of extracted text
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    owner = relationship("User", back_populates="documents")
    benchmarks = relationship("Benchmark", back_populates="document", cascade="all, delete-orphan")


class Benchmark(Base):
    """
    Benchmark model representing benchmark configurations created by users.
    """
    __tablename__ = "benchmarks"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    benchmark_type = Column(Enum(BenchmarkType), nullable=False)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=True)  # Link to document
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Embedding configuration fields - Range-based for grid search
    chunk_size_min = Column(Integer, nullable=True)
    chunk_size_max = Column(Integer, nullable=True)
    chunk_size_step = Column(Integer, nullable=True, default=128)
    overlap_pct_min = Column(Integer, nullable=True)  # Store as 0-100 (10 = 10%)
    overlap_pct_max = Column(Integer, nullable=True)  # Store as 0-100 (50 = 50%)
    overlap_pct_step = Column(Integer, nullable=True, default=10)  # Step size for percentage
    model_name = Column(String(500), nullable=True)
    use_local_model = Column(Integer, nullable=True, default=0)  # 1=True, 0=False - use local model
    api_url = Column(String(500), nullable=True)  # API URL for local providers (e.g., http://localhost:11434 for Ollama)
    normalize_embeddings = Column(Integer, nullable=True, default=1)  # 1=True, 0=False
    enable_deduplication = Column(Integer, nullable=True, default=0)  # 1=True, 0=False
    dedup_strategy = Column(String(50), nullable=True, default='exact')  # exact, fuzzy, embedding
    dedup_threshold = Column(Integer, nullable=True, default=95)  # Store as 0-100 (95 = 0.95)
    
    # Retrieval configuration fields - Range-based for grid search
    top_k_min = Column(Integer, nullable=True)  # Minimum number of documents to retrieve
    top_k_max = Column(Integer, nullable=True)  # Maximum number of documents to retrieve
    top_k_step = Column(Integer, nullable=True, default=5)  # Step size for top_k iteration
    similarity_metric = Column(String(50), nullable=True, default='cosine')  # cosine, dot, euclidean
    retriever_model = Column(String(500), nullable=True)  # Model name for retrieval embeddings
    use_local_retriever = Column(Integer, nullable=True, default=0)  # 1=True, 0=False - use local model for retriever
    vector_store_backend = Column(String(100), nullable=True, default='faiss')  # faiss, chromadb, pinecone, etc.
    reranker_model = Column(String(500), nullable=True)  # Optional reranker model name
    use_local_reranker = Column(Integer, nullable=True, default=0)  # 1=True, 0=False - use local model for reranker
    linked_embedding_benchmark_id = Column(Integer, nullable=True)  # Link to embedding benchmark to use its embeddings
    test_questions = Column(Text, nullable=True)  # JSON string containing test questions and ground truth answers (optional - RAGAS generates automatically)
    ragas_model = Column(String(500), nullable=True)  # Ollama model name for RAGAS QA generation (e.g., "llama3.2")
    ragas_num_questions = Column(Integer, nullable=True, default=10)  # Number of QA pairs to generate with RAGAS
    
    # LLM Configuration Fields
    llm_model_provider = Column(String(100), nullable=True)  # openai, anthropic, local
    llm_model_name = Column(String(500), nullable=True)  # gpt-4, claude-3-opus, etc.
    llm_api_url = Column(String(500), nullable=True)  # API URL for local providers (e.g., http://localhost:11434 for Ollama)
    llm_temperature_min = Column(Float, nullable=True)  # Minimum temperature (0.0-2.0)
    llm_temperature_max = Column(Float, nullable=True)  # Maximum temperature (0.0-2.0)
    llm_temperature_step = Column(Float, nullable=True)  # Temperature step size
    llm_top_p_min = Column(Float, nullable=True)  # Minimum top-p (0.0-1.0)
    llm_top_p_max = Column(Float, nullable=True)  # Maximum top-p (0.0-1.0)
    llm_top_p_step = Column(Float, nullable=True)  # Top-p step size
    llm_max_tokens = Column(Integer, nullable=True)  # Maximum response tokens
    llm_frequency_penalty = Column(Float, nullable=True)  # Frequency penalty (-2.0 to 2.0)
    llm_presence_penalty = Column(Float, nullable=True)  # Presence penalty (-2.0 to 2.0)
    llm_system_prompt = Column(Text, nullable=True)  # System prompt template
    llm_user_prompt_template = Column(Text, nullable=True)  # User prompt template with {context} and {question} placeholders
    llm_few_shot_examples = Column(Text, nullable=True)  # JSON string with few-shot examples
    llm_mcq_questions = Column(Text, nullable=True)  # JSON string containing MCQ test questions
    linked_retrieval_benchmark_id = Column(Integer, nullable=True)  # Link to retrieval benchmark to use its results

    # Relationships
    owner = relationship("User", back_populates="benchmarks")
    document = relationship("Document", back_populates="benchmarks")
    runs = relationship("Run", back_populates="benchmark", cascade="all, delete-orphan")


class Run(Base):
    """
    Run model representing individual benchmark execution runs.
    Stores configuration, results (as JSON), and execution status.
    """
    __tablename__ = "runs"

    id = Column(Integer, primary_key=True, index=True)
    benchmark_id = Column(Integer, ForeignKey("benchmarks.id"), nullable=False)
    config = Column(Text, nullable=False)  # JSON string
    results = Column(MEDIUMTEXT, nullable=True)  # JSON string (up to 16MB for detailed retrieval results)
    status = Column(Enum(RunStatus), default=RunStatus.QUEUED, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)
    
    # Document information
    document_name = Column(String(500), nullable=True)  # Original filename
    document_size = Column(Integer, nullable=True)  # File size in bytes
    text_length = Column(Integer, nullable=True)  # Length of extracted text
    
    # Embedding quality metrics
    embedding_quality_score = Column(Integer, nullable=True)  # 0-100, aggregated score
    embedding_metrics = Column(Text, nullable=True)  # JSON string with detailed breakdown
    
    # Retrieval quality metrics
    retrieval_config = Column(Text, nullable=True)  # JSON string with retrieval configuration
    retrieval_metrics = Column(Text, nullable=True)  # JSON string with detailed retrieval metrics
    retrieval_quality_score = Column(Integer, nullable=True)  # 0-100, aggregated retrieval score
    
    # LLM quality metrics
    llm_config = Column(Text, nullable=True)  # JSON string with LLM configuration
    llm_metrics = Column(Text, nullable=True)  # JSON string with detailed LLM metrics
    llm_quality_score = Column(Integer, nullable=True)  # 0-100, MCQ accuracy score
    
    # ChromaDB collection for storing embeddings
    chroma_collection_id = Column(String(500), nullable=True)  # ChromaDB collection name

    # Relationships
    benchmark = relationship("Benchmark", back_populates="runs")

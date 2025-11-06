"""
SQLAlchemy ORM models for the RAG Benchmark application.
Defines User, Benchmark, and Run tables.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Enum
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


class Benchmark(Base):
    """
    Benchmark model representing benchmark configurations created by users.
    """
    __tablename__ = "benchmarks"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    benchmark_type = Column(Enum(BenchmarkType), nullable=False)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Embedding configuration fields - Range-based for grid search
    chunk_size_min = Column(Integer, nullable=True)
    chunk_size_max = Column(Integer, nullable=True)
    chunk_size_step = Column(Integer, nullable=True, default=128)
    overlap_pct_min = Column(Integer, nullable=True)  # Store as 0-100 (10 = 10%)
    overlap_pct_max = Column(Integer, nullable=True)  # Store as 0-100 (50 = 50%)
    overlap_pct_step = Column(Integer, nullable=True, default=10)  # Step size for percentage
    model_name = Column(String(500), nullable=True)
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
    vector_store_backend = Column(String(100), nullable=True, default='faiss')  # faiss, chromadb, pinecone, etc.
    reranker_model = Column(String(500), nullable=True)  # Optional reranker model name

    # Relationships
    owner = relationship("User", back_populates="benchmarks")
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
    results = Column(Text, nullable=True)  # JSON string, null until completed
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

    # Relationships
    benchmark = relationship("Benchmark", back_populates="runs")

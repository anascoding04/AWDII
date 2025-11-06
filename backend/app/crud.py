"""
CRUD operations for database models.
Provides helper functions for creating, reading, updating, and deleting records.
"""
import json
from datetime import datetime
from typing import Optional, List
from sqlalchemy.orm import Session
from app import models, schemas
from app.utils.security import hash_password


def create_user(db: Session, user: schemas.UserCreate) -> models.User:
    """
    Create a new user with hashed password.
    
    Args:
        db: Database session
        user: User creation data
        
    Returns:
        Created user object
    """
    hashed_password = hash_password(user.password)
    db_user = models.User(
        username=user.username,
        password_hash=hashed_password
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user


def get_user_by_username(db: Session, username: str) -> Optional[models.User]:
    """
    Retrieve a user by username.
    
    Args:
        db: Database session
        username: Username to search for
        
    Returns:
        User object if found, None otherwise
    """
    return db.query(models.User).filter(models.User.username == username).first()


def get_user_by_id(db: Session, user_id: int) -> Optional[models.User]:
    """
    Retrieve a user by ID.
    
    Args:
        db: Database session
        user_id: User ID to search for
        
    Returns:
        User object if found, None otherwise
    """
    return db.query(models.User).filter(models.User.id == user_id).first()


def create_benchmark(db: Session, benchmark: schemas.BenchmarkCreate, owner_id: int) -> models.Benchmark:
    """
    Create a new benchmark for a user.
    
    Args:
        db: Database session
        benchmark: Benchmark creation data
        owner_id: ID of the user creating the benchmark
        
    Returns:
        Created benchmark object
    """
    db_benchmark = models.Benchmark(
        name=benchmark.name,
        benchmark_type=benchmark.benchmark_type,
        owner_id=owner_id,
        chunk_size_min=benchmark.chunk_size_min,
        chunk_size_max=benchmark.chunk_size_max,
        chunk_size_step=benchmark.chunk_size_step,
        overlap_pct_min=benchmark.overlap_pct_min,
        overlap_pct_max=benchmark.overlap_pct_max,
        overlap_pct_step=benchmark.overlap_pct_step,
        model_name=benchmark.model_name,
        normalize_embeddings=1 if benchmark.normalize_embeddings else 0,
        enable_deduplication=1 if benchmark.enable_deduplication else 0,
        dedup_strategy=benchmark.dedup_strategy,
        dedup_threshold=int(benchmark.dedup_threshold * 100) if benchmark.dedup_threshold else 95,
        # Retrieval configuration
        top_k_min=benchmark.top_k_min,
        top_k_max=benchmark.top_k_max,
        top_k_step=benchmark.top_k_step,
        similarity_metric=benchmark.similarity_metric,
        retriever_model=benchmark.retriever_model,
        vector_store_backend=benchmark.vector_store_backend,
        reranker_model=benchmark.reranker_model
    )
    db.add(db_benchmark)
    db.commit()
    db.refresh(db_benchmark)
    return db_benchmark


def list_benchmarks_for_user(db: Session, user_id: int) -> List[models.Benchmark]:
    """
    List all benchmarks owned by a specific user.
    
    Args:
        db: Database session
        user_id: ID of the user
        
    Returns:
        List of benchmark objects
    """
    return db.query(models.Benchmark).filter(models.Benchmark.owner_id == user_id).all()


def get_benchmark_by_id(db: Session, benchmark_id: int) -> Optional[models.Benchmark]:
    """
    Retrieve a benchmark by ID.
    
    Args:
        db: Database session
        benchmark_id: Benchmark ID to search for
        
    Returns:
        Benchmark object if found, None otherwise
    """
    return db.query(models.Benchmark).filter(models.Benchmark.id == benchmark_id).first()


def create_run(db: Session, run: schemas.RunCreate, benchmark_id: int) -> models.Run:
    """
    Create a new benchmark run.
    
    Args:
        db: Database session
        run: Run creation data
        benchmark_id: ID of the benchmark to run
        
    Returns:
        Created run object
    """
    db_run = models.Run(
        benchmark_id=benchmark_id,
        config=json.dumps(run.config),
        status=models.RunStatus.QUEUED
    )
    db.add(db_run)
    db.commit()
    db.refresh(db_run)
    return db_run


def get_run_by_id(db: Session, run_id: int) -> Optional[models.Run]:
    """
    Retrieve a run by ID.
    
    Args:
        db: Database session
        run_id: Run ID to search for
        
    Returns:
        Run object if found, None otherwise
    """
    return db.query(models.Run).filter(models.Run.id == run_id).first()


def update_run_results(db: Session, run_id: int, update: schemas.RunUpdate) -> Optional[models.Run]:
    """
    Update run results and status.
    
    Args:
        db: Database session
        run_id: ID of the run to update
        update: Update data with results and status
        
    Returns:
        Updated run object if found, None otherwise
    """
    db_run = get_run_by_id(db, run_id)
    if not db_run:
        return None
    
    db_run.results = json.dumps(update.results)
    db_run.status = update.status
    db_run.completed_at = update.completed_at or datetime.utcnow()
    
    # Update embedding metrics if provided
    if update.embedding_quality_score is not None:
        db_run.embedding_quality_score = update.embedding_quality_score
    if update.embedding_metrics is not None:
        db_run.embedding_metrics = json.dumps(update.embedding_metrics)
    
    db.commit()
    db.refresh(db_run)
    return db_run


def update_benchmark_config(db: Session, benchmark_id: int, update: schemas.BenchmarkUpdate) -> Optional[models.Benchmark]:
    """
    Update benchmark configuration.
    
    Args:
        db: Database session
        benchmark_id: ID of the benchmark to update
        update: Update data with new configuration
        
    Returns:
        Updated benchmark object if found, None otherwise
    """
    db_benchmark = get_benchmark_by_id(db, benchmark_id)
    if not db_benchmark:
        return None
    
    if update.chunk_size_min is not None:
        db_benchmark.chunk_size_min = update.chunk_size_min
    if update.chunk_size_max is not None:
        db_benchmark.chunk_size_max = update.chunk_size_max
    if update.chunk_size_step is not None:
        db_benchmark.chunk_size_step = update.chunk_size_step
    if update.overlap_pct_min is not None:
        db_benchmark.overlap_pct_min = update.overlap_pct_min
    if update.overlap_pct_max is not None:
        db_benchmark.overlap_pct_max = update.overlap_pct_max
    if update.overlap_pct_step is not None:
        db_benchmark.overlap_pct_step = update.overlap_pct_step
    if update.model_name is not None:
        db_benchmark.model_name = update.model_name
    if update.normalize_embeddings is not None:
        db_benchmark.normalize_embeddings = 1 if update.normalize_embeddings else 0
    if update.enable_deduplication is not None:
        db_benchmark.enable_deduplication = 1 if update.enable_deduplication else 0
    if update.dedup_strategy is not None:
        db_benchmark.dedup_strategy = update.dedup_strategy
    if update.dedup_threshold is not None:
        db_benchmark.dedup_threshold = int(update.dedup_threshold * 100)
    
    # Retrieval configuration updates
    if update.top_k_min is not None:
        db_benchmark.top_k_min = update.top_k_min
    if update.top_k_max is not None:
        db_benchmark.top_k_max = update.top_k_max
    if update.top_k_step is not None:
        db_benchmark.top_k_step = update.top_k_step
    if update.similarity_metric is not None:
        db_benchmark.similarity_metric = update.similarity_metric
    if update.retriever_model is not None:
        db_benchmark.retriever_model = update.retriever_model
    if update.vector_store_backend is not None:
        db_benchmark.vector_store_backend = update.vector_store_backend
    if update.reranker_model is not None:
        db_benchmark.reranker_model = update.reranker_model
    
    db.commit()
    db.refresh(db_benchmark)
    return db_benchmark

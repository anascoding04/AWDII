"""
CRUD operations for database models.
Provides helper functions for creating, reading, updating, and deleting records.
"""
import json
from datetime import datetime
from typing import Optional, List
import time
from sqlalchemy.orm import Session
from sqlalchemy.exc import OperationalError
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


# Document CRUD operations
def create_document(db: Session, document: schemas.DocumentCreate, owner_id: int, file_path: str) -> models.Document:
    """
    Create a new document record.
    
    Args:
        db: Database session
        document: Document creation data
        owner_id: ID of the user uploading the document
        file_path: Path where the file is stored
        
    Returns:
        Created document object
    """
    db_document = models.Document(
        owner_id=owner_id,
        filename=document.filename,
        file_path=file_path,
        file_size=document.file_size,
        file_type=document.file_type,
        extracted_text=document.extracted_text,
        character_count=document.character_count
    )
    db.add(db_document)
    db.commit()
    db.refresh(db_document)
    return db_document


def get_document_by_id(db: Session, document_id: int) -> Optional[models.Document]:
    """
    Retrieve a document by ID.
    
    Args:
        db: Database session
        document_id: Document ID to search for
        
    Returns:
        Document object if found, None otherwise
    """
    return db.query(models.Document).filter(models.Document.id == document_id).first()


def get_documents_by_owner(db: Session, owner_id: int) -> List[models.Document]:
    """
    Retrieve all documents belonging to a user.
    
    Args:
        db: Database session
        owner_id: User ID
        
    Returns:
        List of document objects
    """
    return db.query(models.Document).filter(models.Document.owner_id == owner_id).order_by(models.Document.created_at.desc()).all()


def delete_document(db: Session, document_id: int) -> bool:
    """
    Delete a document and all associated benchmarks.
    
    Args:
        db: Database session
        document_id: Document ID to delete
        
    Returns:
        True if deleted, False if not found
    """
    document = db.query(models.Document).filter(models.Document.id == document_id).first()
    if document:
        db.delete(document)
        db.commit()
        return True
    return False


def get_benchmarks_by_document(db: Session, document_id: int) -> List[models.Benchmark]:
    """
    Retrieve all benchmarks for a specific document.
    
    Args:
        db: Database session
        document_id: Document ID
        
    Returns:
        List of benchmark objects
    """
    return db.query(models.Benchmark).filter(models.Benchmark.document_id == document_id).order_by(models.Benchmark.created_at.desc()).all()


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
        document_id=benchmark.document_id,
        chunk_size_min=benchmark.chunk_size_min,
        chunk_size_max=benchmark.chunk_size_max,
        chunk_size_step=benchmark.chunk_size_step,
        overlap_pct_min=benchmark.overlap_pct_min,
        overlap_pct_max=benchmark.overlap_pct_max,
        overlap_pct_step=benchmark.overlap_pct_step,
        model_name=benchmark.model_name,
        use_local_model=1 if benchmark.use_local_model else 0,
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
        use_local_retriever=1 if benchmark.use_local_retriever else 0,
        vector_store_backend=benchmark.vector_store_backend,
        reranker_model=benchmark.reranker_model,
        use_local_reranker=1 if benchmark.use_local_reranker else 0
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
    # Commit with simple retry to mitigate transient lock waits (e.g., MySQL 1205)
    retries = 3
    delay = 0.5
    for attempt in range(1, retries + 1):
        try:
            db.commit()
            break
        except OperationalError as e:
            # MySQL lock wait timeout error code 1205
            if "1205" in str(e.orig) or "Lock wait timeout" in str(e):
                db.rollback()
                if attempt == retries:
                    raise
                time.sleep(delay)
                delay *= 2
            else:
                db.rollback()
                raise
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


def get_best_run_for_benchmark(db: Session, benchmark_id: int) -> Optional[models.Run]:
    """
    Get the best (highest quality_score) completed run for a benchmark.
    For retrieval benchmarks, uses retrieval_quality_score.
    For embedding benchmarks, uses embedding_quality_score.
    For LLM benchmarks, uses llm_quality_score.
    
    Args:
        db: Database session
        benchmark_id: Benchmark ID
        
    Returns:
        Best run object if found, None otherwise
    """
    # Get the benchmark to determine its type
    benchmark = get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        return None
    
    # Determine which score field to use based on benchmark type
    if benchmark.benchmark_type == models.BenchmarkType.retrieval:
        score_field = models.Run.retrieval_quality_score
    elif benchmark.benchmark_type == models.BenchmarkType.embedding:
        score_field = models.Run.embedding_quality_score
    elif benchmark.benchmark_type == models.BenchmarkType.llm:
        score_field = models.Run.llm_quality_score
    else:
        return None
    
    # Build base query
    query = db.query(models.Run).filter(
        models.Run.benchmark_id == benchmark_id,
        models.Run.status == models.RunStatus.COMPLETED,
        score_field.isnot(None)
    )
    
    # For retrieval/embedding benchmarks, also require ChromaDB collection ID
    # (needed for semantic search in downstream LLM benchmarks)
    if benchmark.benchmark_type in [models.BenchmarkType.retrieval, models.BenchmarkType.embedding]:
        query = query.filter(models.Run.chroma_collection_id.isnot(None))
    
    return query.order_by(score_field.desc()).first()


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
    
    # Commit with retry for transient lock waits
    retries = 3
    delay = 0.5
    for attempt in range(1, retries + 1):
        try:
            db.commit()
            break
        except OperationalError as e:
            if "1205" in str(e.orig) or "Lock wait timeout" in str(e):
                db.rollback()
                if attempt == retries:
                    raise
                time.sleep(delay)
                delay *= 2
            else:
                db.rollback()
                raise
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
    if update.use_local_model is not None:
        db_benchmark.use_local_model = 1 if update.use_local_model else 0
    if update.api_url is not None:
        db_benchmark.api_url = update.api_url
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
    if update.use_local_retriever is not None:
        db_benchmark.use_local_retriever = 1 if update.use_local_retriever else 0
    if update.vector_store_backend is not None:
        db_benchmark.vector_store_backend = update.vector_store_backend
    # Allow explicit null for reranker_model (to disable reranking)
    if hasattr(update, 'reranker_model'):
        db_benchmark.reranker_model = update.reranker_model
    if update.use_local_reranker is not None:
        db_benchmark.use_local_reranker = 1 if update.use_local_reranker else 0
    if update.linked_embedding_benchmark_id is not None:
        db_benchmark.linked_embedding_benchmark_id = update.linked_embedding_benchmark_id
    if update.test_questions is not None:
        db_benchmark.test_questions = update.test_questions
    if update.ragas_model is not None:
        db_benchmark.ragas_model = update.ragas_model
    if update.ragas_num_questions is not None:
        db_benchmark.ragas_num_questions = update.ragas_num_questions
    
    # LLM configuration updates
    if update.llm_model_provider is not None:
        db_benchmark.llm_model_provider = update.llm_model_provider
    if update.llm_model_name is not None:
        db_benchmark.llm_model_name = update.llm_model_name
    if update.llm_temperature_min is not None:
        db_benchmark.llm_temperature_min = update.llm_temperature_min
    if update.llm_temperature_max is not None:
        db_benchmark.llm_temperature_max = update.llm_temperature_max
    if update.llm_temperature_step is not None:
        db_benchmark.llm_temperature_step = update.llm_temperature_step
    if update.llm_top_p_min is not None:
        db_benchmark.llm_top_p_min = update.llm_top_p_min
    if update.llm_top_p_max is not None:
        db_benchmark.llm_top_p_max = update.llm_top_p_max
    if update.llm_top_p_step is not None:
        db_benchmark.llm_top_p_step = update.llm_top_p_step
    if update.llm_max_tokens is not None:
        db_benchmark.llm_max_tokens = update.llm_max_tokens
    if update.llm_frequency_penalty is not None:
        db_benchmark.llm_frequency_penalty = update.llm_frequency_penalty
    if update.llm_presence_penalty is not None:
        db_benchmark.llm_presence_penalty = update.llm_presence_penalty
    if update.llm_system_prompt is not None:
        db_benchmark.llm_system_prompt = update.llm_system_prompt
    if update.llm_user_prompt_template is not None:
        db_benchmark.llm_user_prompt_template = update.llm_user_prompt_template
    if update.llm_mcq_questions is not None:
        db_benchmark.llm_mcq_questions = update.llm_mcq_questions
    if update.linked_retrieval_benchmark_id is not None:
        db_benchmark.linked_retrieval_benchmark_id = update.linked_retrieval_benchmark_id
    
    db.commit()
    db.refresh(db_benchmark)
    return db_benchmark

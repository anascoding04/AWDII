"""
Benchmarks router.
Handles benchmark creation, listing, and run management.
"""
import json
from datetime import datetime
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File
from sqlalchemy.orm import Session
from app import crud, schemas, models
from app.deps import get_db, get_current_user
from app.utils.text_extraction import extract_text_from_upload, validate_extracted_text, TextExtractionError

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])


@router.post("", response_model=schemas.BenchmarkRead, status_code=status.HTTP_201_CREATED)
def create_benchmark(
    benchmark: schemas.BenchmarkCreate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new benchmark.
    
    Args:
        benchmark: Benchmark creation data
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Created benchmark data
    """
    db_benchmark = crud.create_benchmark(db, benchmark, owner_id=current_user.id)
    return db_benchmark


@router.get("", response_model=List[schemas.BenchmarkRead])
def list_benchmarks(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List all benchmarks owned by the current user.
    
    Args:
        current_user: Authenticated user
        db: Database session
        
    Returns:
        List of user's benchmarks
    """
    benchmarks = crud.list_benchmarks_for_user(db, user_id=current_user.id)
    return benchmarks


@router.get("/{benchmark_id}", response_model=schemas.BenchmarkRead)
def get_benchmark(
    benchmark_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get a specific benchmark by ID.
    
    Args:
        benchmark_id: ID of the benchmark
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Benchmark data including runs
        
    Raises:
        HTTPException 404: If benchmark not found
        HTTPException 403: If user doesn't own the benchmark
    """
    benchmark = crud.get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark not found"
        )
    
    if benchmark.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this benchmark"
        )
    
    return benchmark


@router.put("/{benchmark_id}", response_model=schemas.BenchmarkRead)
def update_benchmark(
    benchmark_id: int,
    update: schemas.BenchmarkUpdate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update benchmark configuration.
    
    Args:
        benchmark_id: ID of the benchmark to update
        update: Update data
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Updated benchmark data
        
    Raises:
        HTTPException 404: If benchmark not found
        HTTPException 403: If user doesn't own the benchmark
    """
    benchmark = crud.get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark not found"
        )
    
    if benchmark.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to update this benchmark"
        )
    
    updated_benchmark = crud.update_benchmark_config(db, benchmark_id, update)
    return updated_benchmark


@router.delete("/{benchmark_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_benchmark(
    benchmark_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete a benchmark and all its associated runs.
    
    Args:
        benchmark_id: ID of the benchmark to delete
        current_user: Authenticated user
        db: Database session
        
    Raises:
        HTTPException 404: If benchmark not found
        HTTPException 403: If user doesn't own the benchmark
    """
    benchmark = crud.get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark not found"
        )
    
    if benchmark.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to delete this benchmark"
        )
    
    # Delete the benchmark (cascade will delete runs)
    db.delete(benchmark)
    db.commit()
    
    return None


@router.post("/{benchmark_id}/runs", response_model=schemas.RunRead, status_code=status.HTTP_201_CREATED)
def create_run(
    benchmark_id: int,
    run: schemas.RunCreate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new run for a benchmark.
    
    For embedding benchmarks, automatically runs embedding quality analysis.
    For other benchmark types, creates run with queued status.
    
    Args:
        benchmark_id: ID of the benchmark to run
        run: Run configuration data (must include 'text' field for embedding benchmarks)
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Created run data with embedding metrics (if applicable)
        
    Raises:
        HTTPException 404: If benchmark not found or not owned by user
        HTTPException 400: If required config fields are missing
    """
    from app.services.embedding_benchmark import run_embedding_benchmark
    
    # Verify benchmark exists and is owned by current user
    benchmark = crud.get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark not found"
        )
    
    if benchmark.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to create runs for this benchmark"
        )
    
    # Create run record with queued status
    db_run = crud.create_run(db, run, benchmark_id=benchmark_id)
    
    # If this is an embedding benchmark, run it immediately
    if benchmark.benchmark_type == models.BenchmarkType.embedding:
        try:
            # Extract configuration from run config
            text = run.config.get('text')
            if not text:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="'text' field required in config for embedding benchmarks"
                )
            
            # Get embedding configuration from benchmark or run config
            model_name = benchmark.model_name or "sentence-transformers/all-MiniLM-L6-v2"
            
            # Get range settings from benchmark
            chunk_size_min = benchmark.chunk_size_min or run.config.get('chunk_size_min', 256)
            chunk_size_max = benchmark.chunk_size_max or run.config.get('chunk_size_max', 1024)
            chunk_size_step = benchmark.chunk_size_step or run.config.get('chunk_size_step', 256)
            overlap_pct_min = benchmark.overlap_pct_min if benchmark.overlap_pct_min is not None else run.config.get('overlap_pct_min', 0)
            overlap_pct_max = benchmark.overlap_pct_max if benchmark.overlap_pct_max is not None else run.config.get('overlap_pct_max', 20)
            overlap_pct_step = benchmark.overlap_pct_step or run.config.get('overlap_pct_step', 10)
            
            # Get normalization and deduplication settings
            normalize_embeddings = bool(benchmark.normalize_embeddings) if benchmark.normalize_embeddings is not None else True
            enable_deduplication = bool(benchmark.enable_deduplication) if benchmark.enable_deduplication is not None else False
            dedup_strategy = benchmark.dedup_strategy or "exact"
            dedup_threshold = (benchmark.dedup_threshold / 100.0) if benchmark.dedup_threshold is not None else 0.95
            
            # Update status to running
            db_run.status = models.RunStatus.RUNNING
            db.commit()
            
            # Run embedding benchmark with grid search over ranges
            result = run_embedding_benchmark(
                text=text,
                model_name=model_name,
                find_optimal=True,
                chunk_size_range=(chunk_size_min, chunk_size_max, chunk_size_step),
                overlap_pct_range=(overlap_pct_min, overlap_pct_max, overlap_pct_step),
                normalize_embeddings=normalize_embeddings,
                enable_deduplication=enable_deduplication,
                dedup_strategy=dedup_strategy,
                dedup_threshold=dedup_threshold
            )
            
            # Update run with results
            update_data = schemas.RunUpdate(
                results=result,
                status='completed',
                embedding_quality_score=int(result.get('embedding_quality_score', 0)),
                embedding_metrics=result.get('metrics')
            )
            db_run = crud.update_run_results(db, db_run.id, update_data)
            
        except Exception as e:
            # Mark run as failed
            db_run.status = models.RunStatus.FAILED
            db_run.results = json.dumps({'error': str(e)})
            db_run.completed_at = datetime.utcnow()
            db.commit()
            db.refresh(db_run)
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Embedding benchmark failed: {str(e)}"
            )
    
    # TODO: For retrieval and LLM benchmarks, enqueue background job
    # Example: queue_benchmark_job(db_run.id)
    
    return db_run


@router.post("/{benchmark_id}/runs/upload", response_model=schemas.RunRead, status_code=status.HTTP_201_CREATED)
async def create_run_with_document(
    benchmark_id: int,
    file: UploadFile = File(...),
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new run for a benchmark by uploading a document.
    Supports TXT, PDF, and DOCX files.
    
    Args:
        benchmark_id: ID of the benchmark to run
        file: Uploaded document file
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Created run data with embedding metrics
        
    Raises:
        HTTPException 404: If benchmark not found or not owned by user
        HTTPException 400: If file processing fails
    """
    from app.services.embedding_benchmark import run_embedding_benchmark
    
    # Verify benchmark exists and is owned by current user
    benchmark = crud.get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark not found"
        )
    
    if benchmark.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to create runs for this benchmark"
        )
    
    # Validate file type
    allowed_extensions = ['.txt', '.pdf', '.docx']
    if not any(file.filename.lower().endswith(ext) for ext in allowed_extensions):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Extract text from document
    try:
        text = await extract_text_from_upload(file)
    except TextExtractionError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process document: {str(e)}"
        )
    
    # Validate extracted text
    is_valid, error_msg = validate_extracted_text(text)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_msg
        )
    
    # Get file size (reset position first)
    await file.seek(0)
    file_content = await file.read()
    file_size = len(file_content)
    
    # Create run record with document info
    run_config = {
        'text': text,
        'document_uploaded': True,
        'find_optimal': True  # Always run grid search with document
    }
    
    run_data = schemas.RunCreate(config=run_config)
    db_run = crud.create_run(db, run_data, benchmark_id=benchmark_id)
    
    # Update document metadata
    db_run.document_name = file.filename
    db_run.document_size = file_size
    db_run.text_length = len(text)
    db.commit()
    db.refresh(db_run)
    
    # If this is an embedding benchmark, run it immediately
    if benchmark.benchmark_type == models.BenchmarkType.embedding:
        try:
            # Get embedding configuration from benchmark
            model_name = benchmark.model_name or "sentence-transformers/all-MiniLM-L6-v2"
            
            # Get range settings from benchmark
            chunk_size_min = benchmark.chunk_size_min or 256
            chunk_size_max = benchmark.chunk_size_max or 1024
            chunk_size_step = benchmark.chunk_size_step or 256
            overlap_pct_min = benchmark.overlap_pct_min if benchmark.overlap_pct_min is not None else 0
            overlap_pct_max = benchmark.overlap_pct_max if benchmark.overlap_pct_max is not None else 20
            overlap_pct_step = benchmark.overlap_pct_step or 10
            
            # Get normalization and deduplication settings
            normalize_embeddings = bool(benchmark.normalize_embeddings) if benchmark.normalize_embeddings is not None else True
            enable_deduplication = bool(benchmark.enable_deduplication) if benchmark.enable_deduplication is not None else False
            dedup_strategy = benchmark.dedup_strategy or "exact"
            dedup_threshold = (benchmark.dedup_threshold / 100.0) if benchmark.dedup_threshold is not None else 0.95
            
            # Update status to running
            db_run.status = models.RunStatus.RUNNING
            db.commit()
            
            # Run embedding benchmark with grid search over ranges
            result = run_embedding_benchmark(
                text=text,
                model_name=model_name,
                find_optimal=True,
                chunk_size_range=(chunk_size_min, chunk_size_max, chunk_size_step),
                overlap_pct_range=(overlap_pct_min, overlap_pct_max, overlap_pct_step),
                normalize_embeddings=normalize_embeddings,
                enable_deduplication=enable_deduplication,
                dedup_strategy=dedup_strategy,
                dedup_threshold=dedup_threshold
            )
            
            # Update run with results
            update_data = schemas.RunUpdate(
                results=result,
                status='completed',
                embedding_quality_score=int(result.get('optimal_score', 0)),
                embedding_metrics=result.get('optimal_metrics')
            )
            db_run = crud.update_run_results(db, db_run.id, update_data)
            
        except Exception as e:
            # Mark run as failed
            db_run.status = models.RunStatus.FAILED
            db_run.results = json.dumps({'error': str(e)})
            db.commit()
            db.refresh(db_run)
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Embedding benchmark failed: {str(e)}"
            )
    
    # If this is a retrieval benchmark, run it immediately
    elif benchmark.benchmark_type == models.BenchmarkType.retrieval:
        try:
            from app.services.retrieval_benchmark import RetrievalBenchmarkRunner
            
            # Get retrieval configuration from benchmark
            retriever_model = benchmark.retriever_model or "tfidf"
            vector_store_backend = benchmark.vector_store_backend or "faiss"
            reranker_model = benchmark.reranker_model
            
            # Get chunking settings from benchmark (use fixed values for retrieval)
            chunk_size = benchmark.chunk_size_min or 512
            overlap_pct = benchmark.overlap_pct_min or 10
            overlap = int(chunk_size * (overlap_pct / 100.0))
            
            # Get top_k range settings
            top_k_min = benchmark.top_k_min or 5
            top_k_max = benchmark.top_k_max or 20
            top_k_step = benchmark.top_k_step or 5
            
            # Get similarity metrics to test
            similarity_metric = benchmark.similarity_metric or "cosine"
            similarity_metrics = [similarity_metric]  # For now, test single metric
            
            # Update status to running
            db_run.status = models.RunStatus.RUNNING
            db.commit()
            
            # Run retrieval benchmark with grid search
            runner = RetrievalBenchmarkRunner(
                retriever_model=retriever_model,
                vector_store_backend=vector_store_backend,
                reranker_model=reranker_model
            )
            
            result = runner.find_optimal_config(
                text=text,
                chunk_size=chunk_size,
                overlap=overlap,
                top_k_range=(top_k_min, top_k_max, top_k_step),
                similarity_metrics=similarity_metrics
            )
            
            # Store retrieval configuration and metrics
            db_run.retrieval_config = json.dumps(result.get('best_config', {}))
            db_run.retrieval_metrics = json.dumps(result.get('best_metrics', {}))
            db_run.retrieval_quality_score = int(result.get('best_score', 0) * 100)
            
            # Update run with results
            update_data = schemas.RunUpdate(
                results=result,
                status='completed'
            )
            db_run = crud.update_run_results(db, db_run.id, update_data)
            
        except Exception as e:
            # Mark run as failed
            db_run.status = models.RunStatus.FAILED
            db_run.results = json.dumps({'error': str(e)})
            db.commit()
            db.refresh(db_run)
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Retrieval benchmark failed: {str(e)}"
            )
    
    return db_run


@router.get("/{benchmark_id}/runs/{run_id}", response_model=schemas.RunRead)
def get_run(
    benchmark_id: int,
    run_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get details of a specific run.
    
    Args:
        benchmark_id: ID of the benchmark
        run_id: ID of the run
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Run data including results (may be null if not completed)
        
    Raises:
        HTTPException 404: If benchmark or run not found
        HTTPException 403: If user doesn't own the benchmark
    """
    # Verify benchmark exists and is owned by current user
    benchmark = crud.get_benchmark_by_id(db, benchmark_id)
    if not benchmark:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark not found"
        )
    
    if benchmark.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this benchmark"
        )
    
    # Get run
    run = crud.get_run_by_id(db, run_id)
    if not run or run.benchmark_id != benchmark_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found"
        )
    
    return run

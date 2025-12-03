"""
Benchmarks router.
Handles benchmark creation, listing, and run management.
"""
import json
from datetime import datetime
from typing import List, Optional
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


@router.get("/retrieval/list-with-embeddings", response_model=List[schemas.BenchmarkRead])
def list_retrieval_benchmarks_with_stored_embeddings(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List retrieval benchmarks that have stored embeddings (completed runs with ChromaDB collections).
    Used for linking LLM benchmarks to retrieval benchmarks.
    
    Args:
        current_user: Authenticated user
        db: Database session
        
    Returns:
        List of retrieval benchmarks with stored embeddings
    """
    # Get all retrieval benchmarks for the user
    all_benchmarks = crud.list_benchmarks_for_user(db, user_id=current_user.id)
    
    # Filter for retrieval type benchmarks that have runs with chroma_collection_id
    retrieval_benchmarks_with_data = []
    for benchmark in all_benchmarks:
        if benchmark.benchmark_type == models.BenchmarkType.retrieval:
            # Check if any run has a chroma_collection_id
            has_embeddings = db.query(models.Run).filter(
                models.Run.benchmark_id == benchmark.id,
                models.Run.chroma_collection_id.isnot(None),
                models.Run.status == models.RunStatus.COMPLETED
            ).first() is not None
            
            if has_embeddings:
                retrieval_benchmarks_with_data.append(benchmark)
    
    return retrieval_benchmarks_with_data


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
    
    # Debug logging for reranker configuration
    print(f"DEBUG API: Updating benchmark {benchmark_id}")
    print(f"DEBUG API: reranker_model in update: {update.reranker_model}")
    print(f"DEBUG API: use_local_reranker in update: {update.use_local_reranker}")
    
    # Debug logging for MCQ questions
    if update.llm_mcq_questions is not None:
        mcq_len = len(update.llm_mcq_questions) if update.llm_mcq_questions else 0
        print(f"DEBUG API: llm_mcq_questions received - length: {mcq_len}")
        if mcq_len > 0:
            try:
                mcq_parsed = json.loads(update.llm_mcq_questions)
                print(f"DEBUG API: MCQ questions parsed - count: {len(mcq_parsed)}")
            except:
                print(f"DEBUG API: MCQ questions - failed to parse JSON")
    
    updated_benchmark = crud.update_benchmark_config(db, benchmark_id, update)
    
    print(f"DEBUG API: After update - reranker_model: {updated_benchmark.reranker_model}")
    
    # Verify MCQ questions were saved
    if updated_benchmark.llm_mcq_questions:
        mcq_len = len(updated_benchmark.llm_mcq_questions)
        print(f"DEBUG API: After update - llm_mcq_questions stored in DB: length={mcq_len}")
        try:
            mcq_parsed = json.loads(updated_benchmark.llm_mcq_questions)
            print(f"DEBUG API: After update - MCQ questions count in DB: {len(mcq_parsed)}")
        except:
            print(f"DEBUG API: After update - Failed to parse stored MCQ questions")
    else:
        print(f"DEBUG API: After update - llm_mcq_questions is NULL or empty in DB")
    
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
            use_local_model = bool(benchmark.use_local_model) if benchmark.use_local_model is not None else False
            api_url = benchmark.api_url
            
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
            
            # Force GPU cleanup before starting new benchmark
            import torch
            import gc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                gc.collect()
                print("✓ GPU memory cleared before starting embedding benchmark")
            
            # Run embedding benchmark with grid search over ranges
            result = run_embedding_benchmark(
                text=text,
                model_name=model_name,
                use_local_model=use_local_model,
                find_optimal=True,
                chunk_size_range=(chunk_size_min, chunk_size_max, chunk_size_step),
                overlap_pct_range=(overlap_pct_min, overlap_pct_max, overlap_pct_step),
                normalize_embeddings=normalize_embeddings,
                enable_deduplication=enable_deduplication,
                dedup_strategy=dedup_strategy,
                dedup_threshold=dedup_threshold,
                api_url=api_url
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
    
    # If this is a retrieval benchmark, run it immediately
    elif benchmark.benchmark_type == models.BenchmarkType.retrieval:
        # Retrieval benchmarks now work standalone (no longer require linked embedding benchmark)
        # They optimize chunking, top_k, and similarity metrics together
        
        try:
            from app.services.retrieval_benchmark import RetrievalBenchmarkRunner
            
            # Get document text
            if not benchmark.document_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Retrieval benchmark requires a document"
                )
            
            document = crud.get_document_by_id(db, benchmark.document_id)
            if not document:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Document not found"
                )
            
            # Verify document ownership
            if document.owner_id != current_user.id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Not authorized to use this document"
                )
            
            if not document.extracted_text:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Document has no extracted text"
                )
            
            text = document.extracted_text
            
            # Get retrieval configuration from benchmark
            vector_store_backend = benchmark.vector_store_backend or "faiss"
            
            # Get model configuration from retrieval benchmark
            retriever_model = benchmark.retriever_model or benchmark.model_name or "sentence-transformers/all-MiniLM-L6-v2"
            use_local_retriever = bool(benchmark.use_local_retriever) if benchmark.use_local_retriever is not None else bool(benchmark.use_local_model) if benchmark.use_local_model is not None else False
            api_url = benchmark.api_url
            
            print(f"DEBUG: Retrieval benchmark using model configuration:")
            print(f"  Model: {retriever_model}")
            print(f"  Use local: {use_local_retriever}")
            print(f"  API URL: {api_url}")
            
            # Get custom test questions from benchmark
            custom_test_questions = benchmark.test_questions
            
            # Get chunking range settings (now part of grid search)
            chunk_size_range = None
            if benchmark.chunk_size_min and benchmark.chunk_size_max:
                chunk_size_range = (
                    benchmark.chunk_size_min,
                    benchmark.chunk_size_max,
                    benchmark.chunk_size_step or 128
                )
            
            overlap_pct_range = None
            if benchmark.overlap_pct_min is not None and benchmark.overlap_pct_max is not None:
                overlap_pct_range = (
                    benchmark.overlap_pct_min,
                    benchmark.overlap_pct_max,
                    benchmark.overlap_pct_step or 10
                )
            
            # Get top_k range settings
            top_k_min = benchmark.top_k_min or 5
            top_k_max = benchmark.top_k_max or 20
            top_k_step = benchmark.top_k_step or 5
            top_k_range = (top_k_min, top_k_max, top_k_step)
            
            # Get similarity metrics to test
            similarity_metric = benchmark.similarity_metric or "cosine"
            similarity_metrics = [similarity_metric]
            
            # Update status to running
            db_run.status = models.RunStatus.RUNNING
            db.commit()
            
            # Force GPU cleanup before starting new benchmark
            import torch
            import gc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                gc.collect()
                print("✓ GPU memory cleared before starting retrieval benchmark")
            
            # Get QA generation configuration
            # Use RAGAS if no custom test questions are provided, otherwise use custom questions
            use_ragas = not custom_test_questions or len(custom_test_questions.strip()) == 0
            
            # For QA generation, use a proper Ollama model (not HuggingFace model names)
            # Check if retriever_model is an Ollama model (contains ':') or HuggingFace (contains '/')
            if retriever_model and ':' in retriever_model:
                qa_model = retriever_model  # Already an Ollama model
            elif retriever_model and '/' in retriever_model:
                # This is a HuggingFace model, don't use it for QA generation
                # Use configured ragas_model or default to mistral
                qa_model = benchmark.ragas_model or "mistral"
            else:
                # Use configured ragas_model, retriever_model, or default to mistral
                qa_model = benchmark.ragas_model or retriever_model or "mistral"
            ragas_model = qa_model
            # Use explicit None check to allow 0 as a valid value (though it should be >= 1 based on validation)
            ragas_num_questions = benchmark.ragas_num_questions if benchmark.ragas_num_questions is not None else 10
            
            # Run retrieval benchmark with grid search (optimizes chunking + retrieval params)
            runner = RetrievalBenchmarkRunner(
                retriever_model=retriever_model,
                use_local_retriever=use_local_retriever,
                vector_store_backend=vector_store_backend,
                custom_test_questions=custom_test_questions,  # Optional - RAGAS will be used if not provided
                api_url=api_url,
                use_ragas=use_ragas,
                ragas_model=ragas_model,
                ragas_num_questions=ragas_num_questions
            )
            
            # Generate collection name for storing best embeddings
            collection_name = f"retrieval_bm_{benchmark.id}_run_{db_run.id}"
            
            result = runner.find_optimal_config(
                text=text,
                chunk_size_range=chunk_size_range,
                overlap_pct_range=overlap_pct_range,
                top_k_range=top_k_range,
                similarity_metrics=similarity_metrics,
                store_best_embeddings=True,
                chroma_collection_name=collection_name
            )
            
            # Store retrieval configuration and metrics
            db_run.retrieval_config = json.dumps(result.get('best_config', {}))
            db_run.retrieval_metrics = json.dumps(result.get('best_metrics', {}))
            # Use absolute quality score (comparable across different benchmark runs)
            # This is pure quality without latency
            db_run.retrieval_quality_score = int(result.get('best_absolute_score', 0))
            # Store the ChromaDB collection ID for LLM benchmarks
            if result.get('embeddings_stored'):
                db_run.chroma_collection_id = collection_name
            db.commit()
            
            # Add both scores to results for display
            result['quality_score_only'] = result.get('best_absolute_score', 0)
            result['performance_score_with_latency'] = result.get('best_performance_score', 0)
            
            # Update run with results
            update_data = schemas.RunUpdate(
                results=result,
                status='completed'
            )
            db_run = crud.update_run_results(db, db_run.id, update_data)
            
        except HTTPException:
            raise
        except Exception as e:
            import traceback
            error_traceback = traceback.format_exc()
            print(f"ERROR in retrieval benchmark: {error_traceback}")
            
            # Mark run as failed
            db_run.status = models.RunStatus.FAILED
            db_run.results = json.dumps({'error': str(e), 'traceback': error_traceback})
            db.commit()
            db.refresh(db_run)
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Retrieval benchmark failed: {str(e)}"
            )
    
    # If this is an LLM benchmark, run it immediately
    elif benchmark.benchmark_type == models.BenchmarkType.llm:
        try:
            from app.services.llm_benchmark import LLMBenchmarkRunner
            
            print(f"Starting LLM benchmark run for benchmark {benchmark_id}")
            
            # Get LLM configuration from benchmark
            provider = benchmark.llm_model_provider or "huggingface"
            model = benchmark.llm_model_name or "microsoft/phi-2"
            system_prompt = benchmark.llm_system_prompt or "You are an expert assistant evaluating reading comprehension. You must answer multiple choice questions based ONLY on the provided context. Your response must start with ONLY the letter of your choice (A, B, C, or D) followed by a brief explanation if needed."
            user_prompt_template = benchmark.llm_user_prompt_template or """Context:
{context}

Question: {question}

Options:
{options}

Instructions: Start your response with ONLY the single letter (A, B, C, or D) of the correct answer. You may optionally provide a brief explanation after.

Answer:"""
            max_tokens = benchmark.llm_max_tokens or 500
            
            # Validate provider
            if provider in ["openai", "anthropic"]:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Provider '{provider}' is not supported. Please use 'huggingface' or 'local'. Update your benchmark configuration."
                )
            
            print(f"LLM Config: provider={provider}, model={model}")
            
            # Get MCQ questions from benchmark, or generate using RAGAS if not provided
            print(f"DEBUG RUN: benchmark.llm_mcq_questions type: {type(benchmark.llm_mcq_questions)}")
            print(f"DEBUG RUN: benchmark.llm_mcq_questions value: {benchmark.llm_mcq_questions[:200] if benchmark.llm_mcq_questions else 'None'}")
            
            mcq_questions = []
            use_ragas_for_qa = False
            
            if benchmark.llm_mcq_questions:
                try:
                    mcq_questions = json.loads(benchmark.llm_mcq_questions)
                    print(f"DEBUG RUN: Successfully parsed {len(mcq_questions)} MCQ questions")
                except Exception as e:
                    print(f"DEBUG RUN: Failed to parse MCQ questions: {e}")
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Failed to parse MCQ questions"
                    )
            else:
                print(f"DEBUG RUN: benchmark.llm_mcq_questions is None or empty - will use RAGAS if document available")
                use_ragas_for_qa = True
            
            # If no MCQ questions and we have a document, generate Q/A pairs using RAGAS
            if not mcq_questions and use_ragas_for_qa:
                # Get document first (needed for RAGAS generation)
                document = None
                if benchmark.linked_retrieval_benchmark_id:
                    linked_benchmark = crud.get_benchmark_by_id(db, benchmark.linked_retrieval_benchmark_id)
                    if linked_benchmark and linked_benchmark.document_id:
                        document = crud.get_document_by_id(db, linked_benchmark.document_id)
                elif benchmark.document_id:
                    document = crud.get_document_by_id(db, benchmark.document_id)
                
                if document and document.extracted_text:
                    print(f"DEBUG RUN: Generating Q/A pairs using RAGAS from document '{document.filename}'")
                    
                    # Determine RAGAS model
                    ragas_model = benchmark.ragas_model or "llama3.2"
                    ragas_num_questions = benchmark.ragas_num_questions or 10
                    ragas_base_url = benchmark.llm_api_url or "http://localhost:11434"
                    
                    try:
                        from app.services.ragas_service import RagasService
                        
                        # Initialize RAGAS service
                        ragas_service = RagasService(
                            ollama_model=ragas_model,
                            ollama_embedding_model="nomic-embed-text",
                            ollama_base_url=ragas_base_url
                        )
                        
                        # Chunk the document for RAGAS (simple chunking)
                        # Use reasonable chunk size for Q/A generation
                        chunk_size = 1000
                        overlap = 200
                        chunks = []
                        text = document.extracted_text
                        for i in range(0, len(text), chunk_size - overlap):
                            chunk = text[i:i + chunk_size]
                            if len(chunk.strip()) > 100:  # Only include substantial chunks
                                chunks.append(chunk)
                        
                        print(f"DEBUG RUN: Generated {len(chunks)} chunks from document for RAGAS")
                        
                        # Generate Q/A pairs
                        qa_pairs = ragas_service.generate_qa_pairs(
                            documents=chunks,
                            num_questions=ragas_num_questions,
                            use_simple_generation=True  # More robust than structured output
                        )
                        
                        print(f"DEBUG RUN: RAGAS generated {len(qa_pairs)} Q/A pairs")
                        
                        # Convert RAGAS Q/A pairs to format compatible with LLM evaluation
                        # We'll use open-ended Q/A format (not MCQ) - evaluation will use semantic similarity
                        for qa_pair in qa_pairs:
                            mcq_questions.append({
                                "question": qa_pair.get("question", ""),
                                "options": [],  # Empty for open-ended Q/A
                                "correct_answer": 0,  # Not used for open-ended
                                "ground_truth": qa_pair.get("ground_truth", ""),  # Store ground truth for evaluation
                                "contexts": qa_pair.get("contexts", [])  # Store contexts for retrieval
                            })
                        
                        print(f"DEBUG RUN: Converted {len(mcq_questions)} RAGAS Q/A pairs to evaluation format")
                        
                    except Exception as e:
                        print(f"ERROR: Failed to generate Q/A pairs with RAGAS: {e}")
                        import traceback
                        traceback.print_exc()
                        raise HTTPException(
                            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=f"Failed to generate Q/A pairs with RAGAS: {str(e)}"
                        )
                else:
                    print(f"DEBUG RUN: No document available for RAGAS generation")
            
            if not mcq_questions:
                print(f"DEBUG RUN: No MCQ questions and RAGAS generation failed or no document - raising HTTPException")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No MCQ questions configured and RAGAS generation failed. Please provide MCQ questions or ensure a document is linked."
                )
            
            # Get temperature and top_p ranges
            temp_min = benchmark.llm_temperature_min if benchmark.llm_temperature_min is not None else 0.7
            temp_max = benchmark.llm_temperature_max if benchmark.llm_temperature_max is not None else 0.7
            temp_step = benchmark.llm_temperature_step or 0.1
            
            top_p_min = benchmark.llm_top_p_min if benchmark.llm_top_p_min is not None else 1.0
            top_p_max = benchmark.llm_top_p_max if benchmark.llm_top_p_max is not None else 1.0
            top_p_step = benchmark.llm_top_p_step or 0.1
            
            # Generate temperature and top_p values
            import numpy as np
            temperature_values = list(np.arange(temp_min, temp_max + temp_step/2, temp_step))
            top_p_values = list(np.arange(top_p_min, top_p_max + top_p_step/2, top_p_step))
            
            # Get document context for LLM questions
            retrieved_contexts = {}
            
            print(f"DEBUG: benchmark.document_id = {benchmark.document_id}")
            print(f"DEBUG: benchmark.linked_retrieval_benchmark_id = {benchmark.linked_retrieval_benchmark_id}")
            
            # Try to get document from linked retrieval benchmark first, then direct link
            document = None
            use_semantic_retrieval = False
            linked_benchmark = None
            
            if benchmark.linked_retrieval_benchmark_id:
                # Get document from linked retrieval benchmark
                linked_benchmark = crud.get_benchmark_by_id(db, benchmark.linked_retrieval_benchmark_id)
                print(f"DEBUG: linked_benchmark = {linked_benchmark}")
                if linked_benchmark:
                    print(f"DEBUG: linked_benchmark.id = {linked_benchmark.id}")
                    print(f"DEBUG: linked_benchmark.document_id = {linked_benchmark.document_id}")
                    # Retrieval benchmarks have direct document_id
                    if linked_benchmark.document_id:
                        document = crud.get_document_by_id(db, linked_benchmark.document_id)
                        use_semantic_retrieval = True
                        print(f"DEBUG: Using document directly from retrieval benchmark {benchmark.linked_retrieval_benchmark_id}")
            elif benchmark.document_id:
                # Fallback to direct document link
                document = crud.get_document_by_id(db, benchmark.document_id)
                print(f"DEBUG: Using directly linked document {benchmark.document_id}")
            
            if document and document.extracted_text:
                print(f"DEBUG: Using document '{document.filename}' with {len(document.extracted_text)} characters of text")
                
                if use_semantic_retrieval and linked_benchmark:
                    # Use the retrieval benchmark's best configuration to retrieve relevant chunks
                    print(f"DEBUG: Using semantic retrieval from linked benchmark")
                    
                    try:
                        # Get the best run from the linked retrieval benchmark
                        best_run = crud.get_best_run_for_benchmark(db, benchmark.linked_retrieval_benchmark_id)
                        
                        print(f"DEBUG: best_run = {best_run}")
                        if best_run:
                            print(f"DEBUG: best_run.id = {best_run.id}")
                            print(f"DEBUG: best_run.chroma_collection_id = {best_run.chroma_collection_id}")
                            print(f"DEBUG: best_run.retrieval_quality_score = {best_run.retrieval_quality_score}")
                        
                        if best_run and best_run.chroma_collection_id:
                            print(f"DEBUG: Using ChromaDB collection: {best_run.chroma_collection_id}")
                            
                            # Initialize ChromaDB service
                            from app.services.chroma_service import ChromaService
                            from sentence_transformers import SentenceTransformer
                            chroma_service = ChromaService()
                            
                            # Load the same embedding model used to create the embeddings
                            # Get model configuration from the retrieval benchmark
                            model_name = linked_benchmark.retriever_model or linked_benchmark.model_name or "sentence-transformers/all-MiniLM-L6-v2"
                            use_local_model = bool(linked_benchmark.use_local_retriever) if linked_benchmark.use_local_retriever is not None else (bool(linked_benchmark.use_local_model) if linked_benchmark.use_local_model is not None else False)
                            api_url = linked_benchmark.api_url
                            
                            # Detect Ollama model names (contain ':')
                            is_ollama_model = ':' in model_name
                            if is_ollama_model and not api_url:
                                raise ValueError(
                                    f"Model name '{model_name}' appears to be an Ollama model (contains ':'). "
                                    f"Ollama models require an 'api_url' to be set in the retrieval benchmark configuration. "
                                    f"Please update the retrieval benchmark to include an 'api_url' (e.g., 'http://localhost:11434')."
                                )
                            
                            print(f"DEBUG: Loading embedding model from retrieval benchmark:")
                            print(f"  Model: {model_name}")
                            print(f"  Use local: {use_local_model}")
                            print(f"  API URL: {api_url}")
                            print(f"  Is Ollama: {is_ollama_model}")
                            
                            # Use the same model configuration as the embedding benchmark
                            # Treat Ollama models the same as use_local_model=True with api_url
                            if (use_local_model and api_url) or is_ollama_model:
                                # Using Ollama - need to use API for embeddings
                                print(f"DEBUG: Using Ollama API for retrieval embeddings")
                                from app.services.embedding_benchmark import EmbeddingBenchmarkRunner
                                embedding_runner = EmbeddingBenchmarkRunner(
                                    model_name=model_name,
                                    use_local_model=True,
                                    api_url=api_url,
                                    normalize_embeddings=True
                                )
                                # Create a wrapper that provides encode() method for ChromaDB compatibility
                                class OllamaEmbeddingWrapper:
                                    def __init__(self, runner):
                                        self.runner = runner
                                    
                                    def encode(self, texts, convert_to_numpy=True, **kwargs):
                                        """Wrapper to make Ollama runner compatible with ChromaDB's encode() interface."""
                                        embeddings = self.runner.generate_embeddings(texts if isinstance(texts, list) else [texts])
                                        if not isinstance(texts, list):
                                            return embeddings[0] if len(embeddings) > 0 else embeddings
                                        return embeddings
                                
                                embedding_model = OllamaEmbeddingWrapper(embedding_runner)
                            else:
                                # Using HuggingFace or local model
                                from app.services.model_manager import ModelManager
                                model_manager = ModelManager()
                                embedding_model = model_manager.load_model(
                                    model_name=model_name,
                                    use_local=use_local_model and not api_url
                                )
                                print(f"DEBUG: Loaded embedding model from {'local storage' if use_local_model else 'HuggingFace'}")
                            
                            # Get the best top_k from the retrieval benchmark
                            best_config = json.loads(best_run.retrieval_config) if best_run.retrieval_config else {}
                            top_k = best_config.get('top_k', 5)
                            
                            print(f"DEBUG: Retrieving top-{top_k} chunks for each question")
                            
                            # For each question, retrieve the most relevant chunks
                            for mcq in mcq_questions:
                                question_text = mcq["question"]
                                
                                # Query ChromaDB for relevant chunks using text search
                                results = chroma_service.search_with_text(
                                    collection_name=best_run.chroma_collection_id,
                                    query_texts=[question_text],
                                    embedding_model=embedding_model,
                                    top_k=top_k
                                )
                                
                                if results and len(results['documents']) > 0:
                                    # Get the retrieved chunks
                                    retrieved_chunks = results['documents'][0]
                                    retrieved_contexts[question_text] = retrieved_chunks
                                    print(f"DEBUG: Retrieved {len(retrieved_chunks)} chunks for question: {question_text[:60]}...")
                                else:
                                    # Fallback to full document
                                    retrieved_contexts[question_text] = [document.extracted_text[:4000]]
                            
                            print(f"DEBUG: Successfully retrieved context for {len(retrieved_contexts)} questions using semantic search")
                        else:
                            print(f"DEBUG: No best run or ChromaDB collection found, falling back to full document")
                            use_semantic_retrieval = False
                    except Exception as e:
                        print(f"DEBUG: Error during semantic retrieval: {e}")
                        print(f"DEBUG: Falling back to full document text")
                        use_semantic_retrieval = False
                
                if not use_semantic_retrieval:
                    # Fallback: Use the full document text (simple approach)
                    print(f"DEBUG: Using simple full-document context")
                    doc_text = document.extracted_text
                    
                    # Limit context length to avoid overwhelming the LLM
                    max_context_chars = 4000
                    if len(doc_text) > max_context_chars:
                        # Take the first part of the document
                        doc_text = doc_text[:max_context_chars] + "...\n[Document truncated]"
                    
                    # Provide this context for all questions
                    for mcq in mcq_questions:
                        retrieved_contexts[mcq["question"]] = [doc_text]
                    
                    print(f"DEBUG: Provided full document context to {len(retrieved_contexts)} questions")
            else:
                print(f"DEBUG: No document found or document has no extracted text")
            
            # Update status to running
            db_run.status = models.RunStatus.RUNNING
            db.commit()
            
            # Force GPU cleanup before starting new benchmark
            import torch
            import gc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                gc.collect()
                print("✓ GPU memory cleared before starting LLM benchmark")
            
            # Determine Ollama model for RAGAS evaluation
            # Use ragas_model if set, otherwise use llm_model_name if it's an Ollama model, or default
            ragas_model = benchmark.ragas_model
            if not ragas_model:
                # Check if llm_model_name is an Ollama model (contains ':')
                if benchmark.llm_model_name and ':' in benchmark.llm_model_name:
                    ragas_model = benchmark.llm_model_name.split(':')[0]  # Use base model name
                else:
                    ragas_model = "llama3.2"  # Default for better structured output
            
            # Use same API URL as LLM for RAGAS
            ragas_base_url = benchmark.llm_api_url or "http://localhost:11434"
            
            # Run LLM benchmark with RAGAS configuration
            runner = LLMBenchmarkRunner(
                ollama_model=ragas_model,
                ollama_embedding_model="nomic-embed-text",  # Default embedding model
                ollama_base_url=ragas_base_url
            )
            print(f"DEBUG: Calling run_benchmark with {len(mcq_questions)} questions")
            print(f"DEBUG: RAGAS model: {ragas_model}, API URL: {ragas_base_url}")
            result = runner.run_benchmark(
                mcq_questions=mcq_questions,
                retrieved_contexts=retrieved_contexts,
                provider=provider,
                model=model,
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                temperature_values=temperature_values,
                top_p_values=top_p_values,
                max_tokens=max_tokens,
                api_url=benchmark.llm_api_url
            )
            
            print(f"DEBUG: run_benchmark returned: {type(result)}")
            if result is None:
                raise Exception("LLM benchmark returned None - check logs for errors")
            
            print(f"DEBUG: result keys: {result.keys() if isinstance(result, dict) else 'not a dict'}")
            print(f"DEBUG: best_result value: {result.get('best_result', 'KEY_NOT_FOUND')}")
            print(f"DEBUG: all_results count: {len(result.get('all_results', []))}")
            
            # Check if benchmark had errors
            if 'error' in result:
                raise Exception(f"LLM benchmark error: {result['error']}")
            
            # Store best configuration
            best_result = result.get('best_result')
            if best_result is None:
                all_results = result.get('all_results', [])
                if all_results:
                    # Check first result for details
                    first_result = all_results[0]
                    print(f"DEBUG: First result keys: {first_result.keys()}")
                    print(f"DEBUG: First result: {first_result}")
                    first_error = first_result.get('error', 'No error field')
                    first_accuracy = first_result.get('accuracy', 'No accuracy field')
                    raise Exception(f"All {len(all_results)} configurations failed to produce a best result. First accuracy: {first_accuracy}, First error: {first_error}")
                else:
                    raise Exception(f"No configurations were run. Check temperature and top_p ranges.")
            
            best_config = best_result.get('config', {})
            db_run.llm_config = json.dumps(best_config)
            
            # Store LLM metrics
            best_metrics = {
                'accuracy': best_result.get('accuracy', 0),
                'avg_semantic_similarity': best_result.get('avg_semantic_similarity', 0),
                'avg_faithfulness': best_result.get('avg_faithfulness', 0),
                'avg_answer_relevancy': best_result.get('avg_answer_relevancy', 0),
                'avg_latency_ms': best_result.get('avg_latency_ms', 0),
                'total_tokens': best_result.get('total_tokens', 0)
            }
            db_run.llm_metrics = json.dumps(best_metrics)
            
            # Compute aggregated quality score using all available metrics (accuracy + RAGAS metrics)
            # The quality score now includes: accuracy, semantic similarity, faithfulness, and answer relevancy
            from app.services.llm_metrics import aggregate_llm_quality_score
            
            print(f"\n{'='*80}")
            print(f"DEBUG: Computing quality score from best_result:")
            print(f"  best_result keys: {list(best_result.keys())}")
            print(f"  best_metrics: {best_metrics}")
            print(f"{'='*80}\n")
            
            # Only pass the metrics that should be used for quality score calculation
            quality_metrics = {
                'accuracy': best_metrics.get('accuracy', 0),
                'avg_semantic_similarity': best_metrics.get('avg_semantic_similarity', 0),
                'avg_faithfulness': best_metrics.get('avg_faithfulness', 0),
                'avg_answer_relevancy': best_metrics.get('avg_answer_relevancy', 0)
            }
            
            print(f"DEBUG: Quality metrics being passed to aggregation:")
            for k, v in quality_metrics.items():
                print(f"  {k}: {v}")
            
            # Check if quality_score already exists in best_result (from llm_benchmark.py)
            if 'quality_score' in best_result:
                quality_score = best_result['quality_score']
                print(f"DEBUG: Using quality_score from best_result: {quality_score:.2f}%")
            else:
                print(f"DEBUG: quality_score not in best_result, calculating...")
                quality_score = aggregate_llm_quality_score(quality_metrics)
                print(f"DEBUG: Calculated quality_score: {quality_score:.2f}%")
            
            db_run.llm_quality_score = int(quality_score)
            
            print(f"\n{'='*80}")
            print(f"DEBUG: Computed LLM quality score: {quality_score:.2f}/100")
            print(f"  - Accuracy: {best_metrics['accuracy']*100:.1f}%")
            print(f"  - Semantic Similarity: {best_metrics.get('avg_semantic_similarity', 0)*100:.1f}%")
            print(f"  - Faithfulness: {best_metrics.get('avg_faithfulness', 0)*100:.1f}%")
            print(f"  - Answer Relevancy: {best_metrics.get('avg_answer_relevancy', 0)*100:.1f}%")
            print(f"{'='*80}\n")
            
            # Update run with results
            update_data = schemas.RunUpdate(
                results=result,
                status='completed'
            )
            db_run = crud.update_run_results(db, db_run.id, update_data)
            
        except HTTPException:
            raise
        except Exception as e:
            import traceback
            error_traceback = traceback.format_exc()
            print(f"ERROR in LLM benchmark: {error_traceback}")
            
            # Mark run as failed
            db_run.status = models.RunStatus.FAILED
            db_run.results = json.dumps({'error': str(e), 'traceback': error_traceback})
            db.commit()
            db.refresh(db_run)
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"LLM benchmark failed: {str(e)}"
            )
    
    return db_run


@router.post("/{benchmark_id}/runs/linked", response_model=schemas.RunRead, status_code=status.HTTP_201_CREATED)
def create_run_with_linked_document(
    benchmark_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    DEPRECATED: Embedding benchmarks are deprecated.
    Use retrieval benchmarks which now optimize chunking parameters.
    """
    raise HTTPException(
        status_code=status.HTTP_410_GONE,
        detail="Embedding benchmarks are deprecated. Please use retrieval benchmarks which now optimize chunking parameters."
    )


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
            use_local_model = bool(benchmark.use_local_model) if benchmark.use_local_model is not None else False
            api_url = benchmark.api_url
            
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
            
            # Force GPU cleanup before starting new benchmark
            import torch
            import gc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                gc.collect()
                print("✓ GPU memory cleared before starting upload embedding benchmark")
            
            # Create ChromaDB collection for this run
            from app.services.chroma_service import get_chroma_service
            chroma_service = get_chroma_service()
            collection_name = chroma_service.create_collection_for_run(
                run_id=db_run.id,
                benchmark_id=benchmark_id,
                metadata={
                    "model_name": model_name,
                    "document_name": file.filename,
                    "benchmark_name": benchmark.name
                }
            )
            
            # Store collection name in database
            db_run.chroma_collection_id = collection_name
            db.commit()
            
            # Run embedding benchmark with grid search over ranges
            result = run_embedding_benchmark(
                text=text,
                model_name=model_name,
                use_local_model=use_local_model,
                find_optimal=True,
                chunk_size_range=(chunk_size_min, chunk_size_max, chunk_size_step),
                overlap_pct_range=(overlap_pct_min, overlap_pct_max, overlap_pct_step),
                normalize_embeddings=normalize_embeddings,
                enable_deduplication=enable_deduplication,
                dedup_strategy=dedup_strategy,
                dedup_threshold=dedup_threshold,
                store_embeddings=True,
                chroma_collection_name=collection_name,
                api_url=api_url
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
    
    # Retrieval benchmarks can upload documents (they optimize chunking now)
    elif benchmark.benchmark_type == models.BenchmarkType.retrieval:
        # Retrieval benchmarks now work with documents directly
        # They will optimize chunking, top_k, and similarity metrics
        pass  # Allow document upload for retrieval benchmarks
    
    return db_run


@router.get("/{benchmark_id}/runs/latest", response_model=schemas.RunRead)
def get_latest_run(
    benchmark_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get the most recent run for a benchmark.
    
    Args:
        benchmark_id: ID of the benchmark
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Most recent run data
        
    Raises:
        HTTPException 404: If benchmark or run not found
        HTTPException 403: If user doesn't own the benchmark
    """
    # Verify benchmark exists and user owns it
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
    
    # Get the most recent run
    run = db.query(models.Run).filter(
        models.Run.benchmark_id == benchmark_id
    ).order_by(models.Run.created_at.desc()).first()
    
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No runs found for this benchmark"
        )
    
    return run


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


@router.get("/{benchmark_id}/runs/{run_id}/embeddings", status_code=status.HTTP_200_OK)
def get_run_embeddings(
    benchmark_id: int,
    run_id: int,
    limit: Optional[int] = 100,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get stored embeddings for a run from ChromaDB.
    
    Args:
        benchmark_id: ID of the benchmark
        run_id: ID of the run
        limit: Maximum number of embeddings to return (default 100)
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Dictionary with embeddings, chunks, and metadata
        
    Raises:
        HTTPException 404: If benchmark, run, or embeddings not found
        HTTPException 403: If user doesn't own the benchmark
    """
    from app.services.chroma_service import get_chroma_service
    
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
    
    # Check if run has ChromaDB collection
    if not run.chroma_collection_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No embeddings stored for this run"
        )
    
    # Get embeddings from ChromaDB
    chroma_service = get_chroma_service()
    embeddings_data = chroma_service.get_embeddings(
        collection_name=run.chroma_collection_id,
        limit=limit
    )
    
    if not embeddings_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Failed to retrieve embeddings"
        )
    
    return {
        "run_id": run_id,
        "collection_name": run.chroma_collection_id,
        "count": len(embeddings_data.get('ids', [])),
        "embeddings": embeddings_data.get('embeddings', []),
        "documents": embeddings_data.get('documents', []),
        "metadatas": embeddings_data.get('metadatas', [])
    }


@router.post("/{benchmark_id}/runs/{run_id}/embeddings/search", status_code=status.HTTP_200_OK)
def search_run_embeddings(
    benchmark_id: int,
    run_id: int,
    query_text: str,
    top_k: int = 5,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Perform similarity search on stored embeddings using a text query.
    
    Args:
        benchmark_id: ID of the benchmark
        run_id: ID of the run
        query_text: Text to search for
        top_k: Number of top results to return
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Dictionary with top-k similar chunks and their distances
        
    Raises:
        HTTPException 404: If benchmark, run, or embeddings not found
        HTTPException 403: If user doesn't own the benchmark
    """
    from app.services.chroma_service import get_chroma_service
    from sentence_transformers import SentenceTransformer
    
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
    
    # Check if run has ChromaDB collection
    if not run.chroma_collection_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No embeddings stored for this run"
        )
    
    # Get model name from benchmark
    model_name = benchmark.model_name or "sentence-transformers/all-MiniLM-L6-v2"
    
    # Generate query embedding
    try:
        model = SentenceTransformer(model_name)
        query_embedding = model.encode(query_text, convert_to_numpy=True)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate query embedding: {str(e)}"
        )
    
    # Search embeddings
    chroma_service = get_chroma_service()
    results = chroma_service.similarity_search(
        collection_name=run.chroma_collection_id,
        query_embedding=query_embedding,
        top_k=top_k
    )
    
    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Failed to search embeddings"
        )
    
    return {
        "run_id": run_id,
        "query": query_text,
        "top_k": top_k,
        "results": {
            "distances": results.get('distances', [[]])[0],
            "documents": results.get('documents', [[]])[0],
            "metadatas": results.get('metadatas', [[]])[0]
        }
    }


@router.get("/{benchmark_id}/runs/{run_id}/embeddings/stats", status_code=status.HTTP_200_OK)
def get_run_embeddings_stats(
    benchmark_id: int,
    run_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get statistics about stored embeddings for a run.
    
    Args:
        benchmark_id: ID of the benchmark
        run_id: ID of the run
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Dictionary with embedding statistics
        
    Raises:
        HTTPException 404: If benchmark, run, or embeddings not found
        HTTPException 403: If user doesn't own the benchmark
    """
    from app.services.chroma_service import get_chroma_service
    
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
    
    # Check if run has ChromaDB collection
    if not run.chroma_collection_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No embeddings stored for this run"
        )
    
    # Get collection stats
    chroma_service = get_chroma_service()
    stats = chroma_service.get_collection_stats(run.chroma_collection_id)
    
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Failed to retrieve embedding statistics"
        )
    
    return {
        "run_id": run_id,
        "benchmark_id": benchmark_id,
        "collection_name": run.chroma_collection_id,
        "stats": stats
    }

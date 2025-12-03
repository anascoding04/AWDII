"""
Chat router.
Handles chat interactions with LLM benchmarks.
"""
import json
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app import crud, schemas, models
from app.deps import get_db, get_current_user
from app.services.llm_benchmark import LLMBenchmarkRunner
from app.services.chroma_service import get_chroma_service
from sentence_transformers import SentenceTransformer

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=schemas.ChatResponse)
def chat(
    request: schemas.ChatRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Send a message to the LLM chat system using a configured LLM benchmark.
    
    This endpoint:
    1. Verifies the benchmark is an LLM benchmark and user has access
    2. Retrieves relevant context from linked retrieval benchmark (if available)
    3. Uses the LLM configuration from the benchmark to generate a response
    4. Returns LLM response with source citations
    
    Args:
        request: Chat request with benchmark_id and message
        current_user: Authenticated user
        db: Database session
        
    Returns:
        Chat response with reply and sources
        
    Raises:
        HTTPException 404: If benchmark not found
        HTTPException 403: If user doesn't own the benchmark
        HTTPException 400: If benchmark is not an LLM benchmark or missing configuration
    """
    # Verify benchmark exists and is owned by current user
    benchmark = crud.get_benchmark_by_id(db, request.benchmark_id)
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
    
    # Verify this is an LLM benchmark
    if benchmark.benchmark_type != models.BenchmarkType.llm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This endpoint only supports LLM benchmarks"
        )
    
    # Get LLM configuration from benchmark
    provider = benchmark.llm_model_provider or "huggingface"
    model = benchmark.llm_model_name or "microsoft/phi-2"
    system_prompt = benchmark.llm_system_prompt or "You are a helpful assistant. Answer questions based on the provided context."
    user_prompt_template = benchmark.llm_user_prompt_template or """Context:
{context}

Question: {question}

Answer:"""
    max_tokens = benchmark.llm_max_tokens or 500
    temperature = benchmark.llm_temperature_min or 0.7
    top_p = benchmark.llm_top_p_min or 1.0
    frequency_penalty = benchmark.llm_frequency_penalty or 0.0
    presence_penalty = benchmark.llm_presence_penalty or 0.0
    api_url = benchmark.llm_api_url
    
    # Retrieve context if there's a linked retrieval benchmark
    context = ""
    sources = []
    
    if benchmark.linked_retrieval_benchmark_id:
        try:
            # Get the best run from the linked retrieval benchmark
            best_run = crud.get_best_run_for_benchmark(db, benchmark.linked_retrieval_benchmark_id)
            
            if best_run and best_run.chroma_collection_id:
                # Get the retrieval configuration
                best_config = json.loads(best_run.retrieval_config) if best_run.retrieval_config else {}
                top_k = best_config.get('top_k', 5)
                
                # Get the embedding model from the linked retrieval benchmark
                linked_benchmark = crud.get_benchmark_by_id(db, benchmark.linked_retrieval_benchmark_id)
                if linked_benchmark:
                    embedding_model_name = linked_benchmark.retriever_model or "sentence-transformers/all-MiniLM-L6-v2"
                    use_local_retriever = bool(linked_benchmark.use_local_retriever) if linked_benchmark.use_local_retriever is not None else False
                    retriever_api_url = linked_benchmark.api_url
                    
                    # Load embedding model
                    if use_local_retriever and retriever_api_url:
                        # Use Ollama API for embeddings
                        import requests
                        ollama_url = retriever_api_url or "http://localhost:11434"
                        try:
                            response = requests.post(
                                f"{ollama_url}/api/embeddings",
                                json={
                                    "model": embedding_model_name,
                                    "prompt": request.message
                                },
                                timeout=30
                            )
                            response.raise_for_status()
                            query_embedding = response.json().get("embedding")
                            
                            # Search using embedding
                            chroma_service = get_chroma_service()
                            results = chroma_service.similarity_search(
                                collection_name=best_run.chroma_collection_id,
                                query_embedding=query_embedding,
                                top_k=top_k
                            )
                        except Exception as e:
                            print(f"Error using Ollama API for embeddings: {e}")
                            # Fallback to sentence transformers
                            embedding_model = SentenceTransformer(embedding_model_name)
                            chroma_service = get_chroma_service()
                            results = chroma_service.search_with_text(
                                collection_name=best_run.chroma_collection_id,
                                query_texts=[request.message],
                                embedding_model=embedding_model,
                                top_k=top_k
                            )
                    else:
                        # Use sentence transformers
                        embedding_model = SentenceTransformer(embedding_model_name)
                        chroma_service = get_chroma_service()
                        results = chroma_service.search_with_text(
                            collection_name=best_run.chroma_collection_id,
                            query_texts=[request.message],
                            embedding_model=embedding_model,
                            top_k=top_k
                        )
                    
                    if results and len(results.get('documents', [])) > 0:
                        retrieved_chunks = results['documents'][0]
                        context = "\n\n".join(retrieved_chunks)
                        sources = [f"Chunk {i+1}" for i in range(len(retrieved_chunks))]
        except Exception as e:
            print(f"Error retrieving context: {e}")
            # Continue without context if retrieval fails
            context = ""
    
    # If no context was retrieved, use empty context
    if not context:
        context = "No specific context available. Please answer based on your general knowledge."
    
    # Format the user prompt
    # Handle templates with or without context placeholder
    if "{context}" in user_prompt_template:
        user_prompt = user_prompt_template.replace("{context}", context)
    else:
        # If no context placeholder, prepend context to the template
        user_prompt = f"Context:\n{context}\n\n{user_prompt_template}"
    
    # Replace question placeholder
    if "{question}" in user_prompt:
        user_prompt = user_prompt.replace("{question}", request.message)
    else:
        # If no question placeholder, append the message
        user_prompt = f"{user_prompt}\n\n{request.message}"
    
    # Generate response using LLM
    try:
        llm_runner = LLMBenchmarkRunner()
        result = llm_runner.generate_response(
            provider=provider,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            api_url=api_url
        )
        
        if result.get("error"):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"LLM generation error: {result.get('error')}"
            )
        
        reply = result.get("response", "I'm sorry, I couldn't generate a response.")
        
        return schemas.ChatResponse(
            reply=reply,
            sources=sources
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate response: {str(e)}"
        )

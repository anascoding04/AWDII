"""
RAGAS Service for Automatic QA Pair Generation

Uses Ollama for local LLM inference to generate test questions and answers
from documents automatically.
"""
from typing import List, Dict, Optional, Tuple
import json
import requests
# OllamaEmbeddings import - try langchain-ollama first, fallback to langchain_community
try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.documents import Document
try:
    from ragas.testset import TestsetGenerator
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    print("WARNING: RAGAS not installed. Install with: pip install ragas langchain langchain-community")


class RagasService:
    """
    Service for generating QA pairs using RAGAS with Ollama backend.
    """
    
    def __init__(
        self,
        ollama_model: str = "mistral",
        ollama_embedding_model: str = "nomic-embed-text",
        ollama_base_url: str = "http://localhost:11434"
    ):
        """
        Initialize RAGAS service with Ollama.
        
        Args:
            ollama_model: Ollama model name for LLM (e.g., "llama3.2", "mistral", "qwen2.5")
            ollama_embedding_model: Ollama model name for embeddings (e.g., "nomic-embed-text")
            ollama_base_url: Ollama API base URL
        """
        self.ollama_model = ollama_model
        self.ollama_embedding_model = ollama_embedding_model
        self.ollama_base_url = ollama_base_url
        self.llm = None
        self.embeddings = None
        self.generator = None
        
    def _get_llm(self):
        """Get or create Ollama LLM instance wrapped for RAGAS."""
        if self.llm is None:
            # Ensure model name doesn't have :latest suffix (Ollama handles this automatically)
            model_name = self.ollama_model.replace(':latest', '') if ':latest' in self.ollama_model else self.ollama_model
            print(f"DEBUG: Initializing Ollama LLM with model='{model_name}', base_url='{self.ollama_base_url}'")
            # RAGAS uses structured output parsing (Pydantic schemas) which requires
            # the LLM to return JSON matching specific schemas. Some models handle this
            # better than others. We can't directly configure JSON mode through LangChain's
            # Ollama wrapper, but we can try to ensure the model follows instructions.
            # Use ChatOllama (chat model interface) instead of Ollama (completion interface)
            # This matches the working tutorial notebook and provides better structured output support
            # Try langchain-ollama first (newer package), fallback to langchain_community
            try:
                from langchain_ollama import ChatOllama
            except ImportError:
                from langchain_community.chat_models import ChatOllama
            langchain_llm = ChatOllama(
                model=model_name,
                base_url=self.ollama_base_url,
                temperature=0.1,  # Lower temperature for more consistent structured output
                timeout=300  # 5 minute timeout for LLM calls
            )
            # Test the connection
            try:
                test_response = langchain_llm.invoke("test")
                print(f"DEBUG: Ollama LLM connection test successful")
            except Exception as e:
                print(f"WARNING: Ollama LLM connection test failed: {e}")
                print(f"  Model: {model_name}, Base URL: {self.ollama_base_url}")
                raise ValueError(f"Failed to connect to Ollama with model '{model_name}': {e}")
            self.llm = LangchainLLMWrapper(langchain_llm)
        return self.llm
    
    def _get_embeddings(self):
        """Get or create Ollama embeddings instance wrapped for RAGAS."""
        if self.embeddings is None:
            # Note: OllamaEmbeddings doesn't support timeout parameter directly
            # Timeout is handled at the HTTP client level if needed
            langchain_emb = OllamaEmbeddings(
                model=self.ollama_embedding_model,
                base_url=self.ollama_base_url
            )
            self.embeddings = LangchainEmbeddingsWrapper(langchain_emb)
        return self.embeddings
    
    def _verify_ollama_setup(self):
        """Verify that Ollama is accessible and the model exists."""
        import requests
        try:
            # Check if Ollama is running
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models_data = response.json()
            available_models = [m.get('name', '').replace(':latest', '') for m in models_data.get('models', [])]
            
            # Check if our model is available
            model_name = self.ollama_model.replace(':latest', '') if ':latest' in self.ollama_model else self.ollama_model
            if model_name not in available_models:
                available_str = ', '.join(available_models[:5]) + ('...' if len(available_models) > 5 else '')
                raise ValueError(
                    f"Model '{model_name}' not found in Ollama. "
                    f"Available models: {available_str}. "
                    f"Install with: ollama pull {model_name}"
                )
            print(f"✓ Verified Ollama model '{model_name}' is available")
        except requests.exceptions.RequestException as e:
            raise ValueError(
                f"Cannot connect to Ollama at '{self.ollama_base_url}'. "
                f"Make sure Ollama is running. Error: {e}"
            )
    
    def _get_generator(self):
        """Get or create RAGAS testset generator."""
        if not RAGAS_AVAILABLE:
            raise ImportError("RAGAS is not installed. Install with: pip install ragas langchain langchain-community")
        if self.generator is None:
            llm = self._get_llm()
            embeddings = self._get_embeddings()
            self.generator = TestsetGenerator(llm=llm, embedding_model=embeddings)
        return self.generator
    
    def generate_qa_pairs_simple(
        self,
        documents: List[str],
        num_questions: int = 10
    ) -> List[Dict[str, str]]:
        """
        Generate QA pairs using simple LLM calls (no structured output parsing).
        More robust than RAGAS's structured output approach - works with any model.
        
        Args:
            documents: List of document chunks/texts
            num_questions: Number of QA pairs to generate
        
        Returns:
            List of dicts with 'question' and 'ground_truth' keys
        """
        import requests
        import random
        
        qa_pairs = []
        
        # Sample documents to generate questions from
        sampled_docs = random.sample(documents, min(num_questions, len(documents)))
        
        for i, doc in enumerate(sampled_docs):
            if i >= num_questions:
                break
                
            # Simple prompt - just ask for a question and answer
            prompt = f"""Based on the following document, generate one good question that can be answered from this text, and provide the answer.

Document:
{doc[:2000]}  # Limit document length

Please respond in this format:
Question: [your question here]
Answer: [the answer from the document]

Question:"""
            
            try:
                # Call Ollama directly (simple text, no structured output)
                response = requests.post(
                    f"{self.ollama_base_url}/api/generate",
                    json={
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7
                        }
                    },
                    timeout=60
                )
                response.raise_for_status()
                result = response.json()
                llm_response = result.get("response", "").strip()
                
                # Parse the response (simple text parsing)
                question = None
                answer = None
                
                # Try to extract question and answer
                if "Question:" in llm_response:
                    parts = llm_response.split("Question:")
                    if len(parts) > 1:
                        qa_part = parts[1]
                        if "Answer:" in qa_part:
                            q, a = qa_part.split("Answer:", 1)
                            question = q.strip()
                            answer = a.strip()
                        else:
                            question = qa_part.strip()
                            answer = doc[:200]  # Fallback: use first part of doc as answer
                elif "?" in llm_response:
                    # Fallback: if there's a question mark, use that as question
                    lines = llm_response.split("\n")
                    for line in lines:
                        if "?" in line:
                            question = line.strip()
                            answer = doc[:200]
                            break
                
                if question and answer:
                    qa_pairs.append({
                        "question": question,
                        "ground_truth": answer,
                        "contexts": [doc]
                    })
                else:
                    # Last resort: use document chunk as both question and answer
                    qa_pairs.append({
                        "question": doc[:100] + "?",
                        "ground_truth": doc[:300],
                        "contexts": [doc]
                    })
                    
            except Exception as e:
                print(f"WARNING: Failed to generate QA pair {i+1}: {e}")
                # Fallback: use document as question/answer
                qa_pairs.append({
                    "question": doc[:100] + "?",
                    "ground_truth": doc[:300],
                    "contexts": [doc]
                })
        
        return qa_pairs
    
    def generate_qa_pairs(
        self,
        documents: List[str],
        num_questions: int = 10,
        max_documents: int = 15,  # Reduced from 30 to avoid slow processing
        use_simple_generation: bool = True  # Use simple LLM calls instead of RAGAS structured output (more robust)
    ) -> List[Dict[str, str]]:
        """
        Generate QA pairs from documents using RAGAS.
        
        Args:
            documents: List of document chunks/texts
            num_questions: Number of QA pairs to generate
            max_documents: Maximum number of documents to process (to avoid slow processing)
        
        Returns:
            List of dicts with 'question' and 'ground_truth' keys
        """
        try:
            # Use simple generation if requested (more robust, works with any model)
            if use_simple_generation:
                print(f"Using simple QA generation (no structured output parsing) for {len(documents)} documents")
                return self.generate_qa_pairs_simple(documents, num_questions)
            
            # Verify Ollama connection and model before processing
            self._verify_ollama_setup()
            
            generator = self._get_generator()
            
            # Filter and merge documents that are too short (RAGAS requires at least 100 tokens)
            # Conservative estimate: 100 tokens ≈ 400-500 characters for English text
            # Using 400 characters as a safe threshold
            MIN_CHARS = 400
            # Maximum document size to prevent processing huge documents that cause timeouts
            # RAGAS can handle documents up to ~8000 tokens, so ~32000 chars is a safe limit
            # Using a larger max to merge more chunks together and reduce document count
            MAX_CHARS = 8000  # ~2000 tokens, good balance between size and processing speed
            
            # First, separate documents that already meet the requirement
            valid_docs = [doc for doc in documents if doc and len(doc.strip()) >= MIN_CHARS]
            short_docs = [doc.strip() for doc in documents if doc and len(doc.strip()) < MIN_CHARS]
            
            # Intelligently merge adjacent short chunks into groups that meet the minimum
            merged_docs = []
            if short_docs:
                current_group = []
                
                for doc in short_docs:
                    # Add doc to current group first
                    current_group.append(doc)
                    
                    # Calculate actual merged length (more accurate than estimation)
                    if len(current_group) > 1:
                        # Actually join to get real length
                        test_merged = "\n\n".join(current_group)
                        actual_length = len(test_merged)
                    else:
                        actual_length = len(doc)
                    
                    # Check if we should finalize this group
                    if actual_length >= MIN_CHARS:
                        # Group meets minimum, finalize it
                        merged_doc = "\n\n".join(current_group)
                        merged_docs.append(merged_doc)
                        # Start fresh group
                        current_group = []
                    elif actual_length >= MAX_CHARS:
                        # Group exceeds max, finalize it
                        merged_doc = "\n\n".join(current_group)
                        merged_docs.append(merged_doc)
                        current_group = []
                
                # Handle the last group if it wasn't finalized
                if current_group:
                    final_merged = "\n\n".join(current_group)
                    final_length = len(final_merged)
                    if final_length >= MIN_CHARS:
                        merged_docs.append(final_merged)
                    else:
                        # Last group is still too short - merge with previous if exists
                        if merged_docs:
                            # Merge last short group with the last merged doc
                            merged_docs[-1] = merged_docs[-1] + "\n\n" + final_merged
                        elif valid_docs:
                            # Merge with the last valid doc
                            valid_docs[-1] = valid_docs[-1] + "\n\n" + final_merged
                        else:
                            # No choice but to include it (better than failing)
                            merged_docs.append(final_merged)
            
            # Filter out any merged documents that are still too short (safety check)
            filtered_merged = [doc for doc in merged_docs if len(doc) >= MIN_CHARS]
            if len(filtered_merged) < len(merged_docs):
                print(f"WARNING: Filtered out {len(merged_docs) - len(filtered_merged)} merged documents that were still too short")
                # If we filtered some out, try to merge the short ones with others
                too_short = [doc for doc in merged_docs if len(doc) < MIN_CHARS]
                if too_short and filtered_merged:
                    # Merge all too-short docs with the last valid merged doc
                    filtered_merged[-1] = filtered_merged[-1] + "\n\n" + "\n\n".join(too_short)
                elif too_short and valid_docs:
                    # Merge with last valid doc
                    valid_docs[-1] = valid_docs[-1] + "\n\n" + "\n\n".join(too_short)
            merged_docs = filtered_merged
            
            # Combine valid docs and merged docs
            filtered_docs = valid_docs + merged_docs
            
            # Final safety check: ensure ALL documents meet minimum (filter out any that don't)
            final_docs = [doc for doc in filtered_docs if doc and len(doc.strip()) >= MIN_CHARS]
            
            if len(final_docs) == 0:
                total_length = sum(len(doc.strip()) for doc in documents if doc)
                raise ValueError(
                    f"All documents are too short for RAGAS (minimum ~400 characters required). "
                    f"Received {len(documents)} documents with total length {total_length} characters. "
                    f"Please use larger chunk sizes or provide longer documents."
                )
            
            if len(final_docs) < len(filtered_docs):
                print(f"WARNING: Filtered out {len(filtered_docs) - len(final_docs)} documents that didn't meet minimum length")
            
            if len(short_docs) > 0:
                avg_merged_size = sum(len(d) for d in final_docs) / len(final_docs) if final_docs else 0
                print(f"Merged {len(short_docs)} short chunks into {len(merged_docs)} merged documents")
            print(f"Using {len(final_docs)} documents for RAGAS (from {len(documents)} original chunks)")
            
            # Log document sizes for debugging
            doc_sizes = [len(d) for d in final_docs]
            if doc_sizes:
                print(f"Document sizes: min={min(doc_sizes)}, max={max(doc_sizes)}, avg={sum(doc_sizes)/len(doc_sizes):.0f}")
            
            # Limit number of documents to avoid slow processing (SummaryExtractor is expensive)
            original_count = len(final_docs)
            if len(final_docs) > max_documents:
                print(f"Limiting documents from {len(final_docs)} to {max_documents} for faster processing")
                # Sample evenly spaced documents to get good coverage
                import math
                step = len(final_docs) / max_documents
                indices = [int(i * step) for i in range(max_documents)]
                final_docs = [final_docs[i] for i in indices]
                print(f"Sampled {len(final_docs)} documents (from {original_count} original) for RAGAS processing")
            else:
                print(f"Using all {len(final_docs)} documents for RAGAS processing (within limit of {max_documents})")
            
            filtered_docs = final_docs
            
            # Convert documents to LangChain Document objects
            langchain_docs = [Document(page_content=doc) for doc in filtered_docs]
            
            # Generate testset using RAGAS with timeout protection
            # Note: RAGAS 0.3.9 uses testset_size (not test_size) and query_distribution (not distributions)
            print(f"DEBUG: Starting RAGAS generation with {len(langchain_docs)} documents, requesting {num_questions} questions")
            print(f"WARNING: RAGAS processing can take 5-10 minutes. CustomNodeFilter may take time if some nodes lack summaries.")
            
            import signal
            import threading
            
            # Timeout wrapper for RAGAS generation (10 minutes max)
            RAGAS_TIMEOUT = 600  # 10 minutes
            result_container = {'testset': None, 'error': None}
            
            def run_ragas():
                try:
                    # Pass None for transforms - RAGAS will use default_transforms which includes
                    # SummaryExtractor and CustomNodeFilter. These are slow but help with quality.
                    # If this is too slow, we could create minimal transforms without summaries.
                    result_container['testset'] = generator.generate_with_langchain_docs(
                        documents=langchain_docs,
                        testset_size=num_questions
                        # Note: transforms=None uses defaults. To skip SummaryExtractor, we'd need
                        # to create custom minimal transforms, but that's complex.
                    )
                except Exception as e:
                    result_container['error'] = e
            
            # Run RAGAS in a thread with timeout
            ragas_thread = threading.Thread(target=run_ragas, daemon=True)
            ragas_thread.start()
            ragas_thread.join(timeout=RAGAS_TIMEOUT)
            
            if ragas_thread.is_alive():
                print(f"ERROR: RAGAS generation timed out after {RAGAS_TIMEOUT} seconds")
                print(f"This usually happens when:")
                print(f"  1. Too many documents are being processed")
                print(f"  2. Ollama is slow or unresponsive")
                print(f"  3. CustomNodeFilter is stuck on nodes without summaries")
                raise TimeoutError(f"RAGAS generation timed out after {RAGAS_TIMEOUT} seconds. Try reducing the number of documents or check Ollama performance.")
            
            if result_container['error']:
                error = result_container['error']
                error_msg = str(error)
                error_type = type(error).__name__
                
                # Handle different types of errors
                if "404" in error_msg or "OllamaEndpointNotFoundError" in error_msg:
                    print(f"ERROR: Ollama 404 error during RAGAS generation. This usually means:")
                    print(f"  1. The model '{self.ollama_model}' is not installed in Ollama")
                    print(f"  2. Ollama is not running at '{self.ollama_base_url}'")
                    print(f"  3. The model name format is incorrect")
                    print(f"  Available models can be checked with: curl {self.ollama_base_url}/api/tags")
                    raise ValueError(f"Ollama model '{self.ollama_model}' not found or Ollama not accessible. Error: {error_msg}")
                elif "OutputParserException" in error_type or "OutputParserException" in error_msg or "StringIO" in error_msg or "validation error" in error_msg.lower():
                    print(f"ERROR: RAGAS output parsing error. This usually means:")
                    print(f"  1. Ollama model '{self.ollama_model}' is not compatible with RAGAS's structured output format")
                    print(f"  2. The model is returning JSON in a format RAGAS doesn't expect")
                    print(f"  3. RAGAS requires models that can follow structured output instructions precisely")
                    print(f"  Solutions:")
                    print(f"    - Try a different model: ollama pull llama3.2 (then set ragas_model='llama3.2')")
                    print(f"    - Use synthetic query generation instead (faster, no LLM required)")
                    print(f"    - The system will automatically fall back to synthetic queries")
                    print(f"  Error details: {error_msg[:500]}")
                    raise ValueError(
                        f"RAGAS output parsing failed with model '{self.ollama_model}'. "
                        f"This model may not be compatible with RAGAS's structured output requirements. "
                        f"The system will fall back to synthetic query generation. "
                        f"To fix: try a different model (e.g., llama3.2) or use synthetic queries. "
                        f"Error: {error_msg[:200]}"
                    )
                raise error
            
            testset = result_container['testset']
            if testset is None:
                raise RuntimeError("RAGAS generation completed but returned no result")
            
            # Convert to our format
            qa_pairs = []
            # RAGAS returns a Testset object - convert to pandas DataFrame
            try:
                df = testset.to_pandas()
                # RAGAS testset columns: user_input (question), reference (ground truth), reference_contexts (contexts)
                for _, row in df.iterrows():
                    question = str(row.get('user_input', ''))
                    ground_truth = str(row.get('reference', ''))
                    # reference_contexts might be a list of strings or list of Document objects
                    contexts = row.get('reference_contexts', [])
                    # Convert Document objects to strings if needed
                    if contexts and len(contexts) > 0:
                        contexts = [str(ctx.page_content) if hasattr(ctx, 'page_content') else str(ctx) for ctx in contexts]
                    
                    qa_pairs.append({
                        "question": question,
                        "ground_truth": ground_truth,
                        "contexts": contexts if isinstance(contexts, list) else [contexts]
                    })
            except Exception as e:
                print(f"Error parsing RAGAS testset: {e}")
                import traceback
                traceback.print_exc()
                raise ValueError(f"Could not parse RAGAS testset output: {e}")
            
            return qa_pairs
            
        except Exception as e:
            print(f"Error generating QA pairs with RAGAS: {e}")
            import traceback
            traceback.print_exc()
            # Fallback: return empty list or raise
            raise ValueError(f"Failed to generate QA pairs: {str(e)}")
    
    def generate_qa_pairs_from_chunks(
        self,
        chunks: List[str],
        num_questions: int = 10
    ) -> List[Tuple[str, List[int], Dict[int, float], str]]:
        """
        Generate QA pairs from chunks and return in format expected by retrieval benchmark.
        
        Args:
            chunks: List of text chunks
            num_questions: Number of QA pairs to generate
        
        Returns:
            List of tuples: (question, list of relevant chunk indices, dict of chunk_id -> relevance_score, ground_truth)
        """
        try:
            # Generate QA pairs using RAGAS
            qa_pairs = self.generate_qa_pairs(
                documents=chunks,
                num_questions=num_questions
            )
            
            # Convert to retrieval benchmark format
            # For each QA pair, we need to find which chunks are relevant
            formatted_queries = []
            
            for qa_pair in qa_pairs:
                question = qa_pair.get("question", "")
                ground_truth = qa_pair.get("ground_truth", "")
                contexts = qa_pair.get("contexts", [])
                
                # Find relevant chunks (chunks that match the contexts)
                relevant_chunk_indices = []
                relevance_scores = {}
                
                for i, chunk in enumerate(chunks):
                    # Check if this chunk appears in the contexts
                    for context in contexts:
                        if isinstance(context, str):
                            if chunk in context or context in chunk or chunk[:50] in context:
                                if i not in relevant_chunk_indices:
                                    relevant_chunk_indices.append(i)
                                    relevance_scores[i] = 1.0
                                break
                
                # If no exact matches, use semantic similarity (simplified)
                # For now, we'll mark all chunks as potentially relevant with lower scores
                if len(relevant_chunk_indices) == 0:
                    # Fallback: mark first few chunks as relevant (simple heuristic)
                    # In production, you'd use embedding similarity here
                    for i in range(min(3, len(chunks))):
                        relevant_chunk_indices.append(i)
                        relevance_scores[i] = 0.5
                
                formatted_queries.append((
                    question,
                    relevant_chunk_indices,
                    relevance_scores,
                    ground_truth  # Include ground_truth for RAGAS metrics
                ))
            
            return formatted_queries
            
        except Exception as e:
            print(f"Error in generate_qa_pairs_from_chunks: {e}")
            raise

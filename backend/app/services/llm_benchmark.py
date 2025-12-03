"""
LLM Benchmark Service

Handles benchmarking of Large Language Models (LLMs) for question-answering tasks.
Evaluates LLM performance using Multiple Choice Questions (MCQs) with retrieved context.
"""
import time
import os
from typing import List, Dict, Any, Optional
import torch
import numpy as np
from app.services.llm_metrics import LLMMetricsComputer


def _analyze_per_question_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze per-question results to identify patterns and failure modes.
    
    Args:
        results: List of detailed results for each question
        
    Returns:
        Dictionary with per-question analysis
    """
    if not results:
        return {}
    
    # Separate correct and incorrect answers
    correct_results = [r for r in results if r.get("is_correct", False)]
    incorrect_results = [r for r in results if not r.get("is_correct", False)]
    
    # Analyze semantic similarity distribution
    semantic_similarities = [r.get("semantic_similarity", 0.0) for r in results if r.get("semantic_similarity", 0.0) > 0]
    correct_similarities = [r.get("semantic_similarity", 0.0) for r in correct_results if r.get("semantic_similarity", 0.0) > 0]
    incorrect_similarities = [r.get("semantic_similarity", 0.0) for r in incorrect_results if r.get("semantic_similarity", 0.0) > 0]
    
    # Analyze faithfulness distribution
    faithfulness_scores = [r.get("faithfulness", 0.0) for r in results if r.get("faithfulness", 0.0) > 0]
    correct_faithfulness = [r.get("faithfulness", 0.0) for r in correct_results if r.get("faithfulness", 0.0) > 0]
    incorrect_faithfulness = [r.get("faithfulness", 0.0) for r in incorrect_results if r.get("faithfulness", 0.0) > 0]
    
    # Analyze latency distribution
    latencies = [r.get("latency_ms", 0.0) for r in results]
    correct_latencies = [r.get("latency_ms", 0.0) for r in correct_results]
    incorrect_latencies = [r.get("latency_ms", 0.0) for r in incorrect_results]
    
    # Analyze token usage
    tokens = [r.get("tokens_used", 0) for r in results]
    correct_tokens = [r.get("tokens_used", 0) for r in correct_results]
    incorrect_tokens = [r.get("tokens_used", 0) for r in incorrect_results]
    
    def _compute_stats(values: List[float]) -> Dict[str, float]:
        """Compute basic statistics for a list of values."""
        if not values:
            return {"mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
        import numpy as np
        return {
            "mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "std": float(np.std(values))
        }
    
    analysis = {
        "total_questions": len(results),
        "correct_count": len(correct_results),
        "incorrect_count": len(incorrect_results),
        "accuracy_by_metric": {
            "semantic_similarity": {
                "all": _compute_stats(semantic_similarities) if semantic_similarities else {},
                "correct": _compute_stats(correct_similarities) if correct_similarities else {},
                "incorrect": _compute_stats(incorrect_similarities) if incorrect_similarities else {}
            },
            "faithfulness": {
                "all": _compute_stats(faithfulness_scores) if faithfulness_scores else {},
                "correct": _compute_stats(correct_faithfulness) if correct_faithfulness else {},
                "incorrect": _compute_stats(incorrect_faithfulness) if incorrect_faithfulness else {}
            },
            "latency_ms": {
                "all": _compute_stats(latencies),
                "correct": _compute_stats(correct_latencies) if correct_latencies else {},
                "incorrect": _compute_stats(incorrect_latencies) if incorrect_latencies else {}
            },
            "tokens_used": {
                "all": _compute_stats(tokens),
                "correct": _compute_stats(correct_tokens) if correct_tokens else {},
                "incorrect": _compute_stats(incorrect_tokens) if incorrect_tokens else {}
            }
        },
        "failure_analysis": {
            "questions_with_low_similarity": [
                {
                    "question": r["question"][:100] + "..." if len(r.get("question", "")) > 100 else r.get("question", ""),
                    "similarity": r.get("semantic_similarity", 0.0),
                    "predicted": r.get("predicted_answer"),
                    "correct": r.get("correct_answer")
                }
                for r in incorrect_results
                if r.get("semantic_similarity", 0.0) > 0 and r.get("semantic_similarity", 0.0) < 0.5
            ],
            "questions_with_low_faithfulness": [
                {
                    "question": r["question"][:100] + "..." if len(r.get("question", "")) > 100 else r.get("question", ""),
                    "faithfulness": r.get("faithfulness", 0.0),
                    "predicted": r.get("predicted_answer"),
                    "correct": r.get("correct_answer")
                }
                for r in incorrect_results
                if r.get("faithfulness", 0.0) > 0 and r.get("faithfulness", 0.0) < 0.5
            ]
        }
    }
    
    return analysis


class LLMBenchmarkRunner:
    """
    Runs LLM benchmarks with multiple choice question evaluation.
    Tests different LLM configurations (temperature, top-p, etc.) and measures accuracy.
    """
    
    def __init__(
        self,
        ollama_model: Optional[str] = None,
        ollama_embedding_model: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434"
    ):
        """
        Initialize LLM clients.
        
        Args:
            ollama_model: Optional Ollama model name for RAGAS evaluation (e.g., "llama3.2")
            ollama_embedding_model: Optional Ollama embedding model for RAGAS (e.g., "nomic-embed-text")
            ollama_base_url: Ollama API base URL
        """
        self.openai_client = None
        self.anthropic_client = None
        self.hf_pipeline = None
        self.hf_tokenizer = None
        self.metrics_computer = LLMMetricsComputer(
            use_ragas=True,
            ollama_model=ollama_model,
            ollama_embedding_model=ollama_embedding_model,
            ollama_base_url=ollama_base_url
        )
    
    def generate_response(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 500,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        api_url: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate a response from an LLM.
        
        Args:
            provider: LLM provider ('openai', 'anthropic', 'local')
            model: Model name (e.g., 'gpt-4', 'claude-3-opus-20240229')
            system_prompt: System prompt
            user_prompt: User prompt
            temperature: Sampling temperature (0.0-2.0)
            top_p: Nucleus sampling parameter (0.0-1.0)
            max_tokens: Maximum tokens in response
            frequency_penalty: Frequency penalty (-2.0 to 2.0)
            presence_penalty: Presence penalty (-2.0 to 2.0)
            api_url: Optional API URL for local providers (overrides OLLAMA_URL env var)
        
        Returns:
            Dict with 'response', 'latency_ms', 'tokens_used'
        """
        start_time = time.time()
        
        try:
            if provider == "openai":
                # Lazy import OpenAI
                if self.openai_client is None:
                    try:
                        from openai import OpenAI
                        openai_key = os.getenv("OPENAI_API_KEY")
                        if not openai_key:
                            raise ValueError("OpenAI API key not configured")
                        self.openai_client = OpenAI(api_key=openai_key)
                    except ImportError:
                        raise ValueError("OpenAI library not installed. Install with: pip install openai")
                
                response = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                return {
                    "response": response.choices[0].message.content,
                    "latency_ms": latency_ms,
                    "tokens_used": response.usage.total_tokens,
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens
                }
            
            elif provider == "anthropic":
                # Lazy import Anthropic
                if self.anthropic_client is None:
                    try:
                        from anthropic import Anthropic
                        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
                        if not anthropic_key:
                            raise ValueError("Anthropic API key not configured")
                        self.anthropic_client = Anthropic(api_key=anthropic_key)
                    except ImportError:
                        raise ValueError("Anthropic library not installed. Install with: pip install anthropic")
                
                response = self.anthropic_client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_prompt}
                    ]
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                return {
                    "response": response.content[0].text,
                    "latency_ms": latency_ms,
                    "tokens_used": response.usage.input_tokens + response.usage.output_tokens,
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens
                }
            
            elif provider == "huggingface":
                # Load Hugging Face model on-demand
                if self.hf_pipeline is None or self.hf_pipeline.model.name_or_path != model:
                    print(f"Loading Hugging Face model: {model}")
                    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
                    
                    # Clear previous model from memory
                    if self.hf_pipeline is not None:
                        del self.hf_pipeline
                        del self.hf_tokenizer
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    
                    # Load tokenizer and model
                    self.hf_tokenizer = AutoTokenizer.from_pretrained(model)
                    hf_model = AutoModelForCausalLM.from_pretrained(
                        model,
                        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                        device_map="auto" if torch.cuda.is_available() else None,
                        trust_remote_code=True
                    )
                    
                    # Create text generation pipeline
                    self.hf_pipeline = pipeline(
                        "text-generation",
                        model=hf_model,
                        tokenizer=self.hf_tokenizer,
                        device_map="auto" if torch.cuda.is_available() else None
                    )
                    print(f"✓ Loaded {model}")
                
                # For smaller models like phi-2, use an extremely simple prompt format
                # Just the question and options, no complex instructions
                if "phi" in model.lower():
                    # Minimal format for Phi models
                    full_prompt = f"{user_prompt}\nAnswer:"
                else:
                    # Standard instruction format for better models
                    full_prompt = f"### Instruction:\n{system_prompt}\n\n### Input:\n{user_prompt}\n\n### Response:\n"
                
                # Generate response
                outputs = self.hf_pipeline(
                    full_prompt,
                    max_new_tokens=50,  # Limit to prevent rambling
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    return_full_text=False,
                    pad_token_id=self.hf_tokenizer.eos_token_id
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                response_text = outputs[0]['generated_text']
                
                # Estimate tokens (rough approximation)
                prompt_tokens = len(self.hf_tokenizer.encode(full_prompt))
                completion_tokens = len(self.hf_tokenizer.encode(response_text))
                
                return {
                    "response": response_text,
                    "latency_ms": latency_ms,
                    "tokens_used": prompt_tokens + completion_tokens,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens
                }
            
            elif provider == "local":
                # Support for local LLM servers (Ollama, LM Studio, etc.)
                import requests
                
                # Use provided URL, or env var, or default to Ollama
                ollama_url = api_url or os.getenv("OLLAMA_URL", "http://localhost:11434")
                
                # Construct prompt
                full_prompt = f"{system_prompt}\n\n{user_prompt}"
                
                # Call Ollama API with longer timeout
                try:
                    print(f"DEBUG: Calling Ollama at {ollama_url} with model {model}")
                    response = requests.post(
                        f"{ollama_url}/api/generate",
                        json={
                            "model": model,
                            "prompt": full_prompt,
                            "stream": False,
                            "options": {
                                "temperature": temperature,
                                "top_p": top_p,
                                "num_predict": max_tokens if max_tokens else 100
                            }
                        },
                        timeout=300  # Increased to 5 minutes for first-time model loads
                    )
                    response.raise_for_status()
                    result = response.json()
                    
                    latency_ms = (time.time() - start_time) * 1000
                    
                    response_text = result.get("response", "")
                    print(f"DEBUG: Ollama response length: {len(response_text)}")
                    
                    return {
                        "response": response_text,
                        "latency_ms": latency_ms,
                        "tokens_used": result.get("eval_count", 0) + result.get("prompt_eval_count", 0),
                        "prompt_tokens": result.get("prompt_eval_count", 0),
                        "completion_tokens": result.get("eval_count", 0)
                    }
                except requests.exceptions.Timeout:
                    raise ValueError(f"Ollama request timed out after 300 seconds. The model '{model}' may be too large or Ollama may be overloaded. Try a smaller model or reduce max_tokens.")
                except requests.exceptions.ConnectionError:
                    raise ValueError(f"Cannot connect to Ollama at {ollama_url}. Make sure Ollama is running with 'ollama serve'")
                except requests.exceptions.RequestException as e:
                    raise ValueError(f"Ollama API error: {str(e)}")
            
            else:
                raise ValueError(f"Unsupported provider: {provider}")
        
        except Exception as e:
            return {
                "response": None,
                "error": str(e),
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": 0
            }
    
    def extract_answer_choice(self, response: str) -> Optional[str]:
        """
        Extract the answer choice (A, B, C, or D) from LLM response.
        
        Args:
            response: LLM response text
        
        Returns:
            The answer choice letter (A, B, C, or D) or None if not found
        """
        if not response:
            return None
        
        response_upper = response.upper()
        
        # Look for explicit answer patterns
        patterns = [
            "ANSWER IS ",
            "ANSWER: ",
            "THE ANSWER IS ",
            "THE CORRECT ANSWER IS ",
            "I CHOOSE ",
            "MY ANSWER IS "
        ]
        
        for pattern in patterns:
            if pattern in response_upper:
                idx = response_upper.index(pattern) + len(pattern)
                # Get the next character after the pattern
                remaining = response_upper[idx:].strip()
                if remaining and remaining[0] in ['A', 'B', 'C', 'D']:
                    return remaining[0]
        
        # Look for standalone A), B), C), D) or (A), (B), (C), (D)
        for choice in ['A', 'B', 'C', 'D']:
            if f"{choice})" in response_upper or f"({choice})" in response_upper:
                # Check if it's at the start or preceded by whitespace
                for marker in [f"{choice})", f"({choice})"]:
                    idx = response_upper.find(marker)
                    if idx != -1 and (idx == 0 or response_upper[idx-1].isspace()):
                        return choice
        
        # Fallback: look for first occurrence of A, B, C, or D
        for char in response_upper:
            if char in ['A', 'B', 'C', 'D']:
                return char
        
        return None
    
    def evaluate_mcq(
        self,
        mcq_questions: List[Dict[str, Any]],
        retrieved_contexts: Dict[str, List[str]],
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt_template: str,
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 500,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        api_url: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate LLM on multiple choice questions.
        
        Args:
            mcq_questions: List of MCQ dicts with 'question', 'options', 'correct_answer', 'explanation'
            retrieved_contexts: Dict mapping question to list of retrieved context chunks
            provider: LLM provider
            model: Model name
            system_prompt: System prompt
            user_prompt_template: User prompt template with {context} and {question} and {options}
            temperature: Sampling temperature
            top_p: Nucleus sampling
            max_tokens: Max response tokens
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
            api_url: Optional API URL for local providers
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
        
        Returns:
            Dict with metrics: accuracy, total_questions, correct_answers, avg_latency_ms, total_tokens
        """
        results = []
        total_correct = 0
        total_latency = 0
        total_tokens = 0
        
        for idx, mcq in enumerate(mcq_questions):
            question = mcq["question"]
            options = mcq.get("options", [])  # List of strings (may be empty for open-ended Q/A)
            correct_answer_idx = mcq.get("correct_answer", 0)  # Index 0-3 for A-D (not used for open-ended)
            ground_truth = mcq.get("ground_truth", "")  # Ground truth answer (for open-ended Q/A)
            ragas_contexts = mcq.get("contexts", [])  # Contexts from RAGAS (if available)
            
            # Determine if this is MCQ or open-ended Q/A
            is_mcq = len(options) > 0
            is_open_ended = not is_mcq and ground_truth
            
            if is_mcq:
                correct_choice = chr(65 + correct_answer_idx)  # Convert 0->A, 1->B, etc.
                correct_option_text = options[correct_answer_idx]  # Ground truth text
            else:
                correct_choice = None
                correct_option_text = ground_truth  # Use ground_truth for open-ended Q/A
            
            # Get retrieved context (prefer RAGAS contexts if available, otherwise use retrieved_contexts)
            if ragas_contexts:
                context_chunks = ragas_contexts
            else:
                context_chunks = retrieved_contexts.get(question, [])
            
            context = "\n\n".join(context_chunks) if context_chunks else "No context available."
            
            # Fill in prompt template
            user_prompt = user_prompt_template.replace("{context}", context)
            user_prompt = user_prompt.replace("{question}", question)
            
            if is_mcq:
                # Format options as A) option1\nB) option2\n...
                options_text = "\n".join([f"{chr(65 + i)}) {opt}" for i, opt in enumerate(options)])
                user_prompt = user_prompt.replace("{options}", options_text)
            else:
                # For open-ended Q/A, remove {options} placeholder or replace with empty
                user_prompt = user_prompt.replace("{options}", "")
            
            # Generate response
            gen_result = self.generate_response(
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
            
            # Extract answer
            llm_response = gen_result.get("response", "")
            
            # Check for generation errors
            if gen_result.get("error"):
                print(f"ERROR generating response: {gen_result.get('error')}")
                predicted_choice = None
                is_correct = False
            elif not llm_response:
                print(f"WARNING: Empty response from LLM")
                predicted_choice = None
                is_correct = False
            else:
                if is_mcq:
                    # For MCQ, extract answer choice (A, B, C, D)
                    predicted_choice = self.extract_answer_choice(llm_response)
                    is_correct = predicted_choice == correct_choice
                else:
                    # For open-ended Q/A, we'll use semantic similarity instead of exact match
                    predicted_choice = llm_response  # Store full response
                    # is_correct will be determined by semantic similarity threshold later
                    is_correct = False  # Will be updated based on semantic similarity
            
            # Only count MCQ as correct here (open-ended will be counted after semantic similarity check)
            if is_correct and is_mcq:
                total_correct += 1
            
            total_latency += gen_result.get("latency_ms", 0)
            total_tokens += gen_result.get("tokens_used", 0)
            
            # Store preliminary results (metrics will be added after batched RAGAS evaluation)
            results.append({
                "question": question,
                "correct_answer": correct_choice if is_mcq else correct_option_text,  # Store choice for MCQ, text for open-ended
                "predicted_answer": predicted_choice,
                "is_correct": is_correct,
                "llm_response": llm_response,
                "latency_ms": gen_result.get("latency_ms", 0),
                "tokens_used": gen_result.get("tokens_used", 0),
                "semantic_similarity": 0.0,
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "error": gen_result.get("error"),
                "is_mcq": is_mcq,  # Track format type
                # Store data needed for RAGAS evaluation
                "_ground_truth": correct_option_text,
                "_context": context if context != "No context available." else None
            })
        
        # Batch RAGAS evaluation for all questions at once (much more efficient)
        print(f"\n{'='*80}")
        print(f"Computing RAGAS metrics for {len(results)} questions (batched)...")
        print(f"{'='*80}\n")
        
        # Collect data for batched RAGAS evaluation
        ragas_questions = []
        ragas_answers = []
        ragas_contexts = []
        ragas_ground_truths = []
        ragas_result_indices = []  # Track which result index each RAGAS entry corresponds to
        
        for result_idx, result in enumerate(results):
            if result.get("error") or not result.get("llm_response"):
                continue  # Skip questions with errors or empty responses
            
            question = result["question"]
            llm_answer = result["llm_response"]
            ground_truth = result.get("_ground_truth")
            context = result.get("_context")
            
            if context is None:
                continue  # Skip if no context available
            
            # Convert context to list format if needed
            if isinstance(context, str):
                context_list = [context]
            elif isinstance(context, list):
                context_list = context
            else:
                continue
            
            ragas_questions.append(question)
            ragas_answers.append(llm_answer)
            ragas_contexts.append(context_list)
            ragas_ground_truths.append(ground_truth)
            ragas_result_indices.append(result_idx)
        
        # Batch evaluate with RAGAS if we have questions to evaluate
        if ragas_questions and self.metrics_computer.use_ragas:
            try:
                from ragas import evaluate
                from ragas.metrics import faithfulness, answer_relevancy, answer_similarity
                from datasets import Dataset
                
                # Prepare batched data for RAGAS
                data_dict = {
                    "question": ragas_questions,
                    "answer": ragas_answers,
                    "contexts": ragas_contexts,
                    "ground_truth": ragas_ground_truths
                }
                
                dataset = Dataset.from_dict(data_dict)
                
                # Compute all LLM metrics
                eval_kwargs = {"metrics": [faithfulness, answer_relevancy, answer_similarity]}
                if self.metrics_computer.ragas_llm:
                    eval_kwargs["llm"] = self.metrics_computer.ragas_llm
                if self.metrics_computer.ragas_embeddings:
                    eval_kwargs["embeddings"] = self.metrics_computer.ragas_embeddings
                
                # Add RunConfig with timeout and single worker for stability
                from ragas.run_config import RunConfig
                run_config = RunConfig(
                    timeout=600,  # 10 minutes per operation
                    max_retries=3,
                    max_wait=30,
                    max_workers=1  # Use single worker to avoid parallel parsing errors
                )
                eval_kwargs["run_config"] = run_config
                
                print(f"Evaluating {len(ragas_questions)} questions with RAGAS (batched)...")
                ragas_result = evaluate(dataset, **eval_kwargs)
                
                # Extract per-question scores from RAGAS results
                try:
                    if hasattr(ragas_result, 'to_pandas'):
                        df = ragas_result.to_pandas()
                        # Extract per-question scores
                        for i, result_idx in enumerate(ragas_result_indices):
                            if i < len(df):
                                # Get scores for this question
                                if 'faithfulness' in df.columns:
                                    faithfulness_score = df.iloc[i]['faithfulness']
                                    if faithfulness_score is not None and not np.isnan(faithfulness_score):
                                        results[result_idx]['faithfulness'] = float(faithfulness_score)
                                
                                if 'answer_relevancy' in df.columns:
                                    relevancy_score = df.iloc[i]['answer_relevancy']
                                    if relevancy_score is not None and not np.isnan(relevancy_score):
                                        results[result_idx]['answer_relevancy'] = float(relevancy_score)
                                
                                if 'answer_similarity' in df.columns:
                                    similarity_score = df.iloc[i]['answer_similarity']
                                    if similarity_score is not None and not np.isnan(similarity_score):
                                        results[result_idx]['semantic_similarity'] = float(similarity_score)
                    else:
                        # Fallback: Try to access as dict/array
                        faithfulness_scores = ragas_result.get('faithfulness') if hasattr(ragas_result, 'get') else ragas_result['faithfulness']
                        relevancy_scores = ragas_result.get('answer_relevancy') if hasattr(ragas_result, 'get') else ragas_result['answer_relevancy']
                        similarity_scores = ragas_result.get('answer_similarity') if hasattr(ragas_result, 'get') else ragas_result['answer_similarity']
                        
                        # Check if it's an array (per-query) or scalar (average)
                        if isinstance(faithfulness_scores, (list, np.ndarray)):
                            for i, result_idx in enumerate(ragas_result_indices):
                                if i < len(faithfulness_scores) and faithfulness_scores[i] is not None:
                                    results[result_idx]['faithfulness'] = float(faithfulness_scores[i])
                                if i < len(relevancy_scores) and relevancy_scores[i] is not None:
                                    results[result_idx]['answer_relevancy'] = float(relevancy_scores[i])
                                if i < len(similarity_scores) and similarity_scores[i] is not None:
                                    results[result_idx]['semantic_similarity'] = float(similarity_scores[i])
                
                except (KeyError, TypeError, AttributeError, IndexError) as e:
                    print(f"WARNING: Failed to extract RAGAS scores from batched result: {e}")
                    import traceback
                    traceback.print_exc()
            
            except Exception as e:
                error_msg = str(e)
                # Check if it's a parsing error (common with Ollama models)
                is_parsing_error = (
                    "fix_output_format" in error_msg or 
                    "OutputParserException" in error_msg or 
                    "RagasOutputParserException" in error_msg or 
                    "failed to parse" in error_msg.lower() or
                    "StringIO" in error_msg or
                    "validation error" in error_msg.lower() or
                    "Field required" in error_msg or
                    "Pydantic" in error_msg or
                    "Exception raised in Job" in error_msg or
                    "Job[" in error_msg
                )
                
                if is_parsing_error:
                    print(f"\n{'='*80}")
                    print(f"WARNING: RAGAS encountered parsing errors (common with some Ollama models).")
                    print(f"{'='*80}")
                    print(f"   Error type: LLM structured output parsing failure")
                    print(f"   Error details: {error_msg[:300]}...")
                    print(f"   Impact: Falling back to custom metric implementations.")
                    print(f"   Tip: Try using 'llama3.2' or 'llama3.1' model for better structured output support.")
                    print(f"{'='*80}\n")
                else:
                    print(f"WARNING: Failed to compute batched RAGAS metrics: {e}")
                    import traceback
                    traceback.print_exc()
                
                # Fallback: Compute metrics individually (slower but more resilient)
                print("Falling back to per-question RAGAS evaluation...")
                for result_idx, result in enumerate(results):
                    if result.get("error") or not result.get("llm_response"):
                        continue
                    
                    try:
                        all_metrics = self.metrics_computer.compute_all_metrics(
                            llm_answer=result["llm_response"],
                            ground_truth=result.get("_ground_truth"),
                            context=result.get("_context"),
                            question=result["question"]
                        )
                        
                        results[result_idx]['semantic_similarity'] = all_metrics.get('semantic_similarity', 0.0) or all_metrics.get('answer_similarity', 0.0)
                        results[result_idx]['faithfulness'] = all_metrics.get('faithfulness', 0.0)
                        results[result_idx]['answer_relevancy'] = all_metrics.get('answer_relevancy', 0.0)
                    except Exception as e:
                        print(f"WARNING: Failed to compute metrics for question {result_idx+1}: {e}")
        
        # For open-ended Q/A, update is_correct based on semantic similarity threshold
        # Use a threshold of 0.7 for semantic similarity to consider it "correct"
        for result in results:
            if not result.get("is_mcq", True) and result.get("semantic_similarity", 0) > 0:
                # For open-ended Q/A, use semantic similarity threshold
                similarity_threshold = 0.7
                if result.get("semantic_similarity", 0) >= similarity_threshold:
                    result["is_correct"] = True
                    total_correct += 1
        
        # Clean up temporary fields
        for result in results:
            result.pop("_ground_truth", None)
            result.pop("_context", None)
            is_mcq_format = result.pop("is_mcq", True)  # Remove internal flag
        
        # Print per-question results with metrics
        print(f"\n{'='*80}")
        print(f"📊 QUESTION-BY-QUESTION RESULTS:")
        print(f"{'='*80}")
        for idx, result in enumerate(results):
            status = "✓ CORRECT" if result.get("is_correct") else "✗ WRONG"
            print(f"\n[Q{idx+1}/{len(results)}] {status}")
            print(f"  ❓ Question: {result['question'][:150]}{'...' if len(result['question']) > 150 else ''}")
            # Check if it's MCQ format (short answer) or open-ended (long answer)
            correct_ans = str(result.get('correct_answer', ''))
            if len(correct_ans) <= 5 and correct_ans in ['A', 'B', 'C', 'D']:
                print(f"  ✅ Correct: {result['correct_answer']}, Predicted: {result['predicted_answer']}")
            else:
                print(f"  ✅ Correct Answer: {correct_ans[:100]}{'...' if len(correct_ans) > 100 else ''}")
                pred_ans = str(result.get('predicted_answer', ''))
                print(f"  📝 Predicted: {pred_ans[:100]}{'...' if len(pred_ans) > 100 else ''}")
            if result.get('semantic_similarity', 0) > 0:
                print(f"  📊 Semantic Similarity: {result['semantic_similarity']:.3f}")
            if result.get('faithfulness', 0) > 0:
                print(f"  📊 Faithfulness: {result['faithfulness']:.3f}")
            if result.get('answer_relevancy', 0) > 0:
                print(f"  📊 Answer Relevancy: {result['answer_relevancy']:.3f}")
        print(f"\n{'='*80}\n")
        
        total_questions = len(mcq_questions)
        accuracy = (total_correct / total_questions) if total_questions > 0 else 0
        avg_latency = total_latency / total_questions if total_questions > 0 else 0
        
        # Compute averages from results (after RAGAS evaluation)
        semantic_similarities = [r.get('semantic_similarity', 0.0) for r in results if r.get('semantic_similarity', 0.0) > 0]
        faithfulness_scores = [r.get('faithfulness', 0.0) for r in results if r.get('faithfulness', 0.0) > 0]
        relevancy_scores = [r.get('answer_relevancy', 0.0) for r in results if r.get('answer_relevancy', 0.0) > 0]
        
        avg_semantic_similarity = np.mean(semantic_similarities) if semantic_similarities else 0.0
        avg_faithfulness = np.mean(faithfulness_scores) if faithfulness_scores else 0.0
        avg_answer_relevancy = np.mean(relevancy_scores) if relevancy_scores else 0.0
        
        # Per-question analysis
        per_question_analysis = _analyze_per_question_results(results)
        
        # Compute confidence calibration metrics
        from app.services.llm_metrics import compute_confidence_calibration
        calibration_metrics = compute_confidence_calibration(results)
        
        return {
            "accuracy": accuracy,
            "total_questions": total_questions,
            "correct_answers": total_correct,
            "incorrect_answers": total_questions - total_correct,
            "avg_latency_ms": avg_latency,
            "total_latency_ms": total_latency,
            "total_tokens": total_tokens,
            "avg_tokens_per_question": total_tokens / total_questions if total_questions > 0 else 0,
            "avg_semantic_similarity": float(avg_semantic_similarity),
            "avg_faithfulness": float(avg_faithfulness),
            "avg_answer_relevancy": float(avg_answer_relevancy),
            "calibration_metrics": calibration_metrics,
            "per_question_analysis": per_question_analysis,
            "detailed_results": results
        }
    
    def cleanup(self):
        """Clean up GPU memory and model resources."""
        import gc
        
        print("Cleaning up LLM benchmark resources...")
        
        if self.hf_pipeline is not None:
            del self.hf_pipeline
            self.hf_pipeline = None
        
        if self.hf_tokenizer is not None:
            del self.hf_tokenizer
            self.hf_tokenizer = None
        
        if self.metrics_computer is not None:
            self.metrics_computer.cleanup()
            self.metrics_computer = None
        
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("✓ GPU memory cleared")
    
    def run_benchmark(
        self,
        mcq_questions: List[Dict[str, Any]],
        retrieved_contexts: Dict[str, List[str]],
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt_template: str,
        temperature_values: List[float],
        top_p_values: List[float],
        max_tokens: int = 500,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        api_url: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run full LLM benchmark across parameter grid.
        
        Args:
            mcq_questions: List of MCQ questions
            retrieved_contexts: Retrieved context for each question
            provider: LLM provider
            model: Model name
            system_prompt: System prompt
            user_prompt_template: User prompt template
            temperature_values: List of temperature values to test
            top_p_values: List of top-p values to test
            max_tokens: Max tokens
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
            api_url: Optional API URL for local providers
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
        
        Returns:
            Dict with all run results and best configuration
        """
        print(f"Starting LLM benchmark with {len(mcq_questions)} questions")
        print(f"Temperature values: {temperature_values}")
        print(f"Top-p values: {top_p_values}")
        
        all_results = []
        best_result = None
        best_quality_score = 0.0
        
        # Import quality score aggregation function
        from app.services.llm_metrics import aggregate_llm_quality_score
        
        total_runs = len(temperature_values) * len(top_p_values)
        current_run = 0
        
        for temp in temperature_values:
            for top_p in top_p_values:
                current_run += 1
                print(f"Running configuration {current_run}/{total_runs}: temp={temp}, top_p={top_p}")
                
                try:
                    result = self.evaluate_mcq(
                        mcq_questions=mcq_questions,
                        retrieved_contexts=retrieved_contexts,
                        provider=provider,
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt_template=user_prompt_template,
                        temperature=temp,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        frequency_penalty=frequency_penalty,
                        presence_penalty=presence_penalty,
                        api_url=api_url
                    )
                    
                    result["config"] = {
                        "temperature": temp,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "frequency_penalty": frequency_penalty,
                        "presence_penalty": presence_penalty
                    }
                    
                    # Compute composite quality score for this configuration
                    config_metrics = {
                        'accuracy': result.get('accuracy', 0),
                        'avg_semantic_similarity': result.get('avg_semantic_similarity', 0),
                        'avg_faithfulness': result.get('avg_faithfulness', 0),
                        'avg_answer_relevancy': result.get('avg_answer_relevancy', 0)
                    }
                    print(f"  DEBUG: Computing quality score for config {current_run}/{total_runs}")
                    print(f"  DEBUG: Config metrics: {config_metrics}")
                    quality_score = aggregate_llm_quality_score(config_metrics)
                    result["quality_score"] = quality_score
                    print(f"  DEBUG: Computed quality_score: {quality_score:.2f}%, added to result")
                    print(f"  DEBUG: result keys after adding quality_score: {list(result.keys())[:10]}...")
                    
                    all_results.append(result)
                    
                    # Track best result based on composite quality score (not just accuracy)
                    if quality_score > best_quality_score:
                        best_quality_score = quality_score
                        best_result = result
                        print(f"  → New best configuration! Quality Score: {quality_score:.2f}/100 (Accuracy: {result.get('accuracy', 0)*100:.1f}%)")
                        print(f"  DEBUG: best_result now has quality_score: {'quality_score' in best_result}, value: {best_result.get('quality_score', 'NOT FOUND')}")
                        
                except Exception as e:
                    print(f"ERROR in configuration {current_run}: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    # Add error result so we can track what failed
                    all_results.append({
                        "config": {
                            "temperature": temp,
                            "top_p": top_p,
                            "max_tokens": max_tokens,
                            "frequency_penalty": frequency_penalty,
                            "presence_penalty": presence_penalty
                        },
                        "error": str(e),
                        "accuracy": 0,
                        "total_questions": 0,
                        "correct_answers": 0
                    })
                    # Continue with next configuration
                    continue
        
        print(f"Benchmark complete: {len(all_results)} configurations tested")
        print(f"Best quality score: {best_quality_score:.2f}/100")
        if best_result:
            print(f"Best result accuracy: {best_result.get('accuracy', 0)*100:.1f}%")
        print(f"Best result: {best_result is not None}")
        
        # If all configs had 0 quality score, still return the first one as "best"
        if best_result is None and all_results:
            print("WARNING: All configurations achieved 0% quality score, using first config as 'best'")
            best_result = all_results[0]
            # Check if there were errors
            if all_results[0].get('detailed_results'):
                first_error = all_results[0]['detailed_results'][0].get('error')
                if first_error:
                    print(f"ERROR: All questions failed with error: {first_error}")
        
        # Clean up resources after benchmark completion
        self.cleanup()
        
        # Ensure best_result has quality_score
        if best_result and 'quality_score' not in best_result:
            print(f"WARNING: best_result missing quality_score! Recalculating...")
            config_metrics = {
                'accuracy': best_result.get('accuracy', 0),
                'avg_semantic_similarity': best_result.get('avg_semantic_similarity', 0),
                'avg_faithfulness': best_result.get('avg_faithfulness', 0),
                'avg_answer_relevancy': best_result.get('avg_answer_relevancy', 0)
            }
            from app.services.llm_metrics import aggregate_llm_quality_score
            best_result['quality_score'] = aggregate_llm_quality_score(config_metrics)
            print(f"WARNING: Recalculated quality_score: {best_result['quality_score']:.2f}%")
        
        print(f"DEBUG: Final best_result has quality_score: {'quality_score' in best_result if best_result else 'N/A'}")
        if best_result and 'quality_score' in best_result:
            print(f"DEBUG: Final best_result quality_score value: {best_result['quality_score']:.2f}%")
        
        result_dict = {
            "all_results": all_results,
            "best_result": best_result,
            "total_configurations": total_runs,
            "provider": provider,
            "model": model
        }
        
        print(f"Returning result with keys: {result_dict.keys()}")
        if best_result:
            print(f"DEBUG: best_result keys in result_dict: {list(best_result.keys())}")
        return result_dict

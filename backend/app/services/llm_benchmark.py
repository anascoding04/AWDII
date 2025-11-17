"""
LLM Benchmark Service

Handles benchmarking of Large Language Models (LLMs) for question-answering tasks.
Evaluates LLM performance using Multiple Choice Questions (MCQs) with retrieved context.
"""
import time
import os
from typing import List, Dict, Any, Optional
import torch


class LLMBenchmarkRunner:
    """
    Runs LLM benchmarks with multiple choice question evaluation.
    Tests different LLM configurations (temperature, top-p, etc.) and measures accuracy.
    """
    
    def __init__(self):
        """Initialize LLM clients."""
        self.openai_client = None
        self.anthropic_client = None
        self.hf_pipeline = None
        self.hf_tokenizer = None
    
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
            options = mcq["options"]  # List of strings
            correct_answer_idx = mcq["correct_answer"]  # Index 0-3 for A-D
            correct_choice = chr(65 + correct_answer_idx)  # Convert 0->A, 1->B, etc.
            
            # Get retrieved context
            context_chunks = retrieved_contexts.get(question, [])
            context = "\n\n".join(context_chunks) if context_chunks else "No context available."
            
            # Format options as A) option1\nB) option2\n...
            options_text = "\n".join([f"{chr(65 + i)}) {opt}" for i, opt in enumerate(options)])
            
            # Fill in prompt template
            user_prompt = user_prompt_template.replace("{context}", context)
            user_prompt = user_prompt.replace("{question}", question)
            user_prompt = user_prompt.replace("{options}", options_text)
            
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
            
            # Extract answer choice
            llm_response = gen_result.get("response", "")
            
            # Check for generation errors
            if gen_result.get("error"):
                print(f"ERROR generating response: {gen_result.get('error')}")
                predicted_choice = None
            elif not llm_response:
                print(f"WARNING: Empty response from LLM")
                predicted_choice = None
            else:
                predicted_choice = self.extract_answer_choice(llm_response)
            
            is_correct = predicted_choice == correct_choice
            
            # Debug logging for all questions
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            print(f"DEBUG: Q{idx+1}: {question[:60]}...")
            print(f"DEBUG: Response: {llm_response[:150] if llm_response else 'EMPTY'}...")
            print(f"DEBUG: Predicted: {predicted_choice}, Correct: {correct_choice} [{status}]")
            print()  # Blank line for readability
            
            if is_correct:
                total_correct += 1
            
            total_latency += gen_result.get("latency_ms", 0)
            total_tokens += gen_result.get("tokens_used", 0)
            
            results.append({
                "question": question,
                "correct_answer": correct_choice,
                "predicted_answer": predicted_choice,
                "is_correct": is_correct,
                "llm_response": llm_response,
                "latency_ms": gen_result.get("latency_ms", 0),
                "tokens_used": gen_result.get("tokens_used", 0),
                "error": gen_result.get("error")
            })
        
        total_questions = len(mcq_questions)
        accuracy = (total_correct / total_questions) if total_questions > 0 else 0
        avg_latency = total_latency / total_questions if total_questions > 0 else 0
        
        return {
            "accuracy": accuracy,
            "total_questions": total_questions,
            "correct_answers": total_correct,
            "incorrect_answers": total_questions - total_correct,
            "avg_latency_ms": avg_latency,
            "total_latency_ms": total_latency,
            "total_tokens": total_tokens,
            "avg_tokens_per_question": total_tokens / total_questions if total_questions > 0 else 0,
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
        best_accuracy = 0
        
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
                    
                    all_results.append(result)
                    
                    # Track best result
                    if result["accuracy"] > best_accuracy:
                        best_accuracy = result["accuracy"]
                        best_result = result
                        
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
        print(f"Best accuracy: {best_accuracy}")
        print(f"Best result: {best_result is not None}")
        
        # If all configs had 0 accuracy, still return the first one as "best"
        if best_result is None and all_results:
            print("WARNING: All configurations achieved 0% accuracy, using first config as 'best'")
            best_result = all_results[0]
            # Check if there were errors
            if all_results[0].get('detailed_results'):
                first_error = all_results[0]['detailed_results'][0].get('error')
                if first_error:
                    print(f"ERROR: All questions failed with error: {first_error}")
        
        # Clean up resources after benchmark completion
        self.cleanup()
        
        result_dict = {
            "all_results": all_results,
            "best_result": best_result,
            "total_configurations": total_runs,
            "provider": provider,
            "model": model
        }
        
        print(f"Returning result with keys: {result_dict.keys()}")
        return result_dict

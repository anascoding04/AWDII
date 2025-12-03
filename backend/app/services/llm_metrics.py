"""
LLM Quality Metrics

Computes metrics to evaluate LLM response quality using RAGAS (standardized metrics):
- faithfulness: Whether the LLM answer is supported by the retrieved context (RAGAS NLI-based)
- answer_relevancy: How relevant is the answer to the question (RAGAS)
- answer_similarity: Semantic similarity between answer and ground truth (RAGAS)
- context_precision: How precise is the retrieved context (RAGAS)
- context_recall: How much of the relevant context was retrieved (RAGAS)

Falls back to custom implementations if RAGAS is not available.
"""
from typing import List, Dict, Optional, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Try to import RAGAS evaluation metrics
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        answer_similarity,
        context_precision,
        context_recall
    )
    from datasets import Dataset
    RAGAS_EVAL_AVAILABLE = True
except ImportError:
    RAGAS_EVAL_AVAILABLE = False
    print("WARNING: RAGAS evaluation metrics not available. Install with: pip install ragas datasets")


class LLMMetricsComputer:
    """
    Computes quality metrics for LLM responses using RAGAS (standardized metrics).
    Falls back to custom implementations if RAGAS is not available.
    """
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_ragas: bool = True,
        ollama_model: Optional[str] = None,
        ollama_embedding_model: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434"
    ):
        """
        Initialize the metrics computer.
        
        Args:
            model_name: HuggingFace model name for sentence embeddings (fallback only)
            use_ragas: Whether to use RAGAS metrics (True) or custom implementations (False)
            ollama_model: Optional Ollama model name for RAGAS LLM (e.g., "mistral")
            ollama_embedding_model: Optional Ollama embedding model for RAGAS (e.g., "nomic-embed-text")
            ollama_base_url: Ollama API base URL
        """
        self.model_name = model_name
        self.use_ragas = use_ragas and RAGAS_EVAL_AVAILABLE
        self.similarity_model = None
        self.ollama_model = ollama_model
        self.ollama_embedding_model = ollama_embedding_model
        self.ollama_base_url = ollama_base_url
        self.ragas_llm = None
        self.ragas_embeddings = None
        
        if not self.use_ragas:
            # Load fallback model for custom implementations
            self._load_model()
        else:
            print("Using RAGAS evaluation metrics (standardized)")
            # Optionally configure Ollama for RAGAS if provided
            if ollama_model:
                self._setup_ragas_ollama()
    
    def _setup_ragas_ollama(self):
        """Setup Ollama LLM and embeddings for RAGAS evaluation."""
        if not RAGAS_EVAL_AVAILABLE:
            return
        
        try:
            # Try to use langchain-ollama first (newer package), fallback to langchain_community
            try:
                from langchain_ollama import ChatOllama, OllamaEmbeddings
            except ImportError:
                from langchain_community.chat_models import ChatOllama
                from langchain_community.embeddings import OllamaEmbeddings
            
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper
            
            if self.ollama_model:
                # Use ChatOllama (chat model interface) instead of Ollama (completion interface)
                # This matches the working tutorial notebook
                langchain_llm = ChatOllama(
                    model=self.ollama_model,
                    base_url=self.ollama_base_url,
                    temperature=0.1  # Lower temperature for more deterministic/structured output
                )
                self.ragas_llm = LangchainLLMWrapper(langchain_llm)
                print(f"Configured RAGAS with Ollama LLM: {self.ollama_model}")
            
            if self.ollama_embedding_model:
                langchain_emb = OllamaEmbeddings(
                    model=self.ollama_embedding_model,
                    base_url=self.ollama_base_url
                )
                self.ragas_embeddings = LangchainEmbeddingsWrapper(langchain_emb)
                print(f"Configured RAGAS with Ollama embeddings: {self.ollama_embedding_model}")
        except Exception as e:
            print(f"Warning: Could not setup Ollama for RAGAS: {e}")
            print("RAGAS will use default models")
    
    def _load_model(self):
        """Lazy load the sentence transformer model."""
        try:
            self.similarity_model = SentenceTransformer(self.model_name)
            print(f"Loaded sentence transformer model: {self.model_name}")
        except Exception as e:
            print(f"Warning: Could not load sentence transformer model: {e}")
            print("Semantic similarity and faithfulness metrics will be unavailable.")
            self.similarity_model = None
    
    def compute_semantic_similarity(
        self,
        llm_answer: str,
        ground_truth: str
    ) -> float:
        """
        Compute semantic similarity between LLM answer and ground truth.
        
        Uses RAGAS answer_similarity metric if available, otherwise falls back to custom implementation.
        
        Args:
            llm_answer: The LLM's answer text
            ground_truth: The ground truth answer text
            
        Returns:
            Semantic similarity score (0.0 to 1.0, higher is better)
        """
        if not llm_answer or not ground_truth:
            return 0.0
        
        if self.use_ragas:
            try:
                # Use RAGAS answer_similarity metric
                dataset = Dataset.from_dict({
                    "answer": [llm_answer],
                    "ground_truth": [ground_truth]
                })
                eval_kwargs = {"metrics": [answer_similarity]}
                if self.ragas_llm:
                    eval_kwargs["llm"] = self.ragas_llm
                if self.ragas_embeddings:
                    eval_kwargs["embeddings"] = self.ragas_embeddings
                result = evaluate(dataset, **eval_kwargs)
                score = result['answer_similarity']
                return float(score) if score is not None else 0.0
            except Exception as e:
                print(f"WARNING: RAGAS answer_similarity failed: {e}. Falling back to custom implementation.")
                # Fall through to custom implementation
        
        # Fallback: custom implementation
        if self.similarity_model is None:
            return 0.0
        
        try:
            # Encode both texts
            embeddings = self.similarity_model.encode([llm_answer, ground_truth])
            
            # Compute cosine similarity
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            
            # Ensure it's in [0, 1] range (cosine similarity can be [-1, 1])
            similarity = max(0.0, min(1.0, (similarity + 1) / 2))
            
            return float(similarity)
        except Exception as e:
            print(f"Error computing semantic similarity: {e}")
            return 0.0
    
    def compute_faithfulness(
        self,
        llm_answer: str,
        context: str,
        threshold: float = 0.7  # Not used with RAGAS, kept for backward compatibility
    ) -> float:
        """
        Compute faithfulness score: whether LLM answer is supported by context.
        
        Uses RAGAS faithfulness metric (NLI-based) if available, otherwise falls back to custom implementation.
        
        Args:
            llm_answer: The LLM's answer text
            context: The retrieved context that should support the answer
            threshold: Not used with RAGAS, kept for backward compatibility
            
        Returns:
            Faithfulness score (0.0 to 1.0, higher is better)
        """
        if not llm_answer or not context:
            return 0.0
        
        if self.use_ragas:
            try:
                # Use RAGAS faithfulness metric (NLI-based, more accurate)
                dataset = Dataset.from_dict({
                    "answer": [llm_answer],
                    "contexts": [[context]]  # RAGAS expects list of contexts
                })
                eval_kwargs = {"metrics": [faithfulness]}
                if self.ragas_llm:
                    eval_kwargs["llm"] = self.ragas_llm
                if self.ragas_embeddings:
                    eval_kwargs["embeddings"] = self.ragas_embeddings
                result = evaluate(dataset, **eval_kwargs)
                score = result['faithfulness']
                return float(score) if score is not None else 0.0
            except Exception as e:
                print(f"WARNING: RAGAS faithfulness failed: {e}. Falling back to custom implementation.")
                # Fall through to custom implementation
        
        # Fallback: custom implementation using semantic similarity
        if self.similarity_model is None:
            return 0.0
        
        try:
            # Encode answer and context
            embeddings = self.similarity_model.encode([llm_answer, context])
            
            # Compute cosine similarity
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            
            # Normalize to [0, 1]
            similarity = max(0.0, min(1.0, (similarity + 1) / 2))
            
            # Faithfulness score: how close to threshold
            if similarity >= threshold:
                faithfulness = 1.0
            else:
                faithfulness = similarity / threshold
            
            return float(faithfulness)
        except Exception as e:
            print(f"Error computing faithfulness: {e}")
            return 0.0
    
    def compute_all_metrics(
        self,
        llm_answer: str,
        ground_truth: Optional[str] = None,
        context: Optional[str] = None,
        question: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Compute all LLM quality metrics using RAGAS.
        
        Args:
            llm_answer: The LLM's answer text
            ground_truth: Optional ground truth answer for answer_similarity
            context: Optional retrieved context (can be str or list of str) for faithfulness/context metrics
            question: Optional question text for answer_relevancy
            
        Returns:
            Dictionary with metric scores:
            - answer_similarity: Semantic similarity to ground truth (if ground_truth provided)
            - faithfulness: Whether answer is supported by context (if context provided)
            - answer_relevancy: How relevant answer is to question (if question provided)
            - context_precision: Precision of retrieved context (if context and question provided)
            - context_recall: Recall of retrieved context (if context, question, and ground_truth provided)
        """
        metrics = {}
        
        if self.use_ragas and (ground_truth or context or question):
            try:
                # Prepare data for RAGAS
                data_dict = {"answer": [llm_answer]}
                
                if ground_truth:
                    data_dict["ground_truth"] = [ground_truth]
                
                if context:
                    # RAGAS expects list of contexts
                    if isinstance(context, str):
                        data_dict["contexts"] = [[context]]
                    elif isinstance(context, list):
                        data_dict["contexts"] = [context]
                    else:
                        data_dict["contexts"] = [[str(context)]]
                
                if question:
                    data_dict["question"] = [question]
                
                dataset = Dataset.from_dict(data_dict)
                
                # Select metrics based on available data
                selected_metrics = []
                if ground_truth:
                    selected_metrics.append(answer_similarity)
                if context:
                    selected_metrics.append(faithfulness)
                if question:
                    selected_metrics.append(answer_relevancy)
                if context and question:
                    selected_metrics.append(context_precision)
                if context and question and ground_truth:
                    selected_metrics.append(context_recall)
                
                if selected_metrics:
                    # Pass Ollama LLM/embeddings if configured, otherwise use RAGAS defaults
                    eval_kwargs = {"metrics": selected_metrics}
                    if self.ragas_llm:
                        eval_kwargs["llm"] = self.ragas_llm
                    if self.ragas_embeddings:
                        eval_kwargs["embeddings"] = self.ragas_embeddings
                    
                    # Add RunConfig for better error handling
                    from ragas.run_config import RunConfig
                    run_config = RunConfig(
                        timeout=600,
                        max_retries=2,  # Reduce retries for faster failure
                        max_wait=30,
                        max_workers=2  # Reduce workers to avoid overwhelming
                    )
                    eval_kwargs["run_config"] = run_config
                    
                    result = evaluate(dataset, **eval_kwargs)
                    
                    # Extract scores
                    if 'answer_similarity' in result:
                        metrics['answer_similarity'] = float(result['answer_similarity']) if result['answer_similarity'] is not None else 0.0
                    if 'faithfulness' in result:
                        metrics['faithfulness'] = float(result['faithfulness']) if result['faithfulness'] is not None else 0.0
                    if 'answer_relevancy' in result:
                        metrics['answer_relevancy'] = float(result['answer_relevancy']) if result['answer_relevancy'] is not None else 0.0
                    if 'context_precision' in result:
                        metrics['context_precision'] = float(result['context_precision']) if result['context_precision'] is not None else 0.0
                    if 'context_recall' in result:
                        metrics['context_recall'] = float(result['context_recall']) if result['context_recall'] is not None else 0.0
                    
                    # For backward compatibility, map answer_similarity to semantic_similarity
                    if 'answer_similarity' in metrics:
                        metrics['semantic_similarity'] = metrics['answer_similarity']
                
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
                    "classifications" in error_msg
                )
                
                if is_parsing_error:
                    print(f"WARNING: RAGAS parsing error (common with Ollama models): {error_msg[:200]}...")
                    print(f"   Falling back to custom metric implementations.")
                else:
                    print(f"WARNING: RAGAS evaluation failed: {e}. Falling back to custom implementations.")
                # Fall through to custom implementations
        
        # Fallback: custom implementations
        if not metrics:
            if ground_truth:
                metrics['semantic_similarity'] = self.compute_semantic_similarity(
                    llm_answer, ground_truth
                )
            
            if context:
                # Convert list to string if needed
                context_str = context if isinstance(context, str) else ' '.join(context) if isinstance(context, list) else str(context)
                metrics['faithfulness'] = self.compute_faithfulness(
                    llm_answer, context_str
                )
        
        return metrics
    
    def cleanup(self):
        """Clean up model resources."""
        if self.similarity_model is not None:
            del self.similarity_model
            self.similarity_model = None
            import gc
            gc.collect()


def compute_confidence_calibration(
    predictions: List[Dict[str, Any]]
) -> Dict[str, float]:
    """
    Compute confidence calibration metrics.
    
    Measures how well the model's confidence (if available) correlates with correctness.
    Good calibration means high confidence predictions are more likely to be correct.
    
    Args:
        predictions: List of prediction dicts, each containing:
            - 'is_correct': bool
            - 'confidence': float (0.0 to 1.0, optional - if not provided, uses semantic_similarity as proxy)
            - 'semantic_similarity': float (optional, used as confidence proxy if confidence not available)
            
    Returns:
        Dictionary with calibration metrics:
            - 'ece': Expected Calibration Error (lower is better, 0.0 = perfect calibration)
            - 'brier_score': Brier score (lower is better, 0.0 = perfect)
            - 'calibration_accuracy': Correlation between confidence and correctness
    """
    if not predictions:
        return {
            'ece': 1.0,
            'brier_score': 1.0,
            'calibration_accuracy': 0.0
        }
    
    # Extract confidence and correctness
    confidences = []
    correct_flags = []
    
    for pred in predictions:
        # Use confidence if available, otherwise use semantic_similarity as proxy
        confidence = pred.get('confidence')
        if confidence is None:
            confidence = pred.get('semantic_similarity', 0.5)
        
        is_correct = pred.get('is_correct', False)
        
        confidences.append(confidence)
        correct_flags.append(1.0 if is_correct else 0.0)
    
    if not confidences:
        return {
            'ece': 1.0,
            'brier_score': 1.0,
            'calibration_accuracy': 0.0
        }
    
    import numpy as np
    
    # Compute Expected Calibration Error (ECE)
    # Bin predictions by confidence and compare average confidence to accuracy in each bin
    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    bin_accuracies = []
    bin_confidences = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find predictions in this confidence bin
        in_bin = np.logical_and(confidences > bin_lower, confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean([correct_flags[i] for i in range(len(correct_flags)) if in_bin[i]])
            avg_confidence_in_bin = np.mean([confidences[i] for i in range(len(confidences)) if in_bin[i]])
            
            bin_accuracies.append(accuracy_in_bin)
            bin_confidences.append(avg_confidence_in_bin)
            
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    # Compute Brier Score (mean squared error between confidence and correctness)
    brier_score = np.mean([(confidences[i] - correct_flags[i]) ** 2 for i in range(len(confidences))])
    
    # Compute correlation between confidence and correctness
    # Check for zero variance to avoid division by zero warnings
    if len(bin_accuracies) > 1:
        # Check if either array has zero variance (all values are the same)
        conf_std = np.std(bin_confidences) if len(bin_confidences) > 0 else 0.0
        acc_std = np.std(bin_accuracies) if len(bin_accuracies) > 0 else 0.0
        
        if conf_std > 1e-10 and acc_std > 1e-10:
            # Both arrays have variance, safe to compute correlation
            with np.errstate(divide='ignore', invalid='ignore'):
                correlation_matrix = np.corrcoef(bin_confidences, bin_accuracies)
                calibration_accuracy = correlation_matrix[0, 1] if correlation_matrix.shape == (2, 2) else 0.0
                if np.isnan(calibration_accuracy) or np.isinf(calibration_accuracy):
                    calibration_accuracy = 0.0
        else:
            # Zero variance in one or both arrays - correlation is undefined
            calibration_accuracy = 0.0
    else:
        calibration_accuracy = 0.0
    
    return {
        'ece': float(ece),
        'brier_score': float(brier_score),
        'calibration_accuracy': float(calibration_accuracy)
    }


def aggregate_llm_quality_score(
    metrics: Dict[str, float],
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Aggregate LLM quality metrics into a single score (0-100).
    
    Args:
        metrics: Dictionary with individual metric scores (accepts both 'metric_name' and 'avg_metric_name' keys)
        weights: Optional weights for each metric
        
    Returns:
        Aggregated quality score (0.0 to 100.0)
    """
    if weights is None:
        weights = {
            'accuracy': 3.0,              # MCQ accuracy or correctness (if available)
            'semantic_similarity': 2.0,   # Semantic similarity to ground truth (RAGAS)
            'faithfulness': 2.0,          # Faithfulness to context (RAGAS)
            'answer_relevancy': 1.5       # Answer relevancy to question (RAGAS)
        }
    
    # Map both key formats (with and without 'avg_' prefix)
    # Also handle 'avg_semantic_similarity' -> 'semantic_similarity' mapping
    metric_mapping = {
        'avg_semantic_similarity': 'semantic_similarity',
        'avg_faithfulness': 'faithfulness',
        'avg_answer_relevancy': 'answer_relevancy'
    }
    
    # Normalize metrics dict to use standard key names
    normalized_metrics = {}
    for key, value in metrics.items():
        # Skip non-metric keys
        if key in ['avg_latency_ms', 'total_tokens', 'total_latency_ms', 'avg_tokens_per_question']:
            continue
        if key in metric_mapping:
            # Use mapped key (without 'avg_' prefix)
            normalized_metrics[metric_mapping[key]] = value
        elif key.startswith('avg_'):
            # For other avg_ prefixed keys, try without prefix
            normalized_key = key.replace('avg_', '')
            if normalized_key in weights:
                normalized_metrics[normalized_key] = value
        else:
            # Use key as-is
            normalized_metrics[key] = value
    
    # Debug output
    print(f"DEBUG aggregate_llm_quality_score:")
    print(f"  Input metrics: {metrics}")
    print(f"  Normalized metrics: {normalized_metrics}")
    
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0
    
    weighted_sum = 0.0
    used_weights = 0.0
    metrics_used = []
    
    for metric, weight in weights.items():
        # Check both original and normalized key names
        metric_value = None
        if metric in normalized_metrics:
            metric_value = normalized_metrics[metric]
        elif f'avg_{metric}' in metrics:
            metric_value = metrics[f'avg_{metric}']
        
        if metric_value is not None:
            # Include metrics that are present
            # For accuracy, always include even if 0 (it's a valid score)
            # For other metrics, only include if > 0 (missing/not computed = 0)
            if metric == 'accuracy' or metric_value > 0:
                weighted_sum += metric_value * weight
                used_weights += weight
                metrics_used.append(f"{metric}={metric_value:.3f}(w={weight})")
    
    print(f"  Metrics used: {metrics_used}")
    print(f"  Weighted sum: {weighted_sum:.4f}, Used weights: {used_weights:.4f}")
    
    # If no metrics were found, return 0
    if used_weights == 0:
        # Fallback: if we only have accuracy, use that
        accuracy = normalized_metrics.get('accuracy', metrics.get('accuracy', None))
        if accuracy is not None:
            print(f"  Fallback: Using accuracy only = {accuracy * 100.0:.2f}%")
            return float(accuracy * 100.0)
        print(f"  ERROR: No metrics found, returning 0")
        return 0.0
    
    # Scale to 0-100, but only use weights for metrics that were actually present
    quality_score = (weighted_sum / used_weights) * 100.0
    print(f"  Final quality score: {quality_score:.2f}%")
    
    return quality_score


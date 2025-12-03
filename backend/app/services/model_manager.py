"""
Model Manager Service

Handles loading models from local storage or HuggingFace Hub.
Supports both online and offline model usage.
"""
from pathlib import Path
from typing import Optional
from sentence_transformers import SentenceTransformer


class ModelManager:
    """
    Manages model loading from local storage or online sources.
    """
    
    def __init__(self, local_models_dir: Optional[str] = None):
        """
        Initialize the model manager.
        
        Args:
            local_models_dir: Directory containing local models.
                            Defaults to backend/local_models
        """
        if local_models_dir is None:
            # Default to local_models in backend directory
            # Navigate from app/services/model_manager.py -> backend/local_models
            backend_dir = Path(__file__).parent.parent.parent
            local_models_dir = backend_dir / "local_models"
        
        self.local_models_dir = Path(local_models_dir)
        
        # Create directory if it doesn't exist
        self.local_models_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"ModelManager initialized with local models at: {self.local_models_dir}")
    
    def list_local_models(self) -> list[str]:
        """
        List all available local models.
        
        Returns:
            List of local model directory names
        """
        if not self.local_models_dir.exists():
            return []
        
        local_models = []
        for item in self.local_models_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Check if it contains model files
                if self._is_valid_model_dir(item):
                    local_models.append(item.name)
        
        return sorted(local_models)
    
    def _is_valid_model_dir(self, model_path: Path) -> bool:
        """
        Check if a directory contains a valid model.
        
        Args:
            model_path: Path to check
            
        Returns:
            True if directory contains model files
        """
        # Check for common model files
        required_files = ['config.json']
        model_files = ['pytorch_model.bin', 'model.safetensors', 'tf_model.h5']
        
        has_config = any((model_path / f).exists() for f in required_files)
        has_model = any((model_path / f).exists() for f in model_files)
        
        return has_config and has_model
    
    def load_model(
        self,
        model_name: str,
        use_local: bool = False,
        **kwargs
    ) -> SentenceTransformer:
        """
        Load a model from local storage or HuggingFace Hub.
        
        Args:
            model_name: Model identifier. If use_local=True, this is the local directory name.
                       If use_local=False, this is the HuggingFace model name.
                       If model_name contains ':', it's treated as an Ollama model name.
            use_local: Whether to load from local storage
            **kwargs: Additional arguments to pass to SentenceTransformer
            
        Returns:
            Loaded SentenceTransformer model
            
        Raises:
            FileNotFoundError: If local model doesn't exist
            ValueError: If model name appears to be an Ollama model (contains ':')
            Exception: If model loading fails
        """
        # Detect Ollama model names (contain ':')
        if ':' in model_name:
            raise ValueError(
                f"Model name '{model_name}' appears to be an Ollama model (contains ':'). "
                f"Ollama models should be used with 'use_local_model=True' and an 'api_url' provided. "
                f"For HuggingFace models, use the full model identifier (e.g., 'nomic-ai/nomic-embed-text-v1')."
            )
        
        if use_local:
            return self._load_local_model(model_name, **kwargs)
        else:
            return self._load_online_model(model_name, **kwargs)
    
    def _load_local_model(self, model_name: str, **kwargs) -> SentenceTransformer:
        """
        Load a model from local storage.
        
        Args:
            model_name: Local model directory name
            **kwargs: Additional arguments for SentenceTransformer
            
        Returns:
            Loaded model
        """
        model_path = self.local_models_dir / model_name
        
        if not model_path.exists():
            available = self.list_local_models()
            raise FileNotFoundError(
                f"Local model '{model_name}' not found at {model_path}. "
                f"Available local models: {available}"
            )
        
        if not self._is_valid_model_dir(model_path):
            raise ValueError(
                f"Directory '{model_name}' exists but doesn't contain valid model files. "
                f"Expected config.json and model weights."
            )
        
        try:
            print(f"Loading local model from: {model_path}")
            model = SentenceTransformer(str(model_path), **kwargs)
            print(f"✓ Successfully loaded local model: {model_name}")
            return model
        except Exception as e:
            raise Exception(f"Failed to load local model '{model_name}': {e}")
    
    def _load_online_model(self, model_name: str, **kwargs) -> SentenceTransformer:
        """
        Load a model from HuggingFace Hub.
        
        Args:
            model_name: HuggingFace model identifier
            **kwargs: Additional arguments for SentenceTransformer
            
        Returns:
            Loaded model
        """
        try:
            print(f"Downloading model from HuggingFace: {model_name}")
            model = SentenceTransformer(model_name, **kwargs)
            print(f"✓ Successfully loaded online model: {model_name}")
            return model
        except Exception as e:
            raise Exception(
                f"Failed to load online model '{model_name}': {e}. "
                f"Check your internet connection and model name."
            )
    
    def get_model_info(self, model_name: str, use_local: bool = False) -> dict:
        """
        Get information about a model without loading it.
        
        Args:
            model_name: Model identifier
            use_local: Whether to check local storage
            
        Returns:
            Dictionary with model information
        """
        if use_local:
            model_path = self.local_models_dir / model_name
            
            return {
                "name": model_name,
                "source": "local",
                "exists": model_path.exists(),
                "path": str(model_path),
                "is_valid": self._is_valid_model_dir(model_path) if model_path.exists() else False
            }
        else:
            return {
                "name": model_name,
                "source": "huggingface",
                "requires_internet": True
            }

#!/usr/bin/env python3
"""
Model Download Utility

Downloads HuggingFace models for offline use.
Usage: python download_model.py <huggingface_model_name> <local_name>
"""
import sys
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer


def download_model(hf_model_name: str, local_name: str):
    """
    Download a HuggingFace model and save it locally.
    
    Args:
        hf_model_name: HuggingFace model identifier (e.g., 'sentence-transformers/all-MiniLM-L6-v2')
        local_name: Local directory name to save the model
    """
    # Get the local_models directory path
    script_dir = Path(__file__).parent
    backend_dir = script_dir.parent
    models_dir = backend_dir / "local_models"
    
    # Create models directory if it doesn't exist
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Target path for the model
    target_path = models_dir / local_name
    
    print(f"Downloading model: {hf_model_name}")
    print(f"Target location: {target_path}")
    
    try:
        # Download the model
        model = SentenceTransformer(hf_model_name)
        
        # Save it locally
        model.save(str(target_path))
        
        print(f"✓ Model successfully downloaded to: {target_path}")
        print(f"\nYou can now use this model offline by specifying:")
        print(f"  - use_local_model: true")
        print(f"  - model_name: {local_name}")
        
    except Exception as e:
        print(f"✗ Error downloading model: {e}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python download_model.py <huggingface_model_name> <local_name>")
        print("\nExample:")
        print("  python download_model.py sentence-transformers/all-MiniLM-L6-v2 all-MiniLM-L6-v2")
        sys.exit(1)
    
    hf_model = sys.argv[1]
    local_name = sys.argv[2]
    
    download_model(hf_model, local_name)

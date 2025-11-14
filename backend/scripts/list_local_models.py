#!/usr/bin/env python3
"""
List Local Models

Displays all locally available models in the local_models directory.
Usage: python list_local_models.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.model_manager import ModelManager


def main():
    """List all available local models."""
    manager = ModelManager()
    
    print("=" * 60)
    print("LOCAL MODELS")
    print("=" * 60)
    print(f"Location: {manager.local_models_dir}")
    print()
    
    models = manager.list_local_models()
    
    if not models:
        print("No local models found.")
        print()
        print("To download a model, run:")
        print("  python scripts/download_model.py <hf_model_name> <local_name>")
        print()
        print("Example:")
        print("  python scripts/download_model.py sentence-transformers/all-MiniLM-L6-v2 all-MiniLM-L6-v2")
    else:
        print(f"Found {len(models)} local model(s):")
        print()
        
        for i, model_name in enumerate(models, 1):
            info = manager.get_model_info(model_name, use_local=True)
            print(f"{i}. {model_name}")
            print(f"   Path: {info['path']}")
            print(f"   Valid: {'✓' if info['is_valid'] else '✗'}")
            print()
    
    print("=" * 60)


if __name__ == "__main__":
    main()

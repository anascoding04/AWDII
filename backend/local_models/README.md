# Local Models Directory

This directory stores locally downloaded HuggingFace models for offline use.

## Structure

Each model should be stored in its own subdirectory:
```
local_models/
├── all-MiniLM-L6-v2/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer.json
│   └── ...
├── all-mpnet-base-v2/
│   └── ...
└── custom-model/
    └── ...
```

## Usage

When creating a benchmark, you can specify:
- **Local Model**: Use model from this directory (e.g., `all-MiniLM-L6-v2`)
- **Online Model**: Pull from HuggingFace (e.g., `sentence-transformers/all-MiniLM-L6-v2`)

## Downloading Models

To download a model for offline use:

```bash
# Activate virtual environment
source ../venv/bin/activate

# Download model using Python
python3 << EOF
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
model.save('local_models/all-MiniLM-L6-v2')
EOF
```

Or use the provided download script:
```bash
python3 ../scripts/download_model.py sentence-transformers/all-MiniLM-L6-v2 all-MiniLM-L6-v2
```

# Embedding Benchmark System

## Overview

This system provides comprehensive embedding quality assessment for RAG pipelines. It automatically computes six normalized metrics and aggregates them into a single embedding quality score.

## Features

### 1. Configuration Support

Benchmarks can be configured with:
- **chunk_size** (50-5000): Number of characters per text chunk
- **overlap** (0-1000): Overlapping characters between chunks
- **model_name**: HuggingFace model identifier (e.g., `sentence-transformers/all-MiniLM-L6-v2`)

### 2. Embedding Quality Metrics

The system computes six normalized scores (0-1 range, higher = better):

#### Coverage Score
- **Purpose**: Measures how well embeddings span the semantic space
- **Method**: Uses PCA explained variance to assess dimensional coverage
- **Good Score**: High coverage means embeddings use the available space effectively

#### Redundancy Score
- **Purpose**: Measures lack of duplicate/redundant embeddings
- **Method**: Counts pairs with cosine similarity > 0.95
- **Good Score**: High score means low redundancy (better)

#### Compactness Score
- **Purpose**: Measures balanced clustering
- **Method**: Coefficient of variation of pairwise distances
- **Good Score**: 0.3-0.7 CV range is ideal (not too tight, not too sparse)

#### Separability Score
- **Purpose**: Measures clear separation between concepts
- **Method**: Entropy of distance distribution (or within/between cluster distances if labels provided)
- **Good Score**: High entropy or high between/within ratio

#### Stability Score
- **Purpose**: Measures consistency for similar inputs
- **Method**: Local neighborhood overlap consistency
- **Good Score**: Stable nearest neighbors indicate robust embeddings

#### Geometry Score
- **Purpose**: Measures healthy geometric properties
- **Method**: Intrinsic dimensionality via PCA (90% variance threshold)
- **Good Score**: Dimensionality proportional to sample size (not collapsed, not noisy)

### 3. Aggregation

The final **embedding_quality_score** (0-100 range) is computed as:

```python
embedding_quality_score = mean([
    coverage_score,
    redundancy_score,
    compactness_score,
    separability_score,
    stability_score,
    geometry_score
]) * 100
```

## Usage

### Backend API

#### Create/Update Benchmark Configuration

```bash
# Create benchmark with configuration
POST /benchmarks
{
  "name": "My Embedding Benchmark",
  "benchmark_type": "embedding",
  "chunk_size": 512,
  "overlap": 50,
  "model_name": "sentence-transformers/all-MiniLM-L6-v2"
}

# Update existing benchmark
PUT /benchmarks/{id}
{
  "chunk_size": 1000,
  "overlap": 100,
  "model_name": "sentence-transformers/all-mpnet-base-v2"
}
```

#### Run Embedding Benchmark

```bash
# Run with fixed configuration
POST /benchmarks/{id}/runs
{
  "config": {
    "text": "Your input text to process...",
    "chunk_size": 512,  # Optional, uses benchmark config if not provided
    "overlap": 50       # Optional, uses benchmark config if not provided
  }
}

# Find optimal configuration (grid search)
POST /benchmarks/{id}/runs
{
  "config": {
    "text": "Your input text to process...",
    "find_optimal": true,
    "chunk_size_range": [200, 1000, 200],  # min, max, step
    "overlap_range": [0, 200, 50]
  }
}
```

#### Response Format

```json
{
  "id": 1,
  "benchmark_id": 1,
  "status": "completed",
  "embedding_quality_score": 78,
  "embedding_metrics": "{\"coverage_score\": 0.82, \"redundancy_score\": 0.91, ...}",
  "results": "{\"config\": {...}, \"metrics\": {...}, \"num_chunks\": 45}",
  "created_at": "2025-11-04T10:00:00",
  "completed_at": "2025-11-04T10:01:23"
}
```

### Frontend UI

The `EmbeddingOptimization` page provides:

1. **Model Selection**: Choose from popular HuggingFace models or enter custom path
2. **Chunking Configuration**: Set chunk_size and overlap with validation
3. **Metrics Visualization**: View all six embedding quality metrics
4. **Configuration Persistence**: Save settings to benchmark for reuse

## Database Schema

### Benchmarks Table

```sql
ALTER TABLE benchmarks ADD COLUMN chunk_size INT NULL;
ALTER TABLE benchmarks ADD COLUMN overlap INT NULL;
ALTER TABLE benchmarks ADD COLUMN model_name VARCHAR(500) NULL;
```

### Runs Table

```sql
ALTER TABLE runs ADD COLUMN embedding_quality_score INT NULL;
ALTER TABLE runs ADD COLUMN embedding_metrics TEXT NULL;
```

## Installation

1. **Install Dependencies**:
```bash
cd backend
pip install -r requirements.txt
```

New dependencies:
- `sentence-transformers==2.2.2` - HuggingFace embedding models
- `numpy==1.24.3` - Numerical operations
- `scikit-learn==1.3.2` - PCA, metrics
- `scipy==1.11.4` - Statistical functions

2. **Run Migration**:
```bash
cd backend
python scripts/migrate_embedding_config.py
```

This adds the new columns to your existing database without data loss.

3. **Start Backend**:
```bash
uvicorn app.main:app --reload
```

## Integration with RAG Benchmark

The embedding quality score integrates into the overall RAG benchmark score:

```python
final_benchmark_score = weighted_mean([
    embedding_quality_score,    # From embedding stage
    retrieval_metrics_score,    # From retrieval stage (TODO)
    generation_metrics_score    # From LLM stage (TODO)
])
```

## Example Workflow

1. **Create Benchmark**:
   - Navigate to Dashboard → Embedding stage
   - Create "GPT-4 Embedding Test"
   
2. **Configure**:
   - Open benchmark → Configure
   - Select model: `sentence-transformers/all-mpnet-base-v2`
   - Set chunk_size: 512, overlap: 50
   - Save configuration

3. **Run Benchmark**:
   - Provide sample text
   - System automatically:
     - Chunks text with configured parameters
     - Generates embeddings using configured model
     - Computes all 6 metrics
     - Aggregates into final score
     - Stores results in database

4. **View Results**:
   - See embedding_quality_score (0-100)
   - Breakdown of individual metrics
   - Configuration used for the run

## Files Modified/Created

### Backend
- ✅ `app/models.py` - Added chunk_size, overlap, model_name to Benchmark; embedding metrics to Run
- ✅ `app/schemas.py` - Added fields to BenchmarkCreate, BenchmarkRead, RunRead, RunUpdate
- ✅ `app/crud.py` - Added update_benchmark_config function
- ✅ `app/routers/benchmarks.py` - Added PUT endpoint, modified POST /runs
- ✅ `app/services/embedding_metrics.py` - **NEW** - All metric computation functions
- ✅ `app/services/embedding_benchmark.py` - **NEW** - Benchmark runner with grid search
- ✅ `scripts/migrate_embedding_config.py` - **NEW** - Database migration script
- ✅ `requirements.txt` - Added ML dependencies

### Frontend
- ✅ `api/endpoints.js` - Added update method to benchmarkAPI
- ✅ `pages/EmbeddingOptimization.jsx` - Added chunk_size/overlap inputs, removed deprecated sections

## Testing

```bash
# Test metrics computation
cd backend
python -c "
from app.services.embedding_metrics import compute_all_metrics, aggregate_embedding_quality_score
import numpy as np

# Generate sample embeddings
embeddings = np.random.randn(100, 384)
metrics = compute_all_metrics(embeddings)
score = aggregate_embedding_quality_score(metrics)

print('Metrics:', metrics)
print('Final Score:', score)
"

# Test benchmark runner
python -c "
from app.services.embedding_benchmark import run_embedding_benchmark

result = run_embedding_benchmark(
    text='This is a test document for embedding benchmarking.',
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    chunk_size=50,
    overlap=10
)
print('Result:', result)
"
```

## Notes

- First run downloads the embedding model (~100MB for MiniLM)
- Larger models (all-mpnet-base-v2) provide better quality but slower inference
- Grid search can take time for large parameter ranges
- Metrics are computed automatically - no manual intervention needed
- All embedding computations happen synchronously during run creation
- For production, consider moving to background queue (Celery/RQ)

## Future Enhancements

- [ ] Async/background processing for long-running benchmarks
- [ ] Support for custom embedding models (local files)
- [ ] Batch processing for multiple documents
- [ ] Comparison view for different configurations
- [ ] Export metrics to CSV/JSON
- [ ] Integration with retrieval and LLM stages
- [ ] Caching of embeddings for faster re-evaluation

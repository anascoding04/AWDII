# Benchmark Types Feature - Implementation Summary

## Overview
Added support for two types of benchmarks in the RAG Benchmarking application:
1. **Embedding & Retrieval** - For optimizing embedding models and retrieval strategies
2. **LLM** - For optimizing LLM parameters and prompts

## Changes Made

### Backend Changes

#### 1. Database Model (`backend/app/models.py`)
- Added `BenchmarkType` enum with values: `embedding_retrieval` and `llm`
- Added `benchmark_type` column to `Benchmark` model
- Column type: `Enum(BenchmarkType)`, required field

#### 2. API Schemas (`backend/app/schemas.py`)
- Updated `BenchmarkCreate` schema to require `benchmark_type` field
- Updated `BenchmarkRead` schema to include `benchmark_type` in responses
- Type: `Literal["embedding_retrieval", "llm"]`

#### 3. CRUD Operations (`backend/app/crud.py`)
- Updated `create_benchmark()` to handle `benchmark_type` parameter

#### 4. Database Migration
- Created migration script: `backend/scripts/migrate_add_benchmark_type.py`
- Successfully migrated existing database
- Existing benchmarks defaulted to `embedding_retrieval` type

### Frontend Changes

#### 1. Dashboard (`frontend/src/pages/Dashboard.jsx`)
- Added benchmark type selector (dropdown) in create form
- Options: "Embedding & Retrieval" and "LLM"
- Shows helpful description for each type
- Sends `benchmark_type` to API when creating benchmarks

#### 2. Benchmark Card (`frontend/src/components/BenchmarkCard.jsx`)
- Displays benchmark type with icon (🔍 for embedding, 🤖 for LLM)
- Shows type label with colored badge
- Added "Optimize →" link that routes to appropriate optimization page
- Maintains "View Details →" link for backward compatibility

#### 3. New Optimization Pages

**EmbeddingOptimization.jsx** (`frontend/src/pages/EmbeddingOptimization.jsx`)
- Dedicated page for embedding & retrieval optimization
- Placeholder sections for:
  - Embedding Model Configuration
  - Retrieval Strategy
  - Vector Database Settings
  - Performance Metrics

**LLMOptimization.jsx** (`frontend/src/pages/LLMOptimization.jsx`)
- Dedicated page for LLM optimization
- Placeholder sections for:
  - Model Selection
  - Prompt Engineering
  - Parameter Tuning
  - Quality Metrics
  - A/B Testing

#### 4. Routing (`frontend/src/App.jsx`)
- Added routes:
  - `/benchmarks/:id/embedding-optimization`
  - `/benchmarks/:id/llm-optimization`
- Both routes are protected (require authentication)

## API Changes

### Create Benchmark Endpoint
**POST** `/benchmarks/`

**Request Body (updated):**
```json
{
  "name": "My Benchmark",
  "benchmark_type": "embedding_retrieval"  // NEW: required field
}
```

**Response (updated):**
```json
{
  "id": 1,
  "name": "My Benchmark",
  "benchmark_type": "embedding_retrieval",  // NEW: included in response
  "owner_id": 1,
  "created_at": "2025-11-03T12:00:00"
}
```

### List/Get Benchmark Endpoints
All benchmark responses now include the `benchmark_type` field.

## User Flow

1. **Create Benchmark**
   - User clicks "New Benchmark" on Dashboard
   - Enters benchmark name
   - Selects benchmark type from dropdown
   - Clicks "Create"

2. **View Benchmarks**
   - Dashboard shows all benchmarks with type badges
   - Each card displays icon (🔍 or 🤖) and type label
   - Two action links per benchmark:
     - "View Details →" - Goes to benchmark detail page
     - "Optimize →" - Goes to type-specific optimization page

3. **Optimization Pages**
   - Users can access optimization pages via:
     - "Optimize →" button on benchmark cards
     - Direct URL navigation
   - Pages are currently scaffolded with placeholder sections
   - Ready for you to add specific optimization features

## Next Steps

The structure is in place. You can now add specific features to the optimization pages:

### For Embedding & Retrieval Optimization:
- Embedding model selector (OpenAI, Cohere, Sentence Transformers, etc.)
- Chunk size and overlap configuration
- Top-K retrieval parameter
- Similarity threshold settings
- Vector database connection settings
- Performance comparison charts

### For LLM Optimization:
- Model selection (GPT-4, GPT-3.5, Claude, Llama, etc.)
- Temperature, top-p, max tokens controls
- Prompt template editor
- System message configuration
- Response quality metrics
- Cost tracking
- Side-by-side comparison view

## Files Modified/Created

### Backend:
- ✓ `backend/app/models.py` - Added BenchmarkType enum, benchmark_type column
- ✓ `backend/app/schemas.py` - Updated schemas with benchmark_type
- ✓ `backend/app/crud.py` - Updated create_benchmark function
- ✓ `backend/scripts/migrate_add_benchmark_type.py` - Migration script (NEW)

### Frontend:
- ✓ `frontend/src/pages/Dashboard.jsx` - Added type selector
- ✓ `frontend/src/components/BenchmarkCard.jsx` - Show type, optimize link
- ✓ `frontend/src/pages/EmbeddingOptimization.jsx` - New page
- ✓ `frontend/src/pages/LLMOptimization.jsx` - New page
- ✓ `frontend/src/App.jsx` - Added new routes

## Testing

The backend server should automatically reload with the changes. You can now:

1. Create a new benchmark and select either type
2. See the type displayed on the dashboard cards
3. Click "Optimize →" to navigate to the optimization page
4. The page will load with placeholder sections ready for your customization

All existing benchmarks have been migrated to `embedding_retrieval` type by default.

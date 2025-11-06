# Dashboard Restructure - Three Stage System

## Overview
The dashboard has been restructured to separate benchmark management into three distinct stages:
1. **Embedding** - Configure and test embedding models
2. **Retrieval** - Optimize chunking and retrieval parameters  
3. **LLM** - Fine-tune language models and prompts

## New Pages Created

### 1. EmbeddingBenchmarks.jsx
- Path: `/embedding-benchmarks`
- Filters: `benchmark_type === 'embedding'`
- Icon: 🧬
- Features:
  - List all embedding benchmarks
  - Create new embedding benchmark
  - Navigate to `/benchmarks/:id/embedding-optimization` after creation
  - Delete benchmarks with confirmation
  - Back to dashboard link

### 2. RetrievalBenchmarks.jsx
- Path: `/retrieval-benchmarks`
- Filters: `benchmark_type === 'retrieval'`
- Icon: 🔍
- Features:
  - List all retrieval benchmarks
  - Create new retrieval benchmark
  - Navigate to `/benchmarks/:id/retrieval-optimization` after creation
  - Delete benchmarks with confirmation
  - Back to dashboard link

### 3. LLMBenchmarks.jsx
- Path: `/llm-benchmarks`
- Filters: `benchmark_type === 'llm'`
- Icon: 🤖
- Features:
  - List all LLM benchmarks
  - Create new LLM benchmark
  - Navigate to `/benchmarks/:id/llm-optimization` after creation
  - Delete benchmarks with confirmation
  - Back to dashboard link

## Updated Dashboard

The main Dashboard (`/dashboard`) now shows:
- Three large stage buttons (cards) instead of benchmark list
- Each card shows:
  - Stage icon (🧬/🔍/🤖)
  - Stage title
  - Description of what the stage does
  - Count of benchmarks in that stage
  - "Manage →" link
- Informational section explaining each RAG stage
- Hover effects and animations for better UX

## User Flow

### Previous Flow:
```
Dashboard (all benchmarks) → Create benchmark (select type) → View benchmark → Configure
```

### New Flow:
```
Dashboard (3 stage buttons) 
  → Click stage (e.g., Embedding)
    → EmbeddingBenchmarks page (list + create)
      → Create embedding benchmark
        → Auto-navigate to EmbeddingOptimization page
```

## Routes Added to App.jsx

```javascript
// Stage-specific pages
/embedding-benchmarks  → EmbeddingBenchmarks
/retrieval-benchmarks  → RetrievalBenchmarks  
/llm-benchmarks        → LLMBenchmarks

// Optimization pages (already existed)
/benchmarks/:id/embedding-optimization
/benchmarks/:id/retrieval-optimization
/benchmarks/:id/llm-optimization
```

## Benefits of New Structure

1. **Clear Separation**: Each RAG stage has its own dedicated space
2. **Focused Management**: Users see only relevant benchmarks for the stage they're working on
3. **Better Organization**: As the number of benchmarks grows, they're automatically categorized
4. **Intuitive Navigation**: Clear path from dashboard → stage → benchmark → configuration
5. **Scalability**: Easy to add more features per stage without cluttering the main dashboard

## Testing Checklist

- [ ] Dashboard loads and shows three stage cards
- [ ] Each stage card shows correct count of benchmarks
- [ ] Clicking each stage card navigates to correct page
- [ ] Each stage page shows only benchmarks of that type
- [ ] Creating benchmark auto-navigates to optimization page
- [ ] Delete functionality works on each stage page
- [ ] Back to dashboard link works from all stage pages
- [ ] Protected routes work correctly (auth required)

## Files Modified

1. `frontend/src/App.jsx` - Added new routes and imports
2. `frontend/src/pages/Dashboard.jsx` - Completely redesigned to show stage buttons
3. `frontend/src/pages/EmbeddingBenchmarks.jsx` - New file
4. `frontend/src/pages/RetrievalBenchmarks.jsx` - New file
5. `frontend/src/pages/LLMBenchmarks.jsx` - New file

## Backend Requirements

No backend changes required! The backend already supports:
- `benchmark_type` enum with values: 'embedding', 'retrieval', 'llm'
- Filtering benchmarks by type (done on frontend)
- All CRUD operations (GET, POST, DELETE)

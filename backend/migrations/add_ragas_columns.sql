-- Migration: Add RAGAS columns to benchmarks table
-- Date: 2024
-- Description: Adds ragas_model and ragas_num_questions columns for RAGAS integration

ALTER TABLE benchmarks 
ADD COLUMN IF NOT EXISTS ragas_model VARCHAR(500) NULL COMMENT 'Ollama model name for RAGAS QA generation (e.g., "llama3.2")',
ADD COLUMN IF NOT EXISTS ragas_num_questions INT NULL DEFAULT 10 COMMENT 'Number of QA pairs to generate with RAGAS';



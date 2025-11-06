"""
Migration Script: Add Retrieval Configuration and Metrics

This script adds retrieval-related fields to the benchmarks and runs tables:

Benchmarks table:
- top_k_min, top_k_max, top_k_step: Range for number of documents to retrieve
- similarity_metric: Similarity metric (cosine, dot, euclidean)
- retriever_model: Model name for retrieval embeddings
- vector_store_backend: Vector store backend (faiss, chromadb, etc.)
- reranker_model: Optional reranker model name

Runs table:
- retrieval_config: JSON string with retrieval configuration
- retrieval_metrics: JSON string with detailed retrieval metrics
- retrieval_quality_score: Aggregated retrieval score (0-100)
"""

import sys
import os

# Add parent directory to path to import app modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker
from app.config import DATABASE_URL
from app.models import Base
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_column_exists(engine, table_name: str, column_name: str) -> bool:
    """Check if a column exists in a table."""
    inspector = inspect(engine)
    columns = [col['name'] for col in inspector.get_columns(table_name)]
    return column_name in columns


def migrate_retrieval_config(engine):
    """Add retrieval configuration and metrics columns."""
    
    with engine.connect() as conn:
        # Columns to add to benchmarks table
        benchmark_columns = [
            {
                'name': 'top_k_min',
                'definition': 'top_k_min INTEGER DEFAULT 5',
                'description': 'Minimum number of documents to retrieve'
            },
            {
                'name': 'top_k_max',
                'definition': 'top_k_max INTEGER DEFAULT 20',
                'description': 'Maximum number of documents to retrieve'
            },
            {
                'name': 'top_k_step',
                'definition': 'top_k_step INTEGER DEFAULT 5',
                'description': 'Step size for top_k iteration'
            },
            {
                'name': 'similarity_metric',
                'definition': "similarity_metric VARCHAR(50) DEFAULT 'cosine'",
                'description': 'Similarity metric (cosine, dot, euclidean)'
            },
            {
                'name': 'retriever_model',
                'definition': "retriever_model VARCHAR(500) DEFAULT 'tfidf'",
                'description': 'Model name for retrieval embeddings'
            },
            {
                'name': 'vector_store_backend',
                'definition': "vector_store_backend VARCHAR(100) DEFAULT 'faiss'",
                'description': 'Vector store backend (faiss, chromadb, pinecone)'
            },
            {
                'name': 'reranker_model',
                'definition': 'reranker_model VARCHAR(500) DEFAULT NULL',
                'description': 'Optional reranker model name'
            }
        ]
        
        logger.info("=== Adding Retrieval Configuration Columns to Benchmarks Table ===")
        for col in benchmark_columns:
            if not check_column_exists(engine, 'benchmarks', col['name']):
                logger.info(f"Adding column '{col['name']}': {col['description']}")
                try:
                    sql = text(f"ALTER TABLE benchmarks ADD COLUMN {col['definition']}")
                    conn.execute(sql)
                    conn.commit()
                    logger.info(f"✓ Column '{col['name']}' added successfully")
                except Exception as e:
                    logger.error(f"✗ Failed to add column '{col['name']}': {e}")
                    conn.rollback()
            else:
                logger.info(f"✓ Column '{col['name']}' already exists")
        
        # Columns to add to runs table
        run_columns = [
            {
                'name': 'retrieval_config',
                'definition': 'retrieval_config TEXT DEFAULT NULL',
                'description': 'JSON string with retrieval configuration'
            },
            {
                'name': 'retrieval_metrics',
                'definition': 'retrieval_metrics TEXT DEFAULT NULL',
                'description': 'JSON string with detailed retrieval metrics'
            },
            {
                'name': 'retrieval_quality_score',
                'definition': 'retrieval_quality_score INTEGER DEFAULT NULL',
                'description': 'Aggregated retrieval score (0-100)'
            }
        ]
        
        logger.info("\n=== Adding Retrieval Metrics Columns to Runs Table ===")
        for col in run_columns:
            if not check_column_exists(engine, 'runs', col['name']):
                logger.info(f"Adding column '{col['name']}': {col['description']}")
                try:
                    sql = text(f"ALTER TABLE runs ADD COLUMN {col['definition']}")
                    conn.execute(sql)
                    conn.commit()
                    logger.info(f"✓ Column '{col['name']}' added successfully")
                except Exception as e:
                    logger.error(f"✗ Failed to add column '{col['name']}': {e}")
                    conn.rollback()
            else:
                logger.info(f"✓ Column '{col['name']}' already exists")
        
        logger.info("\n=== Migration Complete ===")
        logger.info("Retrieval configuration and metrics fields have been added.")


def verify_migration(engine):
    """Verify that the migration was successful."""
    logger.info("\n=== Verifying Migration ===")
    
    benchmark_columns = [
        'top_k_min', 'top_k_max', 'top_k_step', 'similarity_metric',
        'retriever_model', 'vector_store_backend', 'reranker_model'
    ]
    
    run_columns = [
        'retrieval_config', 'retrieval_metrics', 'retrieval_quality_score'
    ]
    
    all_good = True
    
    logger.info("Checking benchmarks table...")
    for col in benchmark_columns:
        exists = check_column_exists(engine, 'benchmarks', col)
        status = "✓" if exists else "✗"
        logger.info(f"  {status} {col}: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_good = False
    
    logger.info("\nChecking runs table...")
    for col in run_columns:
        exists = check_column_exists(engine, 'runs', col)
        status = "✓" if exists else "✗"
        logger.info(f"  {status} {col}: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_good = False
    
    if all_good:
        logger.info("\n✓ All columns verified successfully!")
    else:
        logger.warning("\n✗ Some columns are missing. Please check the errors above.")
    
    return all_good


def main():
    """Main migration function."""
    logger.info("="*60)
    logger.info("Retrieval Configuration Migration")
    logger.info("="*60)
    logger.info(f"Database URL: {DATABASE_URL}")
    logger.info("")
    
    # Create engine
    engine = create_engine(DATABASE_URL)
    
    try:
        # Run migration
        migrate_retrieval_config(engine)
        
        # Verify migration
        verify_migration(engine)
        
    except Exception as e:
        logger.error(f"Migration failed: {e}")
        return 1
    
    logger.info("\nMigration script completed.")
    return 0


if __name__ == "__main__":
    exit(main())

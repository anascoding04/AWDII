"""
Migration Script: Add Advanced Embedding Configuration Fields

This script adds normalization and deduplication configuration columns to the benchmarks table:
- normalize_embeddings: Whether to normalize embeddings to unit length (default: enabled)
- enable_deduplication: Whether to deduplicate chunks before embedding (default: disabled)
- dedup_strategy: Strategy for deduplication (exact/fuzzy/embedding)
- dedup_threshold: Similarity threshold for fuzzy/embedding deduplication (0-100)

Run this script once to update your database schema.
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


def add_advanced_embedding_columns(engine):
    """Add normalization and deduplication columns to benchmarks table."""
    
    columns_to_add = [
        {
            'name': 'normalize_embeddings',
            'definition': 'normalize_embeddings INTEGER DEFAULT 1',
            'description': 'Whether to normalize embeddings (1=true, 0=false)'
        },
        {
            'name': 'enable_deduplication',
            'definition': 'enable_deduplication INTEGER DEFAULT 0',
            'description': 'Whether to enable chunk deduplication (1=true, 0=false)'
        },
        {
            'name': 'dedup_strategy',
            'definition': "dedup_strategy VARCHAR(50) DEFAULT 'exact'",
            'description': 'Deduplication strategy (exact/fuzzy/embedding)'
        },
        {
            'name': 'dedup_threshold',
            'definition': 'dedup_threshold INTEGER DEFAULT 95',
            'description': 'Similarity threshold for deduplication (0-100, representing 0.0-1.0)'
        }
    ]
    
    with engine.connect() as conn:
        for col in columns_to_add:
            if not check_column_exists(engine, 'benchmarks', col['name']):
                logger.info(f"Adding column '{col['name']}' to benchmarks table...")
                try:
                    conn.execute(text(f"ALTER TABLE benchmarks ADD COLUMN {col['definition']}"))
                    conn.commit()
                    logger.info(f"✓ Added {col['name']}: {col['description']}")
                except Exception as e:
                    logger.error(f"✗ Error adding {col['name']}: {e}")
                    raise
            else:
                logger.info(f"Column '{col['name']}' already exists, skipping")


def verify_migration(engine):
    """Verify that all columns were added successfully."""
    logger.info("\n=== Verifying Migration ===")
    
    expected_columns = [
        'normalize_embeddings',
        'enable_deduplication', 
        'dedup_strategy',
        'dedup_threshold'
    ]
    
    all_exist = True
    for col in expected_columns:
        exists = check_column_exists(engine, 'benchmarks', col)
        status = "✓" if exists else "✗"
        logger.info(f"{status} {col}: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_exist = False
    
    return all_exist


def show_current_benchmarks(engine):
    """Display current benchmarks with new configuration fields."""
    logger.info("\n=== Current Benchmarks ===")
    
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT 
                id, 
                name, 
                chunk_size,
                overlap,
                model_name,
                normalize_embeddings,
                enable_deduplication,
                dedup_strategy,
                dedup_threshold
            FROM benchmarks
            ORDER BY id
        """))
        
        benchmarks = result.fetchall()
        
        if not benchmarks:
            logger.info("No benchmarks found in database")
            return
        
        for bm in benchmarks:
            logger.info(f"\nBenchmark ID: {bm[0]}")
            logger.info(f"  Name: {bm[1]}")
            logger.info(f"  Chunk Size: {bm[2]}")
            logger.info(f"  Overlap: {bm[3]}")
            logger.info(f"  Model: {bm[4]}")
            logger.info(f"  Normalize Embeddings: {'Enabled' if bm[5] == 1 else 'Disabled'}")
            logger.info(f"  Deduplication: {'Enabled' if bm[6] == 1 else 'Disabled'}")
            logger.info(f"  Dedup Strategy: {bm[7]}")
            logger.info(f"  Dedup Threshold: {bm[8]}% (={bm[8]/100.0:.2f})")


def main():
    """Main migration function."""
    logger.info("=== Advanced Embedding Configuration Migration ===")
    logger.info(f"Database URL: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else 'local'}")
    
    try:
        # Create engine
        engine = create_engine(DATABASE_URL)
        
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("✓ Database connection successful")
        
        # Add new columns
        logger.info("\n=== Adding New Columns ===")
        add_advanced_embedding_columns(engine)
        
        # Verify migration
        if verify_migration(engine):
            logger.info("\n✓ Migration completed successfully!")
        else:
            logger.error("\n✗ Migration incomplete - some columns are missing")
            return 1
        
        # Show current benchmarks with new fields
        show_current_benchmarks(engine)
        
        logger.info("\n=== Migration Summary ===")
        logger.info("Added 4 new columns to benchmarks table:")
        logger.info("  • normalize_embeddings (default: enabled)")
        logger.info("  • enable_deduplication (default: disabled)")
        logger.info("  • dedup_strategy (default: 'exact')")
        logger.info("  • dedup_threshold (default: 95)")
        logger.info("\nExisting benchmarks now have default values.")
        logger.info("You can now configure these settings in the UI!")
        
        return 0
        
    except Exception as e:
        logger.error(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

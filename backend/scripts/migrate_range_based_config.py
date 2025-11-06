"""
Migration Script: Convert to Range-Based Chunk and Overlap Configuration

This script migrates the embedding configuration from single values to range-based values:
- Replaces chunk_size with chunk_size_min, chunk_size_max, chunk_size_step
- Replaces overlap with overlap_pct_min, overlap_pct_max, overlap_pct_step (as percentages)

For existing benchmarks with single values, it creates a minimal range (min=max=existing value).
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


def migrate_to_range_based_config(engine):
    """Migrate from single chunk_size/overlap to range-based configuration."""
    
    with engine.connect() as conn:
        # Step 1: Check if old columns exist
        has_old_chunk_size = check_column_exists(engine, 'benchmarks', 'chunk_size')
        has_old_overlap = check_column_exists(engine, 'benchmarks', 'overlap')
        
        # Step 2: Add new range-based columns
        new_columns = [
            {
                'name': 'chunk_size_min',
                'definition': 'chunk_size_min INTEGER DEFAULT 256',
                'description': 'Minimum chunk size for grid search'
            },
            {
                'name': 'chunk_size_max',
                'definition': 'chunk_size_max INTEGER DEFAULT 1024',
                'description': 'Maximum chunk size for grid search'
            },
            {
                'name': 'chunk_size_step',
                'definition': 'chunk_size_step INTEGER DEFAULT 256',
                'description': 'Step size for chunk size iteration'
            },
            {
                'name': 'overlap_pct_min',
                'definition': 'overlap_pct_min INTEGER DEFAULT 0',
                'description': 'Minimum overlap percentage (0-100)'
            },
            {
                'name': 'overlap_pct_max',
                'definition': 'overlap_pct_max INTEGER DEFAULT 20',
                'description': 'Maximum overlap percentage (0-100)'
            },
            {
                'name': 'overlap_pct_step',
                'definition': 'overlap_pct_step INTEGER DEFAULT 10',
                'description': 'Step size for overlap percentage'
            }
        ]
        
        logger.info("=== Adding New Range-Based Columns ===")
        for col in new_columns:
            if not check_column_exists(engine, 'benchmarks', col['name']):
                logger.info(f"Adding column '{col['name']}'...")
                try:
                    conn.execute(text(f"ALTER TABLE benchmarks ADD COLUMN {col['definition']}"))
                    conn.commit()
                    logger.info(f"✓ Added {col['name']}: {col['description']}")
                except Exception as e:
                    logger.error(f"✗ Error adding {col['name']}: {e}")
                    raise
            else:
                logger.info(f"Column '{col['name']}' already exists, skipping")
        
        # Step 3: Migrate existing data if old columns exist
        if has_old_chunk_size or has_old_overlap:
            logger.info("\n=== Migrating Existing Data ===")
            
            # Get all benchmarks with old values
            result = conn.execute(text("""
                SELECT id, chunk_size, overlap 
                FROM benchmarks 
                WHERE chunk_size IS NOT NULL OR overlap IS NOT NULL
            """))
            
            benchmarks = result.fetchall()
            
            if benchmarks:
                logger.info(f"Found {len(benchmarks)} benchmarks to migrate")
                
                for bm in benchmarks:
                    bm_id, old_chunk_size, old_overlap = bm
                    
                    # Convert old values to range (min=max for backwards compatibility)
                    if old_chunk_size:
                        chunk_min = old_chunk_size
                        chunk_max = old_chunk_size
                        chunk_step = 128  # Default step
                    else:
                        chunk_min = 256
                        chunk_max = 1024
                        chunk_step = 256
                    
                    if old_overlap and old_chunk_size:
                        # Convert absolute overlap to percentage
                        overlap_pct = int((old_overlap / old_chunk_size) * 100)
                        overlap_pct = min(max(overlap_pct, 0), 100)  # Clamp to 0-100
                        pct_min = overlap_pct
                        pct_max = overlap_pct
                        pct_step = 10
                    else:
                        pct_min = 0
                        pct_max = 20
                        pct_step = 10
                    
                    # Update benchmark with new range values
                    conn.execute(text("""
                        UPDATE benchmarks 
                        SET chunk_size_min = :chunk_min,
                            chunk_size_max = :chunk_max,
                            chunk_size_step = :chunk_step,
                            overlap_pct_min = :pct_min,
                            overlap_pct_max = :pct_max,
                            overlap_pct_step = :pct_step
                        WHERE id = :bm_id
                    """), {
                        'chunk_min': chunk_min,
                        'chunk_max': chunk_max,
                        'chunk_step': chunk_step,
                        'pct_min': pct_min,
                        'pct_max': pct_max,
                        'pct_step': pct_step,
                        'bm_id': bm_id
                    })
                    
                    logger.info(f"  Benchmark {bm_id}: chunk_size {old_chunk_size} → {chunk_min}-{chunk_max}, overlap {old_overlap} → {pct_min}-{pct_max}%")
                
                conn.commit()
                logger.info(f"✓ Migrated {len(benchmarks)} benchmarks")
            else:
                logger.info("No existing benchmarks to migrate")
        
        # Step 4: Drop old columns (optional - comment out if you want to keep them)
        # if has_old_chunk_size:
        #     logger.info("\n=== Dropping Old Columns ===")
        #     try:
        #         conn.execute(text("ALTER TABLE benchmarks DROP COLUMN chunk_size"))
        #         conn.execute(text("ALTER TABLE benchmarks DROP COLUMN overlap"))
        #         conn.commit()
        #         logger.info("✓ Dropped old chunk_size and overlap columns")
        #     except Exception as e:
        #         logger.warning(f"Could not drop old columns: {e}")


def verify_migration(engine):
    """Verify that all new columns were added successfully."""
    logger.info("\n=== Verifying Migration ===")
    
    expected_columns = [
        'chunk_size_min',
        'chunk_size_max',
        'chunk_size_step',
        'overlap_pct_min',
        'overlap_pct_max',
        'overlap_pct_step'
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
    logger.info("\n=== Current Benchmark Configurations ===")
    
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT 
                id, 
                name,
                chunk_size_min,
                chunk_size_max,
                chunk_size_step,
                overlap_pct_min,
                overlap_pct_max,
                overlap_pct_step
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
            logger.info(f"  Chunk Size Range: {bm[2]} to {bm[3]} (step: {bm[4]})")
            logger.info(f"  Overlap % Range: {bm[5]}% to {bm[6]}% (step: {bm[7]}%)")
            
            num_chunk_configs = ((bm[3] - bm[2]) // bm[4]) + 1 if bm[2] and bm[3] and bm[4] else 0
            num_overlap_configs = ((bm[6] - bm[5]) // bm[7]) + 1 if bm[5] is not None and bm[6] is not None and bm[7] else 0
            total_configs = num_chunk_configs * num_overlap_configs
            
            logger.info(f"  Total Configurations: {total_configs}")


def main():
    """Main migration function."""
    logger.info("=== Range-Based Configuration Migration ===")
    logger.info(f"Database URL: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else 'local'}")
    
    try:
        # Create engine
        engine = create_engine(DATABASE_URL)
        
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("✓ Database connection successful")
        
        # Perform migration
        migrate_to_range_based_config(engine)
        
        # Verify migration
        if verify_migration(engine):
            logger.info("\n✓ Migration completed successfully!")
        else:
            logger.error("\n✗ Migration incomplete - some columns are missing")
            return 1
        
        # Show current benchmarks
        show_current_benchmarks(engine)
        
        logger.info("\n=== Migration Summary ===")
        logger.info("Added 6 new columns to benchmarks table:")
        logger.info("  • chunk_size_min, chunk_size_max, chunk_size_step")
        logger.info("  • overlap_pct_min, overlap_pct_max, overlap_pct_step")
        logger.info("\nExisting benchmarks migrated to range-based configuration.")
        logger.info("Old chunk_size and overlap columns preserved for backwards compatibility.")
        logger.info("\n✨ Ready to run grid search benchmarks!")
        
        return 0
        
    except Exception as e:
        logger.error(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

"""
Migration Script: Add Document Information to Runs Table

This script adds document metadata fields to the runs table:
- document_name: Original filename of uploaded document
- document_size: File size in bytes
- text_length: Length of extracted text in characters

Run this script once to update your database schema.
"""

import sys
import os

# Add parent directory to path to import app modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sqlalchemy import create_engine, text, inspect
from app.config import DATABASE_URL
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_column_exists(engine, table_name: str, column_name: str) -> bool:
    """Check if a column exists in a table."""
    inspector = inspect(engine)
    columns = [col['name'] for col in inspector.get_columns(table_name)]
    return column_name in columns


def add_document_columns(engine):
    """Add document information columns to runs table."""
    
    columns_to_add = [
        {
            'name': 'document_name',
            'definition': 'document_name VARCHAR(500) DEFAULT NULL',
            'description': 'Original filename of uploaded document'
        },
        {
            'name': 'document_size',
            'definition': 'document_size INTEGER DEFAULT NULL',
            'description': 'File size in bytes'
        },
        {
            'name': 'text_length',
            'definition': 'text_length INTEGER DEFAULT NULL',
            'description': 'Length of extracted text in characters'
        }
    ]
    
    with engine.connect() as conn:
        for col in columns_to_add:
            if not check_column_exists(engine, 'runs', col['name']):
                logger.info(f"Adding column '{col['name']}' to runs table...")
                try:
                    conn.execute(text(f"ALTER TABLE runs ADD COLUMN {col['definition']}"))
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
        'document_name',
        'document_size',
        'text_length'
    ]
    
    all_exist = True
    for col in expected_columns:
        exists = check_column_exists(engine, 'runs', col)
        status = "✓" if exists else "✗"
        logger.info(f"{status} {col}: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_exist = False
    
    return all_exist


def main():
    """Main migration function."""
    logger.info("=== Document Information Migration ===")
    logger.info(f"Database URL: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else 'local'}")
    
    try:
        # Create engine
        engine = create_engine(DATABASE_URL)
        
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("✓ Database connection successful")
        
        # Add new columns
        logger.info("\n=== Adding New Columns to 'runs' Table ===")
        add_document_columns(engine)
        
        # Verify migration
        if verify_migration(engine):
            logger.info("\n✓ Migration completed successfully!")
        else:
            logger.error("\n✗ Migration incomplete - some columns are missing")
            return 1
        
        logger.info("\n=== Migration Summary ===")
        logger.info("Added 3 new columns to runs table:")
        logger.info("  • document_name (filename)")
        logger.info("  • document_size (bytes)")
        logger.info("  • text_length (characters)")
        logger.info("\nReady to upload documents and run embedding benchmarks!")
        
        return 0
        
    except Exception as e:
        logger.error(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

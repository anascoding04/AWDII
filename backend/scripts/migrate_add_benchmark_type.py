"""
Database migration script to add benchmark_type column to benchmarks table.
Run this once to update existing databases.
"""
import sys
from pathlib import Path

# Add parent directory to path to import app modules
sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.database import engine
from app.config import DATABASE_URL

def migrate():
    """Add benchmark_type column to benchmarks table."""
    print("Starting migration...")
    print(f"Database: {DATABASE_URL}")
    
    try:
        with engine.connect() as conn:
            # Check if column already exists
            result = conn.execute(text("""
                SELECT COUNT(*) 
                FROM information_schema.COLUMNS 
                WHERE TABLE_SCHEMA = DATABASE()
                AND TABLE_NAME = 'benchmarks' 
                AND COLUMN_NAME = 'benchmark_type'
            """))
            
            column_exists = result.scalar() > 0
            
            if column_exists:
                print("✓ Column 'benchmark_type' already exists. No migration needed.")
                return
            
            # Add the new column with default value
            print("Adding 'benchmark_type' column...")
            conn.execute(text("""
                ALTER TABLE benchmarks 
                ADD COLUMN benchmark_type ENUM('embedding_retrieval', 'llm') 
                NOT NULL DEFAULT 'embedding_retrieval'
            """))
            conn.commit()
            
            print("✓ Migration completed successfully!")
            print("  - Added 'benchmark_type' column to 'benchmarks' table")
            print("  - Default value set to 'embedding_retrieval' for existing records")
            
    except Exception as e:
        print(f"✗ Migration failed: {e}")
        raise

if __name__ == "__main__":
    migrate()

"""
Fix migration script to correct benchmark_type enum values.
Drops and recreates the column with correct lowercase values.
"""
import sys
from pathlib import Path

# Add parent directory to path to import app modules
sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.database import engine
from app.config import DATABASE_URL

def migrate():
    """Fix benchmark_type enum values to use lowercase."""
    print("Starting fix migration...")
    print(f"Database: {DATABASE_URL}")
    
    try:
        with engine.connect() as conn:
            # Drop the existing column
            print("Dropping existing benchmark_type column...")
            conn.execute(text("""
                ALTER TABLE benchmarks 
                DROP COLUMN benchmark_type
            """))
            conn.commit()
            
            # Add the column back with correct enum values
            print("Adding benchmark_type column with correct values...")
            conn.execute(text("""
                ALTER TABLE benchmarks 
                ADD COLUMN benchmark_type ENUM('embedding_retrieval', 'llm') 
                NOT NULL DEFAULT 'embedding_retrieval'
            """))
            conn.commit()
            
            print("✓ Fix migration completed successfully!")
            print("  - Recreated 'benchmark_type' column with correct enum values")
            print("  - Values: 'embedding_retrieval', 'llm' (lowercase)")
            
    except Exception as e:
        print(f"✗ Fix migration failed: {e}")
        raise

if __name__ == "__main__":
    migrate()

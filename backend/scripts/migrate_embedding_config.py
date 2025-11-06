"""
Migration Script: Add Embedding Configuration Fields

Adds the following columns:
- benchmarks table: chunk_size, overlap, model_name
- runs table: embedding_quality_score, embedding_metrics

This migration preserves all existing data.
"""
import os
import sys
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    print("Error: DATABASE_URL not found in environment variables")
    sys.exit(1)

def run_migration():
    """Run the migration to add embedding configuration fields."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        print("Starting migration...")
        
        # Add columns to benchmarks table
        print("\n1. Adding columns to benchmarks table...")
        
        try:
            # Check if columns already exist
            result = conn.execute(text("""
                SELECT COLUMN_NAME 
                FROM INFORMATION_SCHEMA.COLUMNS 
                WHERE TABLE_NAME = 'benchmarks' 
                AND COLUMN_NAME IN ('chunk_size', 'overlap', 'model_name')
            """))
            existing_columns = [row[0] for row in result]
            
            if 'chunk_size' not in existing_columns:
                conn.execute(text("""
                    ALTER TABLE benchmarks 
                    ADD COLUMN chunk_size INT NULL
                """))
                print("   ✓ Added chunk_size column")
            else:
                print("   - chunk_size column already exists")
            
            if 'overlap' not in existing_columns:
                conn.execute(text("""
                    ALTER TABLE benchmarks 
                    ADD COLUMN overlap INT NULL
                """))
                print("   ✓ Added overlap column")
            else:
                print("   - overlap column already exists")
            
            if 'model_name' not in existing_columns:
                conn.execute(text("""
                    ALTER TABLE benchmarks 
                    ADD COLUMN model_name VARCHAR(500) NULL
                """))
                print("   ✓ Added model_name column")
            else:
                print("   - model_name column already exists")
            
            conn.commit()
            
        except Exception as e:
            print(f"   ✗ Error adding columns to benchmarks: {e}")
            conn.rollback()
            raise
        
        # Add columns to runs table
        print("\n2. Adding columns to runs table...")
        
        try:
            # Check if columns already exist
            result = conn.execute(text("""
                SELECT COLUMN_NAME 
                FROM INFORMATION_SCHEMA.COLUMNS 
                WHERE TABLE_NAME = 'runs' 
                AND COLUMN_NAME IN ('embedding_quality_score', 'embedding_metrics')
            """))
            existing_columns = [row[0] for row in result]
            
            if 'embedding_quality_score' not in existing_columns:
                conn.execute(text("""
                    ALTER TABLE runs 
                    ADD COLUMN embedding_quality_score INT NULL
                """))
                print("   ✓ Added embedding_quality_score column")
            else:
                print("   - embedding_quality_score column already exists")
            
            if 'embedding_metrics' not in existing_columns:
                conn.execute(text("""
                    ALTER TABLE runs 
                    ADD COLUMN embedding_metrics TEXT NULL
                """))
                print("   ✓ Added embedding_metrics column")
            else:
                print("   - embedding_metrics column already exists")
            
            conn.commit()
            
        except Exception as e:
            print(f"   ✗ Error adding columns to runs: {e}")
            conn.rollback()
            raise
        
        print("\n✅ Migration completed successfully!")
        print("\nSummary:")
        print("- benchmarks table: Added chunk_size, overlap, model_name")
        print("- runs table: Added embedding_quality_score, embedding_metrics")
        print("\nAll existing data has been preserved.")


def verify_migration():
    """Verify the migration was successful."""
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        print("\n" + "="*60)
        print("VERIFICATION")
        print("="*60)
        
        # Check benchmarks table
        print("\nBenchmarks table structure:")
        result = conn.execute(text("""
            SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE
            FROM INFORMATION_SCHEMA.COLUMNS 
            WHERE TABLE_NAME = 'benchmarks'
            ORDER BY ORDINAL_POSITION
        """))
        
        for row in result:
            nullable = "NULL" if row[2] == "YES" else "NOT NULL"
            print(f"  - {row[0]}: {row[1]} ({nullable})")
        
        # Check runs table
        print("\nRuns table structure:")
        result = conn.execute(text("""
            SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE
            FROM INFORMATION_SCHEMA.COLUMNS 
            WHERE TABLE_NAME = 'runs'
            ORDER BY ORDINAL_POSITION
        """))
        
        for row in result:
            nullable = "NULL" if row[2] == "YES" else "NOT NULL"
            print(f"  - {row[0]}: {row[1]} ({nullable})")
        
        # Count records
        print("\nData counts:")
        result = conn.execute(text("SELECT COUNT(*) FROM benchmarks"))
        benchmark_count = result.scalar()
        print(f"  - Benchmarks: {benchmark_count}")
        
        result = conn.execute(text("SELECT COUNT(*) FROM runs"))
        run_count = result.scalar()
        print(f"  - Runs: {run_count}")
        
        print("\n✅ Verification complete!")


if __name__ == "__main__":
    print("="*60)
    print("EMBEDDING CONFIGURATION MIGRATION")
    print("="*60)
    print(f"Database: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else 'local'}")
    print("="*60)
    
    try:
        run_migration()
        verify_migration()
    except Exception as e:
        print(f"\n❌ Migration failed: {e}")
        sys.exit(1)

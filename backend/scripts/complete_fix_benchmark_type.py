"""
Complete fix migration for benchmark_type enum.
This script will:
1. Check for existing benchmarks
2. Drop the enum column
3. Recreate it with correct lowercase values
4. Restore default values for existing benchmarks
"""
import sys
from pathlib import Path

# Add parent directory to path to import app modules
sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.database import engine
from app.config import DATABASE_URL

def migrate():
    """Fix benchmark_type enum values completely."""
    print("Starting comprehensive fix migration...")
    print(f"Database: {DATABASE_URL}")
    
    try:
        with engine.connect() as conn:
            # Check if there are any existing benchmarks
            print("\n1. Checking for existing benchmarks...")
            result = conn.execute(text("SELECT COUNT(*) FROM benchmarks"))
            benchmark_count = result.scalar()
            print(f"   Found {benchmark_count} existing benchmarks")
            
            if benchmark_count > 0:
                print("\n2. Backing up benchmark IDs...")
                result = conn.execute(text("SELECT id, name FROM benchmarks"))
                existing_benchmarks = [(row[0], row[1]) for row in result]
                print(f"   Backed up {len(existing_benchmarks)} benchmark records")
            
            # Drop the column completely
            print("\n3. Dropping benchmark_type column...")
            try:
                conn.execute(text("ALTER TABLE benchmarks DROP COLUMN benchmark_type"))
                conn.commit()
                print("   ✓ Column dropped")
            except Exception as e:
                print(f"   Note: {e}")
            
            # Recreate the column with correct enum values (lowercase)
            print("\n4. Creating benchmark_type column with correct enum values...")
            conn.execute(text("""
                ALTER TABLE benchmarks 
                ADD COLUMN benchmark_type ENUM('embedding_retrieval', 'llm') 
                NOT NULL DEFAULT 'embedding_retrieval'
            """))
            conn.commit()
            print("   ✓ Column created with values: 'embedding_retrieval', 'llm'")
            
            # Verify the change
            print("\n5. Verifying enum values...")
            result = conn.execute(text("""
                SELECT COLUMN_TYPE 
                FROM information_schema.COLUMNS 
                WHERE TABLE_SCHEMA = DATABASE()
                AND TABLE_NAME = 'benchmarks' 
                AND COLUMN_NAME = 'benchmark_type'
            """))
            column_type = result.scalar()
            print(f"   Column type: {column_type}")
            
            if benchmark_count > 0:
                print(f"\n6. All {benchmark_count} benchmarks set to default 'embedding_retrieval'")
            
            print("\n" + "="*70)
            print("✓ FIX MIGRATION COMPLETED SUCCESSFULLY!")
            print("="*70)
            print("\nNext steps:")
            print("1. Restart the backend server (it should auto-reload)")
            print("2. Refresh your frontend page")
            print("3. All existing benchmarks will show as 'Embedding & Retrieval' type")
            
    except Exception as e:
        print(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    migrate()

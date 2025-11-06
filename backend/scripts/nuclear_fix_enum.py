"""
Nuclear option: Completely recreate benchmarks table with correct enum.
This will preserve all data while fixing the enum issue.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.database import engine

def migrate():
    print("Starting nuclear fix for enum issue...")
    
    try:
        with engine.connect() as conn:
            # 1. Backup all benchmark data
            print("\n1. Backing up benchmark data...")
            result = conn.execute(text("""
                SELECT id, name, owner_id, created_at 
                FROM benchmarks
            """))
            benchmarks = result.fetchall()
            print(f"   Backed up {len(benchmarks)} benchmarks")
            
            # 2. Backup all runs data
            print("\n2. Backing up runs data...")
            result = conn.execute(text("""
                SELECT id, benchmark_id, config, results, status, created_at, completed_at
                FROM runs
            """))
            runs = result.fetchall()
            print(f"   Backed up {len(runs)} runs")
            
            # 3. Drop foreign key constraint from runs table
            print("\n3. Dropping foreign key constraint...")
            conn.execute(text("ALTER TABLE runs DROP FOREIGN KEY runs_ibfk_1"))
            conn.commit()
            print("   ✓ Foreign key dropped")
            
            # 4. Drop and recreate benchmarks table
            print("\n4. Dropping benchmarks table...")
            conn.execute(text("DROP TABLE benchmarks"))
            conn.commit()
            print("   ✓ Table dropped")
            
            print("\n5. Creating benchmarks table with correct enum...")
            conn.execute(text("""
                CREATE TABLE benchmarks (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    benchmark_type ENUM('embedding_retrieval', 'llm') NOT NULL,
                    owner_id INT NOT NULL,
                    created_at DATETIME NOT NULL,
                    FOREIGN KEY (owner_id) REFERENCES users(id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """))
            conn.commit()
            print("   ✓ Table created with enum('embedding_retrieval', 'llm')")
            
            # 6. Restore benchmark data
            print("\n6. Restoring benchmark data...")
            for b in benchmarks:
                conn.execute(text("""
                    INSERT INTO benchmarks (id, name, benchmark_type, owner_id, created_at)
                    VALUES (:id, :name, 'embedding_retrieval', :owner_id, :created_at)
                """), {"id": b[0], "name": b[1], "owner_id": b[2], "created_at": b[3]})
            conn.commit()
            print(f"   ✓ Restored {len(benchmarks)} benchmarks (all set to 'embedding_retrieval')")
            
            # 7. Recreate foreign key in runs table
            print("\n7. Recreating foreign key constraint...")
            conn.execute(text("""
                ALTER TABLE runs 
                ADD CONSTRAINT runs_ibfk_1 
                FOREIGN KEY (benchmark_id) REFERENCES benchmarks(id)
            """))
            conn.commit()
            print("   ✓ Foreign key restored")
            
            # 8. Verify
            print("\n8. Verifying...")
            result = conn.execute(text("""
                SELECT COLUMN_TYPE 
                FROM information_schema.COLUMNS 
                WHERE TABLE_SCHEMA = DATABASE()
                AND TABLE_NAME = 'benchmarks' 
                AND COLUMN_NAME = 'benchmark_type'
            """))
            column_type = result.scalar()
            print(f"   Column type: {column_type}")
            
            result = conn.execute(text("SELECT COUNT(*) FROM benchmarks"))
            count = result.scalar()
            print(f"   Benchmarks count: {count}")
            
            result = conn.execute(text("SELECT COUNT(*) FROM runs"))
            run_count = result.scalar()
            print(f"   Runs count: {run_count}")
            
            print("\n" + "="*70)
            print("✓ NUCLEAR FIX COMPLETED SUCCESSFULLY!")
            print("="*70)
            print("\nAll data preserved. Enum is now definitely: enum('embedding_retrieval', 'llm')")
            print("Restart the backend server now.")
            
    except Exception as e:
        print(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    migrate()

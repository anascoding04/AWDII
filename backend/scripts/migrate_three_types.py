"""
Migration to update benchmark_type enum to three separate types.
Changes from: embedding_retrieval, llm
To: embedding, retrieval, llm
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.database import engine

def migrate():
    print("Migrating benchmark_type enum to three types...")
    
    try:
        with engine.connect() as conn:
            # Check existing benchmarks
            print("\n1. Checking existing benchmarks...")
            result = conn.execute(text("SELECT id, name, benchmark_type FROM benchmarks"))
            benchmarks = result.fetchall()
            print(f"   Found {len(benchmarks)} benchmarks")
            for b in benchmarks:
                print(f"   - ID: {b[0]}, Name: {b[1]}, Type: {b[2]}")
            
            # Drop foreign key constraint
            print("\n2. Dropping foreign key constraint...")
            conn.execute(text("ALTER TABLE runs DROP FOREIGN KEY runs_ibfk_1"))
            conn.commit()
            print("   ✓ Foreign key dropped")
            
            # Drop benchmarks table
            print("\n3. Dropping benchmarks table...")
            conn.execute(text("DROP TABLE benchmarks"))
            conn.commit()
            print("   ✓ Table dropped")
            
            # Recreate with new enum
            print("\n4. Creating benchmarks table with new enum...")
            conn.execute(text("""
                CREATE TABLE benchmarks (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    benchmark_type ENUM('embedding', 'retrieval', 'llm') NOT NULL,
                    owner_id INT NOT NULL,
                    created_at DATETIME NOT NULL,
                    FOREIGN KEY (owner_id) REFERENCES users(id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """))
            conn.commit()
            print("   ✓ Table created with enum('embedding', 'retrieval', 'llm')")
            
            # Restore benchmarks - convert embedding_retrieval to embedding
            print("\n5. Restoring benchmarks...")
            for b in benchmarks:
                # Map old types to new types
                old_type = b[2]
                if old_type == 'embedding_retrieval':
                    new_type = 'embedding'
                else:
                    new_type = old_type  # 'llm' stays the same
                
                conn.execute(text("""
                    INSERT INTO benchmarks (id, name, benchmark_type, owner_id, created_at)
                    VALUES (:id, :name, :type, :owner_id, NOW())
                """), {"id": b[0], "name": b[1], "type": new_type, "owner_id": 1})
                print(f"   - Migrated '{b[1]}': {old_type} → {new_type}")
            conn.commit()
            print(f"   ✓ Restored {len(benchmarks)} benchmarks")
            
            # Recreate foreign key
            print("\n6. Recreating foreign key constraint...")
            conn.execute(text("""
                ALTER TABLE runs 
                ADD CONSTRAINT runs_ibfk_1 
                FOREIGN KEY (benchmark_id) REFERENCES benchmarks(id)
            """))
            conn.commit()
            print("   ✓ Foreign key restored")
            
            # Verify
            print("\n7. Verifying...")
            result = conn.execute(text("""
                SELECT COLUMN_TYPE 
                FROM information_schema.COLUMNS 
                WHERE TABLE_SCHEMA = DATABASE()
                AND TABLE_NAME = 'benchmarks' 
                AND COLUMN_NAME = 'benchmark_type'
            """))
            column_type = result.scalar()
            print(f"   Column type: {column_type}")
            
            result = conn.execute(text("SELECT id, name, benchmark_type FROM benchmarks"))
            final_benchmarks = result.fetchall()
            print(f"\n   Final benchmarks:")
            for b in final_benchmarks:
                print(f"   - ID: {b[0]}, Name: {b[1]}, Type: {b[2]}")
            
            print("\n" + "="*70)
            print("✓ MIGRATION COMPLETED SUCCESSFULLY!")
            print("="*70)
            print("\nBenchmark types are now: embedding, retrieval, llm")
            print("Restart the backend server.")
            
    except Exception as e:
        print(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    migrate()

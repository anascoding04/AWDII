"""
Verify the actual database enum values.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.database import engine

def verify():
    print("Verifying database enum values...")
    
    with engine.connect() as conn:
        # Check the actual enum definition
        result = conn.execute(text("""
            SELECT COLUMN_TYPE 
            FROM information_schema.COLUMNS 
            WHERE TABLE_SCHEMA = DATABASE()
            AND TABLE_NAME = 'benchmarks' 
            AND COLUMN_NAME = 'benchmark_type'
        """))
        column_type = result.scalar()
        print(f"\nColumn type in database: {column_type}")
        
        # Check actual values in the table
        result = conn.execute(text("SELECT id, name, benchmark_type FROM benchmarks"))
        benchmarks = result.fetchall()
        print(f"\nExisting benchmarks ({len(benchmarks)}):")
        for b in benchmarks:
            print(f"  ID: {b[0]}, Name: {b[1]}, Type: '{b[2]}'")
        
        # Try to insert a test value
        print("\nTesting insert with 'llm' value...")
        try:
            conn.execute(text("INSERT INTO benchmarks (name, benchmark_type, owner_id) VALUES ('TEST', 'llm', 1)"))
            conn.execute(text("DELETE FROM benchmarks WHERE name = 'TEST'"))
            conn.commit()
            print("✓ Insert test successful - enum accepts 'llm'")
        except Exception as e:
            print(f"✗ Insert test failed: {e}")

if __name__ == "__main__":
    verify()

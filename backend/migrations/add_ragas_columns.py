#!/usr/bin/env python3
"""
Migration script to add RAGAS columns to benchmarks table.

Run this script to add the ragas_model and ragas_num_questions columns
to the existing benchmarks table.

Usage:
    python3 migrations/add_ragas_columns.py
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymysql
import re
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get DATABASE_URL from environment
DATABASE_URL = os.getenv('DATABASE_URL')
if not DATABASE_URL:
    print("ERROR: DATABASE_URL not found in environment variables")
    sys.exit(1)

# Extract connection details from DATABASE_URL
# Format: mysql+pymysql://user:password@host:port/database
match = re.match(r'mysql\+pymysql://([^:]+):([^@]+)@([^:]+):(\d+)/(.+)', DATABASE_URL)
if not match:
    print("ERROR: Could not parse DATABASE_URL")
    sys.exit(1)

user, password, host, port, database = match.groups()

try:
    # Connect to database
    print(f"Connecting to database {database} on {host}...")
    conn = pymysql.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=database,
        charset='utf8mb4'
    )
    
    cursor = conn.cursor()
    
    # Check if columns exist
    cursor.execute("""
        SELECT COLUMN_NAME 
        FROM INFORMATION_SCHEMA.COLUMNS 
        WHERE TABLE_SCHEMA = %s 
        AND TABLE_NAME = 'benchmarks' 
        AND COLUMN_NAME IN ('ragas_model', 'ragas_num_questions')
    """, (database,))
    
    existing = [row[0] for row in cursor.fetchall()]
    
    # Add columns if they don't exist
    if 'ragas_model' not in existing:
        print('Adding ragas_model column...')
        cursor.execute("""
            ALTER TABLE benchmarks 
            ADD COLUMN ragas_model VARCHAR(500) NULL
        """)
        print('✓ ragas_model column added')
    else:
        print('✓ ragas_model column already exists')
    
    if 'ragas_num_questions' not in existing:
        print('Adding ragas_num_questions column...')
        cursor.execute("""
            ALTER TABLE benchmarks 
            ADD COLUMN ragas_num_questions INT NULL DEFAULT 10
        """)
        print('✓ ragas_num_questions column added')
    else:
        print('✓ ragas_num_questions column already exists')
    
    conn.commit()
    cursor.close()
    conn.close()
    print('\n✅ Migration completed successfully!')
    
except Exception as e:
    print(f'\n❌ Migration failed: {e}')
    sys.exit(1)



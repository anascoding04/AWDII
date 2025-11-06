"""
Configuration module for the RAG Benchmark API.
Loads environment variables and exports application settings.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Get the backend directory path
BACKEND_DIR = Path(__file__).parent.parent
ENV_FILE = BACKEND_DIR / ".env"

# Load environment variables from .env file
load_dotenv(ENV_FILE)

# Database configuration
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://user:password@localhost:3306/rag_benchmark"
)

# JWT configuration
JWT_SECRET_KEY = os.getenv(
    "JWT_SECRET_KEY",
    "your-secret-key-change-this-in-production"
)
JWT_ALGORITHM = "HS256"

# JWT token expiration time (in minutes)
JWT_ACCESS_TOKEN_EXPIRE_MINUTES = 60  # 1 hour

"""
Database setup and session management.
Creates SQLAlchemy engine, session factory, and declarative base.
"""
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from app.config import DATABASE_URL

# Create SQLAlchemy engine
engine_kwargs = {
    "pool_pre_ping": True,
    "echo": False,
}

# For MySQL, lower contention by using READ COMMITTED isolation level
try:
    if DATABASE_URL.startswith("mysql"):
        engine_kwargs["isolation_level"] = "READ COMMITTED"
except Exception:
    # Fallback silently if DATABASE_URL is not a string or missing
    pass

try:
    engine = create_engine(
        DATABASE_URL,
        **engine_kwargs
    )
except Exception as e:
    # Fallback to default engine creation if custom kwargs not accepted
    print(f"Warning: failed to create engine with custom kwargs ({e}). Falling back to defaults.")
    engine = create_engine(DATABASE_URL)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create declarative base for models
Base = declarative_base()


def get_db():
    """
    Dependency function that yields database sessions.
    Ensures proper session cleanup after request completion.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

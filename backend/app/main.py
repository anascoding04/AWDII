"""
Main FastAPI application.
Configures the app, includes routers, and creates database tables.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.database import engine, Base
from app.routers import auth, benchmarks, chat
import logging

logger = logging.getLogger(__name__)

# Try to create database tables on startup
try:
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created successfully")
except Exception as e:
    logger.warning(f"Could not create database tables on startup: {e}")
    logger.warning("Tables will be created on first database operation")

# Create FastAPI application
app = FastAPI(
    title="RAG Benchmark API",
    description="Backend API for RAG benchmarking web application",
    version="1.0.0"
)

# Configure CORS for development
# TODO: Restrict origins in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router)
app.include_router(benchmarks.router)
app.include_router(chat.router)


@app.get("/")
def root():
    """
    Root endpoint returning API status.
    
    Returns:
        Status message
    """
    return {"message": "RAG Benchmark API running"}


@app.get("/health")
def health_check():
    """
    Health check endpoint for monitoring.
    
    Returns:
        Health status
    """
    return {"status": "healthy"}

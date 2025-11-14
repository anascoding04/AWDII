"""
Main FastAPI application.
Configures the app, includes routers, and creates database tables.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.database import engine, Base
from app.routers import auth, benchmarks, chat, documents
import logging

logger = logging.getLogger(__name__)


def init_db():
    """Initialize database tables safely, logging but not crashing app if engine unavailable."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.warning(f"Could not create database tables on startup: {e}")
        logger.warning("Tables will be created on first database operation")


def create_app() -> FastAPI:
    """Factory to create FastAPI app. Ensures initialization order is respected."""
    init_db()
    application = FastAPI(
        title="RAG Benchmark API",
        description="Backend API for RAG benchmarking web application",
        version="1.0.0",
    )
    # Configure CORS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Routers
    application.include_router(auth.router)
    application.include_router(documents.router)
    application.include_router(benchmarks.router)
    application.include_router(chat.router)
    return application


# Exposed ASGI app object for uvicorn
app = create_app()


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

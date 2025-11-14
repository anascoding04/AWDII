"""
Documents API Router

Endpoints for uploading, managing, and retrieving documents.
"""
import os
import shutil
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from sqlalchemy.orm import Session
from sqlalchemy import func

from app import models, schemas, crud
from app.deps import get_current_user, get_db
from app.utils.text_extraction import extract_text_from_file

router = APIRouter(prefix="/documents", tags=["documents"])

# Directory for storing uploaded files
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/", response_model=schemas.DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user)
):
    """
    Upload a new document.
    
    Accepts PDF, DOCX, TXT files, extracts text, and stores metadata.
    """
    # Validate file type
    allowed_extensions = {'.pdf', '.txt', '.docx'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File type not supported. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Create user-specific directory
    user_upload_dir = os.path.join(UPLOAD_DIR, f"user_{current_user.id}")
    os.makedirs(user_upload_dir, exist_ok=True)
    
    # Generate unique filename
    import time
    timestamp = int(time.time() * 1000)
    safe_filename = f"{timestamp}_{file.filename}"
    file_path = os.path.join(user_upload_dir, safe_filename)
    
    try:
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        file_size = os.path.getsize(file_path)
        
        # Extract text
        extracted_text = extract_text_from_file(file_path)
        character_count = len(extracted_text) if extracted_text else 0
        
        # Create document record
        document_data = schemas.DocumentCreate(
            filename=file.filename,
            file_type=file.content_type or file_ext,
            file_size=file_size,
            extracted_text=extracted_text,
            character_count=character_count
        )
        
        document = crud.create_document(
            db=db,
            document=document_data,
            owner_id=current_user.id,
            file_path=file_path
        )
        
        return document
        
    except Exception as e:
        # Clean up file if database operation fails
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to upload document: {str(e)}"
        )


@router.get("/", response_model=List[schemas.DocumentResponse])
def get_documents(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user)
):
    """
    Get all documents for the current user with benchmark counts.
    """
    documents = crud.get_documents_by_owner(db, current_user.id)
    
    # Add benchmark counts to each document
    result = []
    for doc in documents:
        # Count benchmarks by type
        benchmark_counts = db.query(
            models.Benchmark.benchmark_type,
            func.count(models.Benchmark.id)
        ).filter(
            models.Benchmark.document_id == doc.id
        ).group_by(
            models.Benchmark.benchmark_type
        ).all()
        
        # Convert to dict
        count_dict = {bt.value: 0 for bt in models.BenchmarkType}
        for bench_type, count in benchmark_counts:
            count_dict[bench_type.value] = count
        
        # Create response with counts
        doc_dict = {
            "id": doc.id,
            "owner_id": doc.owner_id,
            "filename": doc.filename,
            "file_path": doc.file_path,
            "file_size": doc.file_size,
            "file_type": doc.file_type,
            "character_count": doc.character_count,
            "created_at": doc.created_at,
            "benchmark_count": count_dict
        }
        result.append(schemas.DocumentResponse(**doc_dict))
    
    return result


@router.get("/{document_id}", response_model=schemas.DocumentResponse)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user)
):
    """
    Get a specific document by ID.
    """
    document = crud.get_document_by_id(db, document_id)
    
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )
    
    if document.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this document"
        )
    
    # Add benchmark counts
    benchmark_counts = db.query(
        models.Benchmark.benchmark_type,
        func.count(models.Benchmark.id)
    ).filter(
        models.Benchmark.document_id == document_id
    ).group_by(
        models.Benchmark.benchmark_type
    ).all()
    
    count_dict = {bt.value: 0 for bt in models.BenchmarkType}
    for bench_type, count in benchmark_counts:
        count_dict[bench_type.value] = count
    
    doc_dict = {
        "id": document.id,
        "owner_id": document.owner_id,
        "filename": document.filename,
        "file_path": document.file_path,
        "file_size": document.file_size,
        "file_type": document.file_type,
        "character_count": document.character_count,
        "created_at": document.created_at,
        "benchmark_count": count_dict
    }
    
    return schemas.DocumentResponse(**doc_dict)


@router.get("/{document_id}/benchmarks", response_model=List[schemas.BenchmarkRead])
def get_document_benchmarks(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user)
):
    """
    Get all benchmarks for a specific document.
    """
    document = crud.get_document_by_id(db, document_id)
    
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )
    
    if document.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this document"
        )
    
    benchmarks = crud.get_benchmarks_by_document(db, document_id)
    return benchmarks


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user)
):
    """
    Delete a document and all associated benchmarks.
    """
    document = crud.get_document_by_id(db, document_id)
    
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )
    
    if document.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to delete this document"
        )
    
    # Delete the physical file
    if os.path.exists(document.file_path):
        try:
            os.remove(document.file_path)
        except Exception as e:
            print(f"Warning: Failed to delete file {document.file_path}: {e}")
    
    # Delete database record (cascades to benchmarks)
    crud.delete_document(db, document_id)
    
    return None

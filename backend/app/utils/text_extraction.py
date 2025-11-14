"""
Text extraction utilities for various document formats.
Supports TXT, PDF, and DOCX files.
"""
import io
import os
from typing import Optional
from fastapi import UploadFile
import PyPDF2
from docx import Document


class TextExtractionError(Exception):
    """Custom exception for text extraction errors."""
    pass


def extract_text_from_file(file_path: str) -> str:
    """
    Extract text from a file path based on file extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Extracted text content
        
    Raises:
        TextExtractionError: If extraction fails or file type unsupported
    """
    if not os.path.exists(file_path):
        raise TextExtractionError(f"File not found: {file_path}")
    
    # Read file content
    with open(file_path, 'rb') as f:
        content = f.read()
    
    # Get file extension
    filename = file_path.lower()
    
    try:
        if filename.endswith('.txt'):
            return extract_text_from_txt(content)
        elif filename.endswith('.pdf'):
            return extract_text_from_pdf(content)
        elif filename.endswith('.docx'):
            return extract_text_from_docx(content)
        else:
            raise TextExtractionError(
                f"Unsupported file type. Supported formats: .txt, .pdf, .docx"
            )
    except TextExtractionError:
        raise
    except Exception as e:
        raise TextExtractionError(f"Failed to extract text from {filename}: {str(e)}")


async def extract_text_from_upload(file: UploadFile) -> str:
    """
    Extract text from uploaded file based on file type.
    
    Args:
        file: FastAPI UploadFile object
        
    Returns:
        Extracted text content
        
    Raises:
        TextExtractionError: If extraction fails or file type unsupported
    """
    # Read file content
    content = await file.read()
    
    # Get file extension
    filename = file.filename.lower()
    
    try:
        if filename.endswith('.txt'):
            return extract_text_from_txt(content)
        elif filename.endswith('.pdf'):
            return extract_text_from_pdf(content)
        elif filename.endswith('.docx'):
            return extract_text_from_docx(content)
        else:
            raise TextExtractionError(
                f"Unsupported file type. Supported formats: .txt, .pdf, .docx"
            )
    except TextExtractionError:
        raise
    except Exception as e:
        raise TextExtractionError(f"Failed to extract text from {filename}: {str(e)}")


def extract_text_from_txt(content: bytes) -> str:
    """
    Extract text from TXT file.
    
    Args:
        content: File content as bytes
        
    Returns:
        Extracted text
    """
    try:
        # Try UTF-8 first
        return content.decode('utf-8')
    except UnicodeDecodeError:
        try:
            # Fallback to latin-1
            return content.decode('latin-1')
        except Exception as e:
            raise TextExtractionError(f"Failed to decode text file: {str(e)}")


def extract_text_from_pdf(content: bytes) -> str:
    """
    Extract text from PDF file.
    
    Args:
        content: File content as bytes
        
    Returns:
        Extracted text from all pages
    """
    try:
        pdf_file = io.BytesIO(content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        if len(pdf_reader.pages) == 0:
            raise TextExtractionError("PDF file contains no pages")
        
        # Extract text from all pages
        text_parts = []
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            except Exception as e:
                print(f"Warning: Could not extract text from page {page_num + 1}: {e}")
                continue
        
        if not text_parts:
            raise TextExtractionError("No text could be extracted from PDF")
        
        return "\n\n".join(text_parts)
        
    except TextExtractionError:
        raise
    except Exception as e:
        raise TextExtractionError(f"Failed to read PDF file: {str(e)}")


def extract_text_from_docx(content: bytes) -> str:
    """
    Extract text from DOCX file.
    
    Args:
        content: File content as bytes
        
    Returns:
        Extracted text from all paragraphs
    """
    try:
        docx_file = io.BytesIO(content)
        document = Document(docx_file)
        
        if not document.paragraphs:
            raise TextExtractionError("DOCX file contains no paragraphs")
        
        # Extract text from all paragraphs
        text_parts = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        
        if not text_parts:
            raise TextExtractionError("No text could be extracted from DOCX")
        
        return "\n\n".join(text_parts)
        
    except TextExtractionError:
        raise
    except Exception as e:
        raise TextExtractionError(f"Failed to read DOCX file: {str(e)}")


def validate_extracted_text(text: str, min_length: int = 100) -> tuple[bool, Optional[str]]:
    """
    Validate that extracted text is suitable for embedding.
    
    Args:
        text: Extracted text content
        min_length: Minimum required text length
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not text or not text.strip():
        return False, "Document contains no readable text"
    
    if len(text.strip()) < min_length:
        return False, f"Document text too short (minimum {min_length} characters required)"
    
    return True, None

"""
Authentication router.
Handles user registration and login endpoints.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from app import crud, schemas
from app.deps import get_db, create_access_token
from app.utils.security import verify_password

router = APIRouter(prefix="/auth", tags=["authentication"])


@router.post("/register", response_model=schemas.UserRead, status_code=status.HTTP_201_CREATED)
def register(
    user: schemas.UserCreate,
    db: Session = Depends(get_db)
):
    """
    Register a new user.
    
    Args:
        user: User registration data (username, password)
        db: Database session
        
    Returns:
        Created user data (without password)
        
    Raises:
        HTTPException 400: If username already exists
    """
    # Check if user already exists
    existing_user = crud.get_user_by_username(db, username=user.username)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered"
        )
    
    try:
        # Create new user
        db_user = crud.create_user(db, user)
        return db_user
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered"
        )


@router.post("/login", response_model=schemas.TokenResponse)
def login(
    credentials: schemas.LoginRequest,
    db: Session = Depends(get_db)
):
    """
    Login and receive JWT access token.
    
    Args:
        credentials: Login credentials (username, password)
        db: Database session
        
    Returns:
        Access token and token type
        
    Raises:
        HTTPException 401: If credentials are invalid
    """
    # Retrieve user
    user = crud.get_user_by_username(db, username=credentials.username)
    
    # Verify credentials
    if not user or not verify_password(credentials.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Create access token (subject is username)
    access_token = create_access_token(data={"sub": user.username})
    
    return schemas.TokenResponse(access_token=access_token)

"""
Tests for authentication endpoints.
Tests user registration and login functionality.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.main import app
from app.database import Base
from app.deps import get_db

# Create in-memory SQLite database for testing
SQLALCHEMY_DATABASE_URL = "sqlite:///./test.db"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    """Override database dependency for testing."""
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()


# Override the dependency
app.dependency_overrides[get_db] = override_get_db

# Create test client
client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_database():
    """Create fresh database tables before each test."""
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_register_user():
    """Test user registration endpoint."""
    response = client.post(
        "/auth/register",
        json={"username": "testuser", "password": "testpass123"}
    )
    assert response.status_code == 201
    data = response.json()
    assert data["username"] == "testuser"
    assert "id" in data
    assert "password" not in data
    assert "password_hash" not in data


def test_register_duplicate_username():
    """Test that duplicate username registration fails."""
    # Register first user
    client.post(
        "/auth/register",
        json={"username": "testuser", "password": "testpass123"}
    )
    
    # Try to register again with same username
    response = client.post(
        "/auth/register",
        json={"username": "testuser", "password": "differentpass"}
    )
    assert response.status_code == 400
    assert "already registered" in response.json()["detail"].lower()


def test_login_success():
    """Test successful login with correct credentials."""
    # Register user
    client.post(
        "/auth/register",
        json={"username": "testuser", "password": "testpass123"}
    )
    
    # Login
    response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "testpass123"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert len(data["access_token"]) > 0


def test_login_wrong_password():
    """Test login fails with incorrect password."""
    # Register user
    client.post(
        "/auth/register",
        json={"username": "testuser", "password": "testpass123"}
    )
    
    # Try login with wrong password
    response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "wrongpassword"}
    )
    assert response.status_code == 401
    assert "incorrect" in response.json()["detail"].lower()


def test_login_nonexistent_user():
    """Test login fails for non-existent user."""
    response = client.post(
        "/auth/login",
        json={"username": "nonexistent", "password": "testpass123"}
    )
    assert response.status_code == 401


def test_protected_endpoint_without_token():
    """Test that protected endpoints require authentication."""
    response = client.get("/benchmarks")
    assert response.status_code == 401


def test_protected_endpoint_with_token():
    """Test that protected endpoints work with valid token."""
    # Register and login
    client.post(
        "/auth/register",
        json={"username": "testuser", "password": "testpass123"}
    )
    login_response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "testpass123"}
    )
    token = login_response.json()["access_token"]
    
    # Access protected endpoint
    response = client.get(
        "/benchmarks",
        headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert isinstance(response.json(), list)

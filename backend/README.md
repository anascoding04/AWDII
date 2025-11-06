# RAG Benchmark API Backend

A FastAPI backend for a RAG (Retrieval-Augmented Generation) benchmarking web application. This provides a minimal, secure, well-tested foundation with clear placeholders for future RAG and vector database integration.

## Features

- ✅ User authentication with JWT tokens
- ✅ Benchmark creation and management
- ✅ Benchmark run tracking
- ✅ MySQL database support (ready for Plesk)
- ✅ Password hashing with bcrypt
- ✅ RESTful API with automatic OpenAPI docs
- ✅ Type-safe with Pydantic schemas
- ✅ Basic test suite with pytest
- 🔄 Placeholder for vector DB integration
- 🔄 Placeholder for background job processing

## Tech Stack

- **FastAPI** - Modern, fast web framework
- **SQLAlchemy** - ORM for database operations
- **MySQL** - Relational database (via PyMySQL)
- **JWT** - Token-based authentication
- **Pydantic** - Data validation
- **Pytest** - Testing framework
- **Uvicorn** - ASGI server

## Project Structure

```
backend/
├── app/
│   ├── main.py           # FastAPI application entry point
│   ├── config.py         # Configuration and environment variables
│   ├── database.py       # Database setup and session management
│   ├── models.py         # SQLAlchemy ORM models
│   ├── schemas.py        # Pydantic request/response schemas
│   ├── crud.py           # Database CRUD operations
│   ├── deps.py           # Dependency injection functions
│   ├── routers/
│   │   ├── auth.py       # Authentication endpoints
│   │   ├── benchmarks.py # Benchmark and run endpoints
│   │   └── chat.py       # Chat endpoint (placeholder)
│   └── utils/
│       └── security.py   # Password hashing utilities
├── tests/
│   └── test_auth.py      # Authentication tests
├── .env.example          # Environment variable template
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Getting Started

### Prerequisites

- Python 3.10 or higher
- MySQL database (local or Plesk)
- pip and virtualenv

### Installation

1. **Clone the repository**
   ```bash
   cd backend
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   # Copy example file
   copy .env.example .env  # Windows
   # or
   cp .env.example .env    # Linux/Mac
   ```

5. **Edit `.env` file with your settings**
   ```env
   DATABASE_URL=mysql+pymysql://username:password@localhost:3306/rag_benchmark
   JWT_SECRET_KEY=your-secure-secret-key-here
   ```

   **Generate a secure JWT secret:**
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

6. **Create MySQL database**
   ```sql
   CREATE DATABASE rag_benchmark CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   ```

### Running Locally

1. **Start the development server**
   ```bash
   uvicorn app.main:app --reload
   ```

2. **Access the API**
   - API: http://127.0.0.1:8000
   - Interactive docs (Swagger): http://127.0.0.1:8000/docs
   - Alternative docs (ReDoc): http://127.0.0.1:8000/redoc

### Running Tests

```bash
pytest
```

For verbose output:
```bash
pytest -v
```

For coverage report:
```bash
pytest --cov=app tests/
```

## API Endpoints

### Authentication
- `POST /auth/register` - Register new user
- `POST /auth/login` - Login and receive JWT token

### Benchmarks
- `POST /benchmarks` - Create new benchmark (auth required)
- `GET /benchmarks` - List user's benchmarks (auth required)
- `POST /benchmarks/{id}/runs` - Create new run (auth required)
- `GET /benchmarks/{id}/runs/{run_id}` - Get run details (auth required)

### Chat
- `POST /chat` - Send message to RAG system (placeholder, auth required)

### Health
- `GET /` - API status
- `GET /health` - Health check

## Authentication

All protected endpoints require a JWT token in the Authorization header:

```bash
Authorization: Bearer <your-jwt-token>
```

Example using curl:
```bash
# Register
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username": "testuser", "password": "securepass123"}'

# Login
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "testuser", "password": "securepass123"}'

# Use token for protected endpoints
curl http://localhost:8000/benchmarks \
  -H "Authorization: Bearer <token-from-login>"
```

## Deployment to Plesk

### Prerequisites
- Plesk hosting with Python support
- MySQL database created in Plesk
- Git repository (GitHub, GitLab, etc.)

### Steps

1. **Push your code to a Git repository**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin <your-repo-url>
   git push -u origin main
   ```

2. **In Plesk Panel:**
   - Go to **Domains** → Your domain → **Git**
   - Click **Enable Git** and add your repository URL
   - Set deployment mode to **Pull**
   - Set branch to `main`

3. **Configure Python Application:**
   - Go to **Domains** → Your domain → **Python**
   - Enable Python
   - Set **Application startup file**: `app.main:app`
   - Set **Python version**: 3.10 or higher
   - Set **Application root**: `/backend` (or path to your backend folder)

4. **Set Environment Variables in Plesk:**
   - In the Python app settings, add environment variables:
     ```
     DATABASE_URL=mysql+pymysql://user:pass@localhost:3306/dbname
     JWT_SECRET_KEY=<your-secure-secret>
     ```
   - Get database credentials from Plesk's Database section

5. **Install Dependencies:**
   - Plesk should automatically run `pip install -r requirements.txt`
   - If not, use Plesk's SSH terminal:
     ```bash
     cd /var/www/vhosts/yourdomain.com/backend
     pip install -r requirements.txt
     ```

6. **Deploy:**
   - Click **Deploy** in Git settings
   - Restart the Python application

7. **Verify:**
   - Visit `https://yourdomain.com/` to see API status
   - Visit `https://yourdomain.com/docs` for interactive documentation

### Troubleshooting Plesk Deployment

- **Check logs**: Plesk Panel → Logs → Error Log
- **Database connection**: Verify DATABASE_URL is correct
- **Python version**: Ensure 3.10+ is selected
- **File permissions**: Ensure proper read/write permissions
- **CORS**: Update CORS settings in `app/main.py` to allow your frontend domain

## Future Integration Points

### Vector Database Integration

Placeholders are marked with `TODO` comments in:
- `app/routers/benchmarks.py` - For RAG execution in runs
- `app/routers/chat.py` - For semantic search and retrieval

**Recommended vector databases:**
- **Pinecone** - Managed, scalable
- **Weaviate** - Open-source, feature-rich
- **ChromaDB** - Simple, embeddable
- **Qdrant** - High performance

**Integration steps:**
1. Install vector DB client package
2. Add vector DB configuration to `config.py`
3. Implement embedding generation
4. Store and query embeddings in vector DB
5. Update `chat.py` to retrieve context before LLM call

### Background Job Processing

For running benchmarks asynchronously:
- **Celery** + Redis/RabbitMQ - Distributed task queue
- **RQ** (Redis Queue) - Simpler alternative
- **Dramatiq** - Alternative task queue

**Integration steps:**
1. Install job queue package
2. Create task definitions
3. Update `benchmarks.py` to enqueue jobs
4. Create worker process to execute benchmarks
5. Update run status as jobs progress

### LLM Integration

For chat functionality:
- **OpenAI API** - GPT models
- **Anthropic** - Claude models
- **Local models** - Ollama, llama.cpp

## Security Notes

- ✅ Passwords are hashed with bcrypt
- ✅ JWT tokens expire after 1 hour
- ✅ Input validation with Pydantic
- ⚠️ Change `JWT_SECRET_KEY` in production
- ⚠️ Never commit `.env` file
- ⚠️ Restrict CORS origins in production (edit `app/main.py`)
- ⚠️ Use HTTPS in production
- ⚠️ Keep dependencies updated

## Database Schema

### Users Table
- `id` - Primary key
- `username` - Unique username
- `password_hash` - Bcrypt hashed password
- `created_at` - Account creation timestamp

### Benchmarks Table
- `id` - Primary key
- `name` - Benchmark name
- `owner_id` - Foreign key to users
- `created_at` - Creation timestamp

### Runs Table
- `id` - Primary key
- `benchmark_id` - Foreign key to benchmarks
- `config` - JSON configuration (Text)
- `results` - JSON results (Text, nullable)
- `status` - Enum: queued, running, completed, failed
- `created_at` - Creation timestamp
- `completed_at` - Completion timestamp (nullable)

## Development

### Code Style
- Type hints throughout
- Docstrings for all functions
- Single responsibility principle
- Clear error messages

### Adding New Endpoints
1. Create/update router in `app/routers/`
2. Add CRUD functions in `app/crud.py` if needed
3. Define schemas in `app/schemas.py`
4. Include router in `app/main.py`
5. Add tests in `tests/`

### Database Migrations
Currently using `Base.metadata.create_all()` for simplicity. For production, consider:
- **Alembic** - SQLAlchemy migration tool
- Track schema changes with version control
- Enable safe production migrations

## Contributing

1. Create feature branch
2. Make changes with tests
3. Ensure tests pass: `pytest`
4. Submit pull request

## License

[Your chosen license]

## Support

For issues or questions, please open an issue on GitHub or contact the development team.

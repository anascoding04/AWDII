# Quick Start Guide

## Windows Setup

1. **Run setup script:**
   ```cmd
   setup.bat
   ```

2. **Edit `.env` file** with your database credentials

3. **Create MySQL database:**
   ```sql
   CREATE DATABASE rag_benchmark CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   ```

4. **Start the server:**
   ```cmd
   venv\Scripts\activate
   uvicorn app.main:app --reload
   ```

5. **Open browser:** http://127.0.0.1:8000/docs

## Linux/Mac Setup

1. **Make setup script executable:**
   ```bash
   chmod +x setup.sh
   ```

2. **Run setup script:**
   ```bash
   ./setup.sh
   ```

3. **Edit `.env` file** with your database credentials

4. **Create MySQL database:**
   ```sql
   CREATE DATABASE rag_benchmark CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   ```

5. **Start the server:**
   ```bash
   source venv/bin/activate
   uvicorn app.main:app --reload
   ```

6. **Open browser:** http://127.0.0.1:8000/docs

## Manual Setup (All Platforms)

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env  # Linux/Mac
copy .env.example .env  # Windows

# Edit .env with your settings

# Start server
uvicorn app.main:app --reload
```

## Testing the API

### Using the Interactive Docs (Swagger UI)

1. Go to http://127.0.0.1:8000/docs
2. Try the endpoints:
   - **POST /auth/register** - Create a user
   - **POST /auth/login** - Get your token
   - Click "Authorize" button and paste your token
   - **POST /benchmarks** - Create a benchmark
   - **GET /benchmarks** - See your benchmarks

### Using curl

```bash
# Register
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"testuser\",\"password\":\"testpass123\"}"

# Login
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"testuser\",\"password\":\"testpass123\"}"

# Save the access_token from the response, then:

# Create benchmark
curl -X POST http://localhost:8000/benchmarks \
  -H "Authorization: Bearer YOUR_TOKEN_HERE" \
  -H "Content-Type: application/json" \
  -d "{\"name\":\"My First Benchmark\"}"
```

## Running Tests

```bash
# Make sure you're in the venv
pytest

# Verbose output
pytest -v

# With coverage
pytest --cov=app tests/
```

## Troubleshooting

### Database Connection Error
- Verify MySQL is running
- Check credentials in `.env`
- Ensure database exists

### Import Errors
- Make sure virtual environment is activated
- Run `pip install -r requirements.txt` again

### Port Already in Use
- Change port: `uvicorn app.main:app --reload --port 8001`

### JWT Token Errors
- Make sure `JWT_SECRET_KEY` is set in `.env`
- Token expires after 1 hour - login again

## What's Next?

1. **Deploy to Plesk** - See README.md for deployment instructions
2. **Add Vector Database** - See TODO comments in code
3. **Add Background Jobs** - For running benchmarks asynchronously
4. **Integrate LLM** - For chat functionality
5. **Build Frontend** - Connect your React/Vue/Angular app to this API

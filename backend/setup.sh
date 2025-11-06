#!/bin/bash

echo "===================================="
echo "RAG Benchmark API - Setup Script"
echo "===================================="
echo ""

echo "[1/5] Creating virtual environment..."
python3 -m venv venv
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to create virtual environment"
    echo "Make sure Python 3.10+ is installed"
    exit 1
fi

echo "[2/5] Activating virtual environment..."
source venv/bin/activate

echo "[3/5] Installing dependencies..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi

echo "[4/5] Checking for .env file..."
if [ ! -f .env ]; then
    echo ".env file not found. Copying from .env.example..."
    cp .env.example .env
    echo ""
    echo "IMPORTANT: Please edit .env file with your database credentials!"
    echo ""
fi

echo "[5/5] Setup complete!"
echo ""
echo "===================================="
echo "Next steps:"
echo "===================================="
echo "1. Edit .env file with your database settings"
echo "2. Create MySQL database: rag_benchmark"
echo "3. Run: uvicorn app.main:app --reload"
echo "4. Visit: http://127.0.0.1:8000/docs"
echo "===================================="
echo ""

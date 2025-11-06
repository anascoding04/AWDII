# Linux Deployment Guide

## Prerequisites

- Python 3.11+
- MySQL 8.0+
- pip and venv

## Installation Steps

### 1. Install System Dependencies

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip mysql-server

# CentOS/RHEL
sudo yum install python3.11 python3.11-venv mysql-server

# Arch Linux
sudo pacman -S python python-pip mysql
```

### 2. Setup MySQL Database

```bash
# Start MySQL service
sudo systemctl start mysql
sudo systemctl enable mysql

# Create database and user
sudo mysql -u root -p
```

```sql
CREATE DATABASE rag_benchmark;
CREATE USER 'rag_user'@'localhost' IDENTIFIED BY 'secure_password_here';
GRANT ALL PRIVILEGES ON rag_benchmark.* TO 'rag_user'@'localhost';
FLUSH PRIVILEGES;
EXIT;
```

### 3. Clone and Setup Backend

```bash
cd /path/to/project
cd backend

# Create virtual environment
python3.11 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
# Create .env file
cat > .env << EOF
DATABASE_URL=mysql+pymysql://rag_user:secure_password_here@localhost:3306/rag_benchmark
JWT_SECRET_KEY=$(openssl rand -hex 32)
EOF

# Set proper permissions
chmod 600 .env
```

### 5. Run Database Migrations

```bash
# Run all migrations in order
python scripts/migrate_range_based_config.py
python scripts/migrate_document_info.py
python scripts/migrate_retrieval_config.py
```

### 6. Run the Backend

#### Development Mode

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### Production Mode with Gunicorn

```bash
# Install gunicorn
pip install gunicorn

# Run with multiple workers
gunicorn app.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --access-logfile /var/log/rag-benchmark/access.log \
  --error-logfile /var/log/rag-benchmark/error.log
```

### 7. Create Systemd Service (Optional)

```bash
sudo nano /etc/systemd/system/rag-benchmark.service
```

```ini
[Unit]
Description=RAG Benchmark API
After=network.target mysql.service

[Service]
Type=notify
User=www-data
Group=www-data
WorkingDirectory=/path/to/project/backend
Environment="PATH=/path/to/project/backend/venv/bin"
ExecStart=/path/to/project/backend/venv/bin/gunicorn app.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000

Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
# Enable and start service
sudo systemctl daemon-reload
sudo systemctl enable rag-benchmark
sudo systemctl start rag-benchmark

# Check status
sudo systemctl status rag-benchmark
```

### 8. Setup Nginx Reverse Proxy (Optional)

```bash
sudo apt install nginx

sudo nano /etc/nginx/sites-available/rag-benchmark
```

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Frontend static files (if serving from same server)
    location /assets {
        alias /path/to/project/frontend/dist/assets;
        expires 1y;
        add_header Cache-Control "public, immutable";
    }

    client_max_body_size 100M;  # Allow large file uploads
}
```

```bash
# Enable site
sudo ln -s /etc/nginx/sites-available/rag-benchmark /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

## Performance Optimization

### 1. PyTorch with GPU Support (Optional)

If you have an NVIDIA GPU and want to use it:

```bash
# Uninstall CPU-only PyTorch
pip uninstall torch

# Install GPU version (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. FAISS with GPU Support (Optional)

```bash
# For GPU support
pip uninstall faiss-cpu
pip install faiss-gpu
```

### 3. Database Optimization

```sql
-- Add indexes for better performance
USE rag_benchmark;

CREATE INDEX idx_benchmark_owner ON benchmarks(owner_id);
CREATE INDEX idx_benchmark_type ON benchmarks(benchmark_type);
CREATE INDEX idx_run_benchmark ON runs(benchmark_id);
CREATE INDEX idx_run_status ON runs(status);
CREATE INDEX idx_run_created ON runs(created_at);
```

## Monitoring

### Logs

```bash
# View application logs
journalctl -u rag-benchmark -f

# View Nginx logs
tail -f /var/log/nginx/access.log
tail -f /var/log/nginx/error.log
```

### Health Check

```bash
curl http://localhost:8000/health
```

## Security Recommendations

1. **Firewall**: Only expose port 80/443, block port 8000 externally
   ```bash
   sudo ufw allow 80/tcp
   sudo ufw allow 443/tcp
   sudo ufw deny 8000/tcp
   sudo ufw enable
   ```

2. **SSL/TLS**: Use Let's Encrypt for HTTPS
   ```bash
   sudo apt install certbot python3-certbot-nginx
   sudo certbot --nginx -d your-domain.com
   ```

3. **Environment Variables**: Never commit `.env` to version control

4. **Database Security**: Use strong passwords and restrict MySQL access

5. **Regular Updates**: Keep system and Python packages updated
   ```bash
   sudo apt update && sudo apt upgrade
   pip list --outdated
   ```

## Troubleshooting

### Port Already in Use

```bash
# Find process using port 8000
sudo lsof -i :8000

# Kill process
sudo kill -9 <PID>
```

### Permission Denied Errors

```bash
# Fix ownership
sudo chown -R $USER:$USER /path/to/project

# Fix permissions
chmod +x scripts/*.py
```

### MySQL Connection Issues

```bash
# Test connection
mysql -u rag_user -p -h localhost rag_benchmark

# Check MySQL status
sudo systemctl status mysql
```

### Python Package Issues

```bash
# Clear pip cache
pip cache purge

# Reinstall all packages
pip install --force-reinstall -r requirements.txt
```

## Backup Strategy

### Database Backup

```bash
# Create backup script
cat > /usr/local/bin/backup-rag-db.sh << 'EOF'
#!/bin/bash
BACKUP_DIR="/var/backups/rag-benchmark"
DATE=$(date +%Y%m%d_%H%M%S)
mkdir -p $BACKUP_DIR
mysqldump -u rag_user -p'secure_password_here' rag_benchmark > $BACKUP_DIR/backup_$DATE.sql
find $BACKUP_DIR -name "backup_*.sql" -mtime +7 -delete
EOF

chmod +x /usr/local/bin/backup-rag-db.sh

# Add to crontab (daily at 2 AM)
echo "0 2 * * * /usr/local/bin/backup-rag-db.sh" | sudo crontab -
```

### Application Backup

```bash
# Backup uploads and configs
tar -czf /var/backups/rag-benchmark/app_$(date +%Y%m%d).tar.gz \
  /path/to/project/backend/.env \
  /path/to/project/backend/uploads
```

## Performance Benchmarks

Expected performance on typical Linux server:
- **Concurrent requests**: 100-500 req/s (4 workers)
- **Document processing**: 1-5 docs/s (depends on size)
- **Retrieval benchmark**: 10-60s per document (depends on configurations)
- **Memory usage**: 500MB-2GB (depends on model size)

## Additional Notes

- All code is cross-platform compatible
- No Windows-specific dependencies
- Uses pathlib for cross-platform path handling
- FAISS and PyTorch work efficiently on Linux
- Recommended: Ubuntu 20.04+ or Debian 11+ for production

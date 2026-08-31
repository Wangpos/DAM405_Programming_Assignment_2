# 1. Slim Python base image
FROM python:3.11-slim

# 2. Prevent Python from writing .pyc files & buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 3. Security best practice: Non-root user setup
RUN useradd -m -u 1000 appuser

# 4. Cache layer optimization for dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy source code and pretrained model
COPY app.py .
COPY models/ models/

# 6. Change file permissions to non-root user
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
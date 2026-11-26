# Base Image: Minimal official Python runtime
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PORT=8000

# Set secure working directory
WORKDIR /app

# Security: Create non-root system user
RUN groupadd -r appgroup && useradd -r -g appgroup appuser

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends     curl     && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
COPY mlops_day75_project/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip &&     pip install --no-cache-dir -r requirements.txt &&     pip install --no-cache-dir uvicorn fastapi pydantic

# Copy application source code and model artifacts
COPY mlops_day75_project/src/ ./src/
COPY mlops_day75_project/artifacts/ ./mlops_day75_project/artifacts/

# Change ownership to non-root user
RUN chown -R appuser:appgroup /app
USER appuser

# Expose HTTP serving port
EXPOSE 8000

# Health check to ensure container is responding
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3     CMD curl -f http://localhost:8000/health || exit 1

# Start production ASGI server
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
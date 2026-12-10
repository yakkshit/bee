FROM python:3.11-slim

WORKDIR /app

# Install system build dependencies (needed for lifelines/scipy/matplotlib wheels if compiling)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for optimal Docker layer caching
COPY requirements.txt .

# Upgrade pip and enforce numpy < 2.0 constraint across ALL transitive dependencies
# so newer PyPI releases (e.g. formulaic/narwhals/altair) never force numpy >= 2.0
RUN pip install --no-cache-dir --upgrade pip && \
    printf "numpy==1.26.4\n" > /tmp/pip-constraints.txt && \
    PIP_CONSTRAINT=/tmp/pip-constraints.txt pip install --no-cache-dir -r requirements.txt && \
    pip check && \
    rm -f /tmp/pip-constraints.txt

# Copy application source
COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

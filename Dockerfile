# =============================================================================
# RepoScore - Streamlit Application Container
# =============================================================================
# Multi-stage build for optimized production image
#
# Build: docker build -t reposcore/app:latest .
# Run:   docker run -p 8501:8501 -e GITHUB_TOKEN=xxx reposcore/app:latest
# =============================================================================

FROM python:3.12-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# =============================================================================
# Production stage
# =============================================================================
FROM python:3.12-slim AS production

# Security: Create non-root user
RUN groupadd -r appgroup && useradd -r -g appgroup appuser

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=appuser:appgroup app.py reposcore_utils.py scoring_engine.py license_checker.py ./
COPY --chown=appuser:appgroup security_scanner.py security_utils.py trends_analyzer.py report_generator.py ./
COPY --chown=appuser:appgroup cache_layer.py badge_generator.py ai_review.py ./
COPY --chown=appuser:appgroup api_server.py ./
COPY --chown=appuser:appgroup models/ models/
COPY --chown=appuser:appgroup .streamlit/ .streamlit/

# Create necessary directories
RUN mkdir -p audit_trail && chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_HEADLESS=true

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run Streamlit
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]

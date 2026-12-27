# ==========================================
# BASE PYTHON IMAGE
# ==========================================

FROM python:3.11-slim


# ==========================================
# SET WORKING DIRECTORY
# ==========================================

WORKDIR /app


# ==========================================
# PYTHON ENVIRONMENT SETTINGS
# ==========================================

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1


# ==========================================
# COPY REQUIREMENTS
# ==========================================

COPY requirements.txt .


# ==========================================
# INSTALL PYTHON LIBRARIES
# ==========================================

RUN pip install --no-cache-dir \
    -r requirements.txt


# ==========================================
# COPY APPLICATION FILES
# ==========================================

COPY app.py .
COPY ingest.py .
COPY rag_pipeline.py .


# ==========================================
# CREATE STORAGE FOLDERS
# ==========================================

RUN mkdir -p \
    /app/documents \
    /app/uploads \
    /app/embeddings


# ==========================================
# STREAMLIT PORT
# ==========================================

EXPOSE 8501


# ==========================================
# START STREAMLIT APPLICATION
# ==========================================

CMD [
    "streamlit",
    "run",
    "app.py",
    "--server.address=0.0.0.0",
    "--server.port=8501",
    "--server.headless=true",
    "--server.maxUploadSize=20"
]

# Dockerfile
FROM python:3.12-slim

WORKDIR /app

# system dependencies for OpenCV + ffmpeg for clip encoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# PyTorch built for CUDA 12.9 (includes sm_120 for the RTX 5060)
RUN pip install --no-cache-dir torch==2.13.0 torchvision --index-url https://download.pytorch.org/whl/cu129

# the rest of the dependencies (no torch lines in requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# project code
COPY src/ ./src/
COPY configs/ ./configs/
COPY static/ ./static/
COPY pipeline.py query.py extract.py ./

# data, weights and outputs are mounted at runtime by docker-compose
EXPOSE 8000
CMD ["uvicorn", "src.api.api:app", "--host", "0.0.0.0", "--port", "8000"]
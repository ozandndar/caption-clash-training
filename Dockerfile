FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Set timezone non-interactively
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    gcc \
    g++ \
    git \
    tzdata \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create models directory for EasyOCR
RUN mkdir -p ./models

# Copy requirements first
COPY requirements.txt .

# Install PyTorch with CUDA support first
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Then install other dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Initialize EasyOCR with GPU support
RUN python -c "import easyocr; reader = easyocr.Reader(['en'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['de'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['fr'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['es'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['tr'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['ru'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['hi'], gpu=True)"
RUN python -c "import easyocr; reader = easyocr.Reader(['ch_sim'], gpu=True)"

# Copy application code and scripts
COPY src/ ./src/
COPY scripts/ ./scripts/

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV EASYOCR_MODULE_PATH=/app/models
ENV CUDA_VISIBLE_DEVICES=0

CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "/app/src", "--log-level", "debug"] 
# ===============================
# Base image with CUDA
# ===============================
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# ===============================
# Environment settings
# ===============================
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# ===============================
# System dependencies
# ===============================
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

# ===============================
# Upgrade pip
# ===============================
RUN pip install --upgrade pip setuptools wheel

# ===============================
# Python dependencies
# ===============================
RUN pip install \
    fastapi \
    uvicorn[standard] \
    numpy \
    opencv-python-headless \
    insightface \
    onnxruntime-gpu \
    # torch \
    # torchvision \
    # torchaudio \
    ultralytics \
    pydantic \
    pytz

# ===============================
# Copy application files
# ===============================
COPY gpu_engine.py .
COPY database.py .
COPY logger_config.py .
COPY models ./models
COPY DB ./DB

# ===============================
# Expose port
# ===============================
EXPOSE 8000

# ===============================
# Start server
# ===============================
CMD ["python", "gpu_engine.py"]

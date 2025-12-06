FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip espeak-ng libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY app/ ./app/

ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

EXPOSE 7500

# Use single worker with higher timeout to prevent crashes
# Increase timeout for model loading and synthesis
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7500", "--workers", "1", "--timeout-keep-alive", "300", "--limit-concurrency", "2"]

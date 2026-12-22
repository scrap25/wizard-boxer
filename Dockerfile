# Wizard Boxer detector image.
# Build:  docker build -t wizard-boxer .
# Run:    docker run --rm -v "$PWD:/work" wizard-boxer /work/input.txt
# Models download on first run into the cache volume; mount one to persist:
#   docker run --rm -v wb-cache:/root/.cache -v "$PWD:/work" wizard-boxer /work/input.txt
FROM python:3.12-slim

WORKDIR /app

# CPU-only torch keeps the image small; predict.py needs no GPU.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --no-cache-dir transformers scikit-learn numpy huggingface-hub

COPY standalone/ /app/standalone/

ENTRYPOINT ["python", "/app/standalone/predict.py"]
CMD ["--help"]

FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 MODEL_DIR=/opt/models ORT_THREADS=1 MAX_PHONEMES=100 PORT=10000
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY scripts/download_models.py ./scripts/download_models.py
ARG MODEL_SHA256
ARG VOICES_SHA256
RUN MODEL_SHA256="$MODEL_SHA256" VOICES_SHA256="$VOICES_SHA256" python scripts/download_models.py
COPY app ./app
RUN useradd --create-home --uid 10001 speech && chmod -R a+rX /opt/models /srv
USER speech
EXPOSE 10000
CMD ["python", "-m", "app"]

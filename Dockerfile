FROM python:3.11-slim-bookworm@sha256:e8c69d86735f6df3efa06b324694fe51f0422785f83a3bd463052636c2421944
WORKDIR /app
ENV PYTHONPATH=/app/runtime \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=2 \
    HOME=/tmp \
    VOICE_SENSEVOICE_PATH=/app/models/sensevoice \
    VOICE_KOKORO_PATH=/app/models/kokoro
COPY runtime/ /app/runtime/
COPY models/ /app/models/
COPY gateway.py /app/gateway.py
USER 10002:10002
CMD ["python", "-B", "-m", "uvicorn", "gateway:environment_app", "--factory", "--host", "0.0.0.0", "--port", "4181", "--no-access-log", "--timeout-keep-alive", "2"]

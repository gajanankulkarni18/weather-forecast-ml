# syntax=docker/dockerfile:1
#
# WHY MULTI-STAGE BUILD: Stage 1 ("builder") installs build tools and
# compiles wheels; stage 2 ("runtime") copies ONLY the installed
# packages + source code, leaving compilers/caches behind. This keeps
# the final image small (faster pulls, smaller attack surface) --
# exactly what you want in a Kubernetes cluster pulling images on every
# pod scale-up.

FROM python:3.11-slim AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.11-slim AS runtime
WORKDIR /app

# Run as a non-root user -- a basic but frequently-skipped production
# hardening step; Kubernetes PodSecurityPolicies / restricted profiles
# often require this.
RUN useradd --create-home --uid 1000 appuser
COPY --from=builder /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

COPY src/ ./src/
COPY models/ ./models/
# `models/` is expected to exist (produced by `make train`); if it's
# empty the API still starts and correctly reports /ready as 503 until
# a model is mounted or trained (see src/serving/app.py).

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]

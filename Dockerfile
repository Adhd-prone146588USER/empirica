# API and worker share this image; the command decides which one runs.
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
# Extra package index certificates may be supplied as a build secret on networks that need them.
RUN --mount=type=secret,id=ca,required=false \
    if [ -s /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    python -m venv /venv && /venv/bin/pip install --no-cache-dir ".[server,s3]"

FROM python:3.13-slim
RUN useradd --uid 10001 --create-home empirica && mkdir /data && chown empirica /data
COPY --from=build /venv /venv
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    EMPIRICA_STORAGE_PATH=/data/blobs
WORKDIR /home/empirica
USER empirica
EXPOSE 8000
CMD ["empirica-server", "serve", "--host", "0.0.0.0", "--port", "8000"]

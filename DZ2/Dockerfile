# Build from the repository root. Only the download Job carries an offline copy of the weights.
FROM ghcr.io/leftbiceps/mlops:758c4faccb0b976cfe655db8aefa212a261cdb4e@sha256:0194c4bcbb84510fd2903abb33bc6a9fb2152070a1dc0cff23d0b542e82cbc1c AS download
COPY DZ2/prepare.py /app/prepare.py
HEALTHCHECK NONE
CMD ["python", "/app/prepare.py"]

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS inference
LABEL org.opencontainers.image.source="https://github.com/leftbiceps/mlops"
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY DZ1/requirements.lock .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.lock "psycopg[binary]==3.3.10" && python -m pip check
COPY DZ1/static static/
COPY DZ1/model/LICENSE.apache-2.0 DZ1/model/README.md model/
COPY DZ1/app.py DZ2/serve.py ./
ARG MODEL_VERSION=1
ENV MODEL_VERSION=${MODEL_VERSION}
USER 65532:65532
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]

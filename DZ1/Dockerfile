FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
LABEL org.opencontainers.image.title="ResNet-18 KServe" \
      org.opencontainers.image.source="https://github.com/leftbiceps/mlops"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements.lock .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.lock && python -m pip check
COPY model/ model/
ADD --chmod=0444 --checksum=sha256:eef70310eb26bdbc70babb290ee3239599ea9aed406bade711e3d2693b9d20e8 https://huggingface.co/onnxmodelzoo/resnet18_Opset17_torch_hub/resolve/e26d53a8739a8b3510a63423062a2eefd07673bd/resnet18_Opset17_torch_hub.onnx /app/model/resnet18.onnx
COPY static/ static/
COPY app.py standalone.py ./
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=3s --timeout=2s --start-period=10s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "standalone:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]

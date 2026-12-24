import asyncio
import hashlib
import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from onnx.reference import ReferenceEvaluator
from starlette.exceptions import HTTPException as StarletteHTTPException

ROOT = Path(__file__).resolve().parent
MODEL = os.environ.get("MODEL_NAME", "resnet18")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "model/resnet18.onnx"))
VERSION = os.environ.get("MODEL_VERSION", "1")
MODEL_SHA = "eef70310eb26bdbc70babb290ee3239599ea9aed406bade711e3d2693b9d20e8"
IMAGE = {"name": "image", "shape": [1, 224, 224, 3], "datatype": "UINT8"}
PROBS = {"name": "probabilities", "shape": [1, 1000], "datatype": "FP32"}
CLASS_ID = {"name": "class_id", "shape": [1], "datatype": "INT64"}
METADATA = {"name": MODEL, "versions": [VERSION], "platform": "onnx_onnxv1",
            "inputs": [IMAGE], "outputs": [PROBS]}
MAX_BODY = 4 * 1024 * 1024
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def predict(session, pixels):
    normalized = (pixels.astype(np.float32) / 255 - MEAN) / STD
    tensor = np.ascontiguousarray(normalized.transpose(0, 3, 1, 2))
    logits = session.run(None, {session.input_names[0]: tensor})[0]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA:
            raise RuntimeError("ResNet-18 checksum mismatch")
    session = ReferenceEvaluator(str(MODEL_PATH), new_ops=getattr(app.state, "onnx_ops", None))
    warmup = predict(session, np.zeros(IMAGE["shape"], dtype=np.uint8))
    if list(warmup.shape) != PROBS["shape"] or not np.isfinite(warmup).all():
        raise RuntimeError("Invalid ResNet-18 warm-up result")
    app.state.session = session
    # The Kubernetes container has a one-CPU limit. A standalone server may opt into more slots.
    app.state.slot = asyncio.Semaphore(getattr(app.state, "parallelism", 1))
    yield


app = FastAPI(title="ResNet-18", lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=exc.headers)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(ROOT / "static/index.html")


@app.get("/v2/")
@app.get("/v2")
async def server():
    return {"name": MODEL, "version": f"{VERSION}.0", "extensions": ["model_repository_index"]}


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready():
    return {"live": True, "ready": True}


@app.post("/v2/repository/index")
async def model_index():
    return [{"name": MODEL, "version": VERSION, "state": "READY"}]


@app.get(f"/v2/models/{MODEL}")
@app.get(f"/v2/models/{MODEL}/versions/{VERSION}")
async def model_metadata():
    return METADATA


@app.get(f"/v2/models/{MODEL}/ready")
@app.get(f"/v2/models/{MODEL}/versions/{VERSION}/ready")
async def model_ready():
    return {"name": MODEL, "ready": True}


def check(condition, message):
    if not condition:
        raise HTTPException(400, message)


def check_parameters(obj):
    params = obj.get("parameters", {})
    check(isinstance(params, dict) and all(
        type(value) in (str, bool, int) or (type(value) is float and math.isfinite(value))
        for value in params.values()
    ), "parameters must contain scalar values")


def parse_tensor(tensor):
    check(isinstance(tensor, dict), "input must be an object")
    check_parameters(tensor)
    check(tensor.get("name") == IMAGE["name"] and tensor.get("datatype") == IMAGE["datatype"],
          "expected image with datatype UINT8")
    shape = tensor.get("shape")
    signature = METADATA["inputs"][0]["shape"]
    check(isinstance(shape, list) and len(shape) == len(signature) and all(
        type(dim) is int and dim > 0 and expected in (-1, dim)
        for dim, expected in zip(shape, signature)
    ), f"expected image shape {signature}")
    check(math.prod(shape) <= MAX_BODY // 2, "tensor exceeds request size limit")
    data = tensor.get("data")
    check(isinstance(data, list), "data must be an array")
    # Validate before NumPy can silently coerce booleans or wrap out-of-range integers.
    if len(data) != math.prod(shape):
        rows = [data]
        for dimension in shape:
            check(all(isinstance(row, list) and len(row) == dimension for row in rows),
                  "invalid nested tensor shape")
            rows = [value for row in rows for value in row]
        data = rows
    check(all(type(pixel) is int and 0 <= pixel <= 255 for pixel in data),
          "pixels must be integers between 0 and 255")
    return np.asarray(data, dtype=np.uint8).reshape(shape)


def invalid_constant(value):
    raise ValueError(f"not a JSON number: {value}")


async def read_json(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "request exceeds 4 MiB")
        body.extend(chunk)
    try:
        payload = json.loads(body, parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        raise HTTPException(400, "invalid JSON") from None
    check(isinstance(payload, dict), "request must be an object")
    return payload


@app.post(f"/v2/models/{MODEL}/infer")
@app.post(f"/v2/models/{MODEL}/versions/{VERSION}/infer")
async def infer(request: Request):
    payload = await read_json(request)
    check_parameters(payload)
    result = {"model_name": MODEL, "model_version": VERSION, "outputs": []}
    if "id" in payload:
        identifier = payload["id"]
        check(isinstance(identifier, str), "id must be a string")
        try:
            identifier.encode("utf-8")
        except UnicodeEncodeError:
            raise HTTPException(400, "id must be valid Unicode") from None
        result["id"] = identifier
    inputs = payload.get("inputs")
    check(isinstance(inputs, list) and len(inputs) == 1, "expected one input")
    pixels = parse_tensor(inputs[0])
    available = {item["name"]: item for item in METADATA["outputs"]}
    outputs = payload.get("outputs", METADATA["outputs"])
    check(isinstance(outputs, list) and len(outputs) <= len(available), "invalid requested outputs")
    requested = []
    for output in outputs:
        check(isinstance(output, dict), "output must be an object")
        name = output.get("name")
        check(isinstance(name, str) and name in available and name not in requested,
              "unknown or duplicate output")
        check_parameters(output)
        requested.append(name)
    if requested:
        async with app.state.slot:
            if hasattr(app.state, "transform"):
                pixels = await app.state.transform(pixels, payload.get("parameters", {}))
            probs = await asyncio.to_thread(predict, app.state.session, pixels)
        for name in requested:
            data = [int(probs.argmax())] if name == CLASS_ID["name"] else probs.ravel().tolist()
            result["outputs"].append({**available[name], "data": data})
    return result

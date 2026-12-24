"""Serve ResNet with optional camera calibration from a Redis feature store."""
import json
import os

import numpy as np
from fastapi import HTTPException
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app import CLASS_ID, IMAGE, METADATA, app

# Kubernetes clients may send any resolution. The shared model still uses 224x224 RGB.
METADATA["inputs"] = [{**IMAGE, "shape": [1, -1, -1, 3]}]
METADATA["outputs"].append(CLASS_ID)


def resize(pixels):
    _, height, width, _ = pixels.shape
    if height == width == 224:
        return pixels
    # Nearest-neighbour sampling at pixel centres, without expanding the full source.
    centres = np.arange(224) + 0.5
    rows = (centres * height / 224).astype(int)
    columns = (centres * width / 224).astype(int)
    return pixels[:, rows[:, None], columns, :]


async def calibrate(pixels, parameters):
    camera = parameters.get("camera_id")
    if "camera_id" not in parameters:
        return resize(pixels)
    if not isinstance(camera, str) or not camera.isascii() or not 1 <= len(camera) <= 64:
        raise HTTPException(400, "camera_id must be an ASCII string of 1 to 64 characters")
    if not os.getenv("DB_HOST") or not os.getenv("DB_PASSWORD"):
        raise HTTPException(503, "feature store not configured")
    try:
        async with Redis(host=os.environ["DB_HOST"], password=os.environ["DB_PASSWORD"],
                         socket_connect_timeout=2, socket_timeout=2) as db:
            raw = await db.get("camera:" + camera)
    except RedisError as error:
        raise HTTPException(503, "feature store unavailable") from error
    if raw is None:
        raise HTTPException(404, "unknown camera_id")
    try:
        values = json.loads(raw)
        if not (isinstance(values, list) and len(values) == 3 and
                all(type(x) in (int, float) and 0 <= x <= 4 for x in values)):
            raise ValueError("invalid RGB gains")
    except (ValueError, RecursionError) as error:
        raise HTTPException(503, "invalid camera calibration") from error
    return np.clip(resize(pixels) * np.asarray(values, dtype=np.float32), 0, 255)


app.state.transform = calibrate

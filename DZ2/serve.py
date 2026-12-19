"""Kubernetes entry point for the shared KServe application."""
import os

import numpy as np
import psycopg
from fastapi import HTTPException

from app import app


async def calibrate(pixels, parameters):
    if "camera_id" not in parameters:
        return pixels
    camera = parameters["camera_id"]
    if not isinstance(camera, str) or not 1 <= len(camera) <= 64:
        raise HTTPException(400, "camera_id must be a non-empty string of up to 64 characters")

    try:
        async with await psycopg.AsyncConnection.connect(
            host=os.environ["DB_HOST"], dbname=os.environ["DB_NAME"],
            user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
            connect_timeout=3, options="-c statement_timeout=3000",
        ) as connection:
            cursor = await connection.execute(
                "SELECT red, green, blue FROM camera_features WHERE camera_id = %s", (camera,)
            )
            gains = await cursor.fetchone()
    except psycopg.Error as error:
        raise HTTPException(503, "feature store unavailable") from error
    if gains is None:
        raise HTTPException(404, "unknown camera_id")
    # Apply channel gains to the actual model input, before ImageNet normalization.
    corrected = pixels * np.asarray(gains, dtype=np.float32)
    return np.clip(corrected, 0, 255)


app.state.transform = calibrate

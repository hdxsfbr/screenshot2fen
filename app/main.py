from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.schemas.fen import FenResponse
from app.services.inference import infer_fen_from_image

app = FastAPI(title="screenshot2fen", version="0.1.0")


class Base64Request(BaseModel):
    image_base64: str


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/fen", response_model=FenResponse)
async def fen_from_upload(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image")
        return infer_fen_from_image(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/fen/base64", response_model=FenResponse)
def fen_from_base64(payload: Base64Request):
    try:
        raw = base64.b64decode(payload.image_base64)
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image")
        return infer_fen_from_image(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

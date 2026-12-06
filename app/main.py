from contextlib import asynccontextmanager
from pathlib import Path
import os
from typing import List, Literal

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms
from pydantic import BaseModel, Field

from app.services import VegetableClassifier, CVXForecaster

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))

vegetable_service = VegetableClassifier(MODEL_DIR / "vegetable_images_classificator.pth")
cvx_service = CVXForecaster(MODEL_DIR / "lstm_cvx_model.pth")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Les modèles sont chargés au démarrage lorsqu'ils sont disponibles.
    vegetable_service.load()
    cvx_service.load()
    yield

app = FastAPI(
    title="API Deep Learning — Vegetables & CVX",
    description="API d'inférence pour la classification d'images de légumes et la prévision du prix de CVX.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "message": "API opérationnelle",
        "docs": "/docs",
        "services": ["vegetable_classification", "cvx_forecasting"],
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "vegetable_model_loaded": vegetable_service.is_loaded,
        "cvx_model_loaded": cvx_service.is_loaded,
    }

@app.get("/vegetables/classes")
def vegetable_classes():
    return {"classes": vegetable_service.class_names}

@app.post("/vegetables/predict")
async def predict_vegetable(file: UploadFile = File(...)):
    """Prédit la classe d'une image envoyée en multipart/form-data."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Le fichier doit être une image.")
    try:
        content = await file.read()
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image trop volumineuse (maximum 10 Mo).")
        image = Image.open(__import__("io").BytesIO(content)).convert("RGB")
        return vegetable_service.predict(image, filename=file.filename)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Image illisible ou format non pris en charge.")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/vegetables/predict/batch")
async def predict_vegetables(files: List[UploadFile] = File(...)):
    """Prédit plusieurs images en une seule requête multipart/form-data."""
    if not files:
        raise HTTPException(status_code=400, detail="Aucune image fournie.")
    if len(files) > 100:
        raise HTTPException(status_code=413, detail="Maximum 100 images par requête.")
    results = []
    for file in files:
        if not file.content_type or not file.content_type.startswith("image/"):
            results.append({"filename": file.filename, "error": "Fichier non-image"})
            continue
        try:
            content = await file.read()
            if len(content) > 10 * 1024 * 1024:
                results.append({"filename": file.filename, "error": "Image supérieure à 10 Mo"})
                continue
            image = Image.open(__import__("io").BytesIO(content)).convert("RGB")
            results.append(vegetable_service.predict(image, filename=file.filename))
        except (UnidentifiedImageError, OSError):
            results.append({"filename": file.filename, "error": "Image illisible"})
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    return {"count": len(results), "predictions": results}

class CVXForecastRequest(BaseModel):
    horizon: Literal[5, 21] = Field(
        5, description="5 séances pour environ une semaine ou 21 séances pour environ un mois."
    )

@app.post("/cvx/forecast")
def forecast_cvx(request: CVXForecastRequest):
    """Prévision récursive de 5 ou 21 séances à partir des dernières données CVX."""
    try:
        return cvx_service.forecast(request.horizon)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Impossible de produire la prévision CVX: {exc}")

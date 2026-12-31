"""FastAPI application for CodeAlpha Handwritten Character Recognition."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend.db import (
    clear_predictions,
    count_predictions,
    delete_prediction,
    init_db,
    list_predictions,
    save_prediction,
)
from backend.inference import ModelService
from backend.schemas import ExplainRequest, PredictCanvasRequest, PredictWordRequest
from src.constants import MAX_UPLOAD_BYTES
from src.preprocessing import (
    BlankImageError,
    InvalidImageError,
    load_image_from_bytes,
    load_image_from_data_url,
)

service = ModelService()
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "application/octet-stream"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    service.load_all()
    yield


app = FastAPI(
    title="CodeAlpha Handwritten Character Recognition API",
    version="1.0.0",
    description="Real-time PyTorch CNN & experimental CRNN+CTC inference, evaluation metrics, and Grad-CAM explainability.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(service.device),
        "models_loaded": {
            "mnist": "mnist" in service.models,
            "emnist": "emnist" in service.models,
            "crnn": service.crnn_model is not None,
        },
        "metrics_available": {
            "mnist": "mnist" in service.metrics_cache,
            "emnist": "emnist" in service.metrics_cache,
            "crnn": service.crnn_metrics is not None,
        },
    }


@app.get("/api/overview")
def get_overview():
    mnist_m = service.metrics_cache.get("mnist")
    emnist_m = service.metrics_cache.get("emnist")
    crnn_m = service.crnn_metrics

    def _compact(m: Optional[dict]):
        if not m:
            return None
        return {
            "model_name": m["model_name"],
            "display_name": m["display_name"],
            "num_classes": m.get("num_classes"),
            "summary": m["summary"],
            "train_meta": m.get("train_meta"),
        }

    return {
        "device": str(service.device),
        "mnist": _compact(mnist_m),
        "emnist": _compact(emnist_m),
        "crnn": crnn_m["summary"] if crnn_m else None,
        "dataset_stats": service.dataset_stats,
        "total_predictions_logged": count_predictions(),
    }


@app.get("/api/metrics/{model_name}")
def get_metrics(model_name: str):
    key = model_name.lower()
    if key == "digits":
        key = "mnist"
    elif key == "characters":
        key = "emnist"

    if key == "crnn":
        if not service.crnn_metrics:
            raise HTTPException(status_code=404, detail="CRNN evaluation metrics not found.")
        return service.crnn_metrics

    if key not in service.metrics_cache:
        raise HTTPException(status_code=404, detail=f"Metrics for '{model_name}' are not available.")
    return service.metrics_cache[key]


@app.get("/api/samples/misclassified/{model_name}")
def get_misclassified(model_name: str):
    key = "mnist" if model_name.lower() in ("mnist", "digits") else "emnist" if model_name.lower() in ("emnist", "characters") else None
    if key is None or key not in service.metrics_cache:
        raise HTTPException(status_code=404, detail=f"Misclassified samples for '{model_name}' not available.")
    return {
        "model_name": key,
        "samples": service.metrics_cache[key].get("misclassified_samples", []),
    }


@app.get("/api/architecture")
def get_architecture():
    return {
        "device": str(service.device),
        "models": service.get_architecture_info(),
        "pipeline_steps": [
            {"step": 1, "name": "Grayscale Conversion", "detail": "Composite transparent canvas onto white, convert image to 8-bit luminance."},
            {"step": 2, "name": "Smart Polarity Invert", "detail": "Inspect border median intensity; invert dark-on-light scans to white-on-black."},
            {"step": 3, "name": "Noise Cleanup", "detail": "Smooth strokes, remove uneven lighting on uploads, suppress tiny isolated specks."},
            {"step": 4, "name": "Bounding-Box Crop", "detail": "Locate non-zero ink pixels and crop tightly around the character with small padding."},
            {"step": 5, "name": "Aspect-Ratio 20×20 Resize", "detail": "Scale longest dimension to 20px using INTER_AREA / INTER_CUBIC to preserve shape."},
            {"step": 6, "name": "Center-of-Mass 28×28", "detail": "Place on 28×28 black canvas and translate to intensity-weighted center."},
            {"step": 7, "name": "Normalize Tensor", "detail": "Scale to [0, 1] and standardize using dataset training-split mean and std."},
        ],
    }


@app.post("/api/predict")
def predict_canvas(req: PredictCanvasRequest):
    try:
        gray = load_image_from_data_url(req.image)
        result = service.predict_character(gray, mode=req.mode, is_drawn=(req.source == "canvas"))
    except (BlankImageError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if req.save_history:
        row = save_prediction(
            source=req.source,
            model_mode=result["mode"],
            predicted_label=result["predicted_label"],
            confidence=result["confidence"],
            latency_ms=result["latency_ms"],
            top5=result["top5"],
            preview_data_url=result["preview_28x28"],
        )
        result["history_id"] = row["id"]
    return result


@app.post("/api/predict-upload")
async def predict_upload(
    file: UploadFile = File(...),
    mode: Literal["digits", "characters"] = Form("digits"),
    save_history: bool = Form(True),
):
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.content_type}. Upload PNG, JPG, WEBP, or BMP.")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 10 MB size limit.")
    try:
        gray = load_image_from_bytes(raw)
        result = service.predict_character(gray, mode=mode, is_drawn=False)
    except (BlankImageError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if save_history:
        row = save_prediction(
            source="upload",
            model_mode=result["mode"],
            predicted_label=result["predicted_label"],
            confidence=result["confidence"],
            latency_ms=result["latency_ms"],
            top5=result["top5"],
            preview_data_url=result["preview_28x28"],
        )
        result["history_id"] = row["id"]
    return result


@app.post("/api/predict-word")
def predict_word(req: PredictWordRequest):
    try:
        gray = load_image_from_data_url(req.image)
        if req.engine == "crnn":
            result = service.predict_word_crnn(gray, is_drawn=(req.source == "canvas"))
        else:
            result = service.predict_word_segmentation(gray, is_drawn=(req.source == "canvas"))
    except (BlankImageError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if req.save_history:
        row = save_prediction(
            source=req.source,
            model_mode=f"word_{req.engine}",
            predicted_label=result["predicted_text"] or "(empty)",
            confidence=result["confidence"],
            latency_ms=result["latency_ms"],
            top5=[{"label": result["predicted_text"], "confidence": result["confidence"], "index": 0}],
            preview_data_url=result["annotated_image"],
        )
        result["history_id"] = row["id"]
    return result


@app.post("/api/predict-word-upload")
async def predict_word_upload(
    file: UploadFile = File(...),
    engine: Literal["segmentation", "crnn"] = Form("segmentation"),
    save_history: bool = Form(True),
):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 10 MB size limit.")
    try:
        gray = load_image_from_bytes(raw)
        if engine == "crnn":
            result = service.predict_word_crnn(gray, is_drawn=False)
        else:
            result = service.predict_word_segmentation(gray, is_drawn=False)
    except (BlankImageError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if save_history:
        row = save_prediction(
            source="upload",
            model_mode=f"word_{engine}",
            predicted_label=result["predicted_text"] or "(empty)",
            confidence=result["confidence"],
            latency_ms=result["latency_ms"],
            top5=[{"label": result["predicted_text"], "confidence": result["confidence"], "index": 0}],
            preview_data_url=result["annotated_image"],
        )
        result["history_id"] = row["id"]
    return result


@app.post("/api/explain")
def explain(req: ExplainRequest):
    try:
        gray = load_image_from_data_url(req.image)
        return service.explain_character(
            gray,
            mode=req.mode,
            is_drawn=(req.source == "canvas"),
            target_class=req.target_class,
        )
    except (BlankImageError, InvalidImageError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/history")
def get_history(
    limit: int = Query(100, ge=1, le=500),
    model_mode: Optional[str] = Query(None),
    source: Optional[str] = Query(None),
):
    items = list_predictions(limit=limit, model_mode=model_mode, source=source)
    return {"items": items, "total": count_predictions()}


@app.delete("/api/history/{item_id}")
def remove_history_item(item_id: int):
    deleted = delete_prediction(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return {"deleted": True, "id": item_id}


@app.delete("/api/history")
def clear_all_history():
    removed = clear_predictions()
    return {"cleared": True, "removed": removed}


@app.get("/api/history/export")
def export_history_csv():
    items = list_predictions(limit=500)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "created_at", "source", "model_mode", "predicted_label", "confidence", "latency_ms", "top_alternatives"])
    for item in items:
        alts = "; ".join(f"{t['label']}:{t['confidence']*100:.1f}%" for t in item.get("top5", []))
        writer.writerow([
            item["id"],
            item["created_at"],
            item["source"],
            item["model_mode"],
            item["predicted_label"],
            f"{item['confidence']:.5f}",
            f"{item['latency_ms']:.2f}",
            alts,
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {exc}"})

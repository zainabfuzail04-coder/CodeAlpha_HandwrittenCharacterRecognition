"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PredictCanvasRequest(BaseModel):
    image: str = Field(..., description="Base64 PNG/JPEG data URL from canvas or upload")
    mode: Literal["digits", "characters"] = Field("digits", description="MNIST digits or EMNIST Balanced characters")
    source: Literal["canvas", "upload"] = Field("canvas")
    save_history: bool = Field(True)


class PredictWordRequest(BaseModel):
    image: str = Field(..., description="Base64 PNG/JPEG data URL of a single-line word")
    engine: Literal["segmentation", "crnn"] = Field("segmentation")
    source: Literal["canvas", "upload"] = Field("canvas")
    save_history: bool = Field(True)


class ExplainRequest(BaseModel):
    image: str = Field(..., description="Base64 PNG/JPEG data URL")
    mode: Literal["digits", "characters"] = Field("digits")
    target_class: Optional[int] = Field(None, ge=0, le=46)
    source: Literal["canvas", "upload"] = Field("canvas")


class TopPrediction(BaseModel):
    label: str
    confidence: float
    index: int


class PredictResponse(BaseModel):
    history_id: Optional[int] = None
    mode: str
    model_name: str
    predicted_label: str
    confidence: float
    latency_ms: float
    top5: List[TopPrediction]
    preview_28x28: str
    preprocessing_steps: Dict[str, str]

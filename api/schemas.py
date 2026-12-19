"""Request and response models (section 4.1). FastAPI turns these into the OpenAPI schema at /docs."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str
    model_loaded: bool
    version: str


class ModelInfo(BaseModel):
    name: str
    version: str
    n_params: int
    mlflow_run_id: Optional[str] = None
    val_metrics: Optional[dict] = None
    device: str
    input_bands: list[str]
    max_side_px: int
    prompt_threshold: float


class SampleInfo(BaseModel):
    name: str
    region: Optional[str] = None
    has_sar: bool
    height: int
    width: int


class ModelRef(BaseModel):
    name: str
    version: str
    n_params: int


class ChipInfo(BaseModel):
    height: int
    width: int
    has_sar: bool
    shadow_fraction: float = Field(..., description="share of pixels with P > 0.05")
    core_pixels: int = Field(..., description="pixels with P >= 0.5 (core shadow)")


class ResultInfo(BaseModel):
    ndvi_before_core: Optional[float] = None
    ndvi_after_core: Optional[float] = None
    mean_L_core: Optional[float] = Field(None, description="mean illumination factor in the core shadow (1 = full light)")
    brightening_core: Optional[float] = Field(None, description="mean 1/L in the core shadow")
    far_lit_pixels_changed: int = Field(..., description="must be 0: pixels far from any shadow are never changed")


class Confidence(BaseModel):
    high: float
    medium: float
    low: float
    prompt_user: bool = Field(..., description="true when low > threshold: the UI asks before the image is used")
    threshold: float


class Previews(BaseModel):
    rgb_before: str
    rgb_after: str
    ndvi_after: str
    illumination: str
    confidence: str
    confidence_overlay: Optional[str] = Field(None, description="restored RGB with low (red) and medium (amber) pixels tinted")


class Arrays(BaseModel):
    format: Literal["npz"]
    base64: str


class TopInput(BaseModel):
    input: str
    share: float
    direction: str


class Explanation(BaseModel):
    text: str
    top_inputs: list[TopInput] = []
    physics_share_of_change: Optional[float] = None


class RestoreOut(BaseModel):
    request_id: str
    model: ModelRef
    chip: ChipInfo
    result: ResultInfo
    confidence: Confidence
    previews: Previews
    processing_ms: float
    arrays: Optional[Arrays] = None
    explanation: Optional[Explanation] = None


class FeedbackIn(BaseModel):
    request_id: str = Field(..., min_length=6, max_length=64)
    verdict: Literal["use", "reject", "wrong_region"]
    reason: Optional[Literal["shadow_misplaced", "wrong_colour", "thin_cloud", "other"]] = None
    bbox: Optional[list[int]] = Field(None, description="[row0, col0, row1, col1] of the wrong area",
                                      min_length=4, max_length=4)
    comment: Optional[str] = Field(None, max_length=500)


class FeedbackOut(BaseModel):
    stored: bool
    request_id: str

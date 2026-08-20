from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

class HerbOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    slug: str
    common_name: str
    scientific_name: str
    family: str
    medicinal_uses: list[str]
    active_compounds: list[str]
    precautions: str
    region: str
    gallery: list[str]
    application_types: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    parts_used: list[str] = Field(default_factory=list)
    preparations: list[str] = Field(default_factory=list)
    where_used: str = ""
    evidence_level: str = "Traditional use"
    evidence_notes: str = ""
    how_to_use: str = ""
    avoid_if: list[str] = Field(default_factory=list)
    source_links: list[str] = Field(default_factory=list)

class PredictionItem(BaseModel):
    label: str
    slug: str
    confidence: float = Field(ge=0, le=100)
    herb: HerbOut | None = None
    visual_evidence: list[str] = Field(default_factory=list)

class PredictionResult(BaseModel):
    id: int | None = None
    filename: str
    image_url: str
    heatmap_url: str | None = None
    report_url: str | None = None
    status: str = "ok"
    message: str = ""
    confidence_band: str = ""
    predictions: list[PredictionItem] = Field(default_factory=list)
    top_prediction: PredictionItem | None = None
    is_confident: bool = False
    debug: dict | None = None
    inference_ms: float

class HistoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    filename: str
    image_url: str
    top_prediction: str
    confidence: float
    predictions: list
    inference_ms: float
    created_at: datetime

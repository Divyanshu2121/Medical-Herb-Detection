from datetime import datetime
from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .database import Base

class Herb(Base):
    __tablename__ = "herbs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    common_name: Mapped[str] = mapped_column(String(120), index=True)
    scientific_name: Mapped[str] = mapped_column(String(160))
    family: Mapped[str] = mapped_column(String(120))
    medicinal_uses: Mapped[list] = mapped_column(JSON)
    active_compounds: Mapped[list] = mapped_column(JSON)
    precautions: Mapped[str] = mapped_column(Text)
    region: Mapped[str] = mapped_column(String(180))
    gallery: Mapped[list] = mapped_column(JSON)
    application_types: Mapped[list | None] = mapped_column(JSON, nullable=True)
    conditions: Mapped[list | None] = mapped_column(JSON, nullable=True)
    parts_used: Mapped[list | None] = mapped_column(JSON, nullable=True)
    preparations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    where_used: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_level: Mapped[str | None] = mapped_column(String(80), nullable=True)
    evidence_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    how_to_use: Mapped[str | None] = mapped_column(Text, nullable=True)
    avoid_if: Mapped[list | None] = mapped_column(JSON, nullable=True)
    source_links: Mapped[list | None] = mapped_column(JSON, nullable=True)

class PredictionHistory(Base):
    __tablename__ = "prediction_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    image_url: Mapped[str] = mapped_column(String(500))
    top_prediction: Mapped[str] = mapped_column(String(120))
    confidence: Mapped[float] = mapped_column(Float)
    predictions: Mapped[list] = mapped_column(JSON)
    inference_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

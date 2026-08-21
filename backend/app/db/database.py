from pathlib import Path
import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

ROOT = Path(__file__).resolve().parents[3]
DB_PATH = Path("/tmp/herbvision.db") if os.getenv("VERCEL") else ROOT / "backend" / "herbvision.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def upgrade_schema():
    """Add knowledge-base columns to an existing demo SQLite database."""
    expected = {
        "application_types": "JSON", "conditions": "JSON", "parts_used": "JSON",
        "preparations": "JSON", "where_used": "TEXT", "evidence_level": "VARCHAR(80)",
        "evidence_notes": "TEXT", "how_to_use": "TEXT", "avoid_if": "JSON", "source_links": "JSON",
    }
    with engine.begin() as connection:
        existing = {column["name"] for column in inspect(engine).get_columns("herbs")}
        for name, column_type in expected.items():
            if name not in existing:
                connection.execute(text(f'ALTER TABLE herbs ADD COLUMN "{name}" {column_type}'))

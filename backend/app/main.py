from __future__ import annotations
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

# Vercel functions have constrained, short-lived containers. Limiting BLAS
# worker creation prevents NumPy/scikit-learn from spawning a large thread
# pool during cold start, which can otherwise terminate the function before
# FastAPI handles the request.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from .db.database import Base, SessionLocal, engine, upgrade_schema
from .db.seed_herbs import seed_herbs
from .routers import herbs, history, predict
from .ml.model_loader import manager

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
log=logging.getLogger("herbvision")
ROOT=Path(__file__).resolve().parents[2]
RUNTIME_ROOT=Path("/tmp/herbvision") if os.getenv("VERCEL") else ROOT/"backend"
MEDIA=RUNTIME_ROOT/"media"; MEDIA.mkdir(parents=True,exist_ok=True)
SAMPLES=ROOT/"data"/"samples"
if not SAMPLES.exists(): SAMPLES=Path(__file__).resolve().parents[1]/"public"/"samples"

@asynccontextmanager
async def lifespan(app:FastAPI):
    Base.metadata.create_all(bind=engine)
    upgrade_schema()
    with SessionLocal() as db: seed_herbs(db)
    log.info("HerbVision started; model_ready=%s",manager.ready)
    yield

app=FastAPI(title="HerbVision AI API",version="1.0.0",description="Medicinal leaf identification with explainable computer vision.",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_credentials=False,allow_methods=["*"],allow_headers=["*"])
app.mount("/media",StaticFiles(directory=MEDIA),name="media")
app.mount("/samples",StaticFiles(directory=SAMPLES),name="samples")
app.include_router(predict.router); app.include_router(herbs.router); app.include_router(history.router)

@app.middleware("http")
async def request_log(request:Request,call_next):
    try: response=await call_next(request)
    except Exception: log.exception("Unhandled request error"); return JSONResponse(status_code=500,content={"detail":"Unexpected server error"})
    log.info("%s %s -> %s",request.method,request.url.path,response.status_code)
    return response

@app.get("/api/health",tags=["health"])
def health():
    return {"status":"ok","model_ready":manager.ready,"model_metrics":manager.metrics,"database":"sqlite"}

@app.get("/",include_in_schema=False)
def root(): return {"name":"HerbVision AI","docs":"/docs"}

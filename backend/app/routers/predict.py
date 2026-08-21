from __future__ import annotations
import io, time, uuid
import logging
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..db.database import get_db
from ..db.models import Herb, PredictionHistory
from ..ml.model_loader import manager
from ..ml.preprocess import assess_image
from ..ml.gradcam import make_heatmap
from ..schemas import PredictionItem, PredictionResult
from .report import create_report

router=APIRouter(prefix="/api",tags=["prediction"])
logger = logging.getLogger("herbvision.predict")
ROOT=Path(__file__).resolve().parents[3]
MEDIA=(Path("/tmp/herbvision")/"media") if os.getenv("VERCEL") else ROOT/"backend"/"media"; MEDIA.mkdir(parents=True,exist_ok=True)
ALLOWED={"image/jpeg","image/png","image/webp"}
MAX_BYTES=10*1024*1024

def safe_filename(name:str)->str:
    cleaned="".join(c for c in (name or "leaf.jpg") if c.isalnum() or c in "._-")
    return cleaned[-120:] or "leaf.jpg"

@router.post("/predict",response_model=list[PredictionResult])
async def predict(files:list[UploadFile]=File(...),db:Session=Depends(get_db)):
    if not files or len(files)>12: raise HTTPException(400,"Upload between 1 and 12 images")
    if not manager.ready: raise HTTPException(503,"Model is not ready. Run python backend/train_model.py first.")
    output=[]
    for upload in files:
        if upload.content_type not in ALLOWED: raise HTTPException(415,f"Unsupported image type for {upload.filename}")
        raw=await upload.read()
        if len(raw)>MAX_BYTES: raise HTTPException(413,f"{upload.filename} exceeds the 10MB limit")
        try:
            pil=Image.open(io.BytesIO(raw)); pil.verify()
            pil=Image.open(io.BytesIO(raw)).convert("RGB")
        except (UnidentifiedImageError,ValueError): raise HTTPException(400,f"{upload.filename} is not a valid image")
        image=cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)
        quality = assess_image(image)
        started=time.perf_counter()
        if not quality["ok"]:
            elapsed=round((time.perf_counter()-started)*1000,2)
            token=uuid.uuid4().hex
            name=safe_filename(upload.filename)
            image_name=f"{token}_{name}"
            image_path=MEDIA/image_name; pil.save(image_path,format="JPEG",quality=90)
            history=PredictionHistory(filename=name,image_url=f"/media/{image_name}",top_prediction="Unknown or Low Confidence",confidence=0,predictions=[],inference_ms=elapsed)
            db.add(history); db.commit(); db.refresh(history)
            output.append(PredictionResult(id=history.id,filename=name,image_url=history.image_url,status="low_quality",message=quality["message"],confidence_band="Unable to confidently identify this plant",debug={"quality": quality},inference_ms=elapsed))
            logger.warning("Rejected low-quality upload filename=%s quality=%s", name, quality)
            continue
        try: ranked,mask,evidence,debug=manager.predict(image)
        except RuntimeError as exc: raise HTTPException(503,str(exc))
        elapsed=round((time.perf_counter()-started)*1000,2)
        token=uuid.uuid4().hex
        name=safe_filename(upload.filename)
        image_name=f"{token}_{name}"
        image_path=MEDIA/image_name; pil.save(image_path,format="JPEG",quality=90)
        heat_name=f"{token}_heatmap.jpg"; heat_path=MEDIA/heat_name
        make_heatmap(cv2.resize(image,(224,224)),mask,heat_path)
        max_confidence = ranked[0][1] if ranked else 0.0
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else max_confidence
        if max_confidence >= 85:
            confidence_band = "Highly confident identification"
            status = "high_confidence"
            message = "The model found a strong visual match. Please still verify the plant before use."
        elif max_confidence >= 70:
            confidence_band = "Likely identification"
            status = "moderate_confidence"
            message = "This is the most likely visual match, but it should be verified with a reliable field guide."
        elif max_confidence >= 60:
            confidence_band = "Possible match — please verify"
            status = "possible_match"
            message = "We found a possible match, but the image is not definitive."
        elif max_confidence >= 50:
            confidence_band = "Possible match — please verify"
            status = "low_confidence"
            message = "The leading visual match is below 60%, so we cannot present it as a confirmed identification."
        else:
            confidence_band = "Unable to confidently identify this plant"
            status = "low_confidence"
            message = "We could not confidently identify this plant. These are the closest visual matches."
        # Below 60% the UI must not attach a botanical profile to a guessed class.
        profile_allowed = max_confidence >= 60 and status != "low_confidence"
        logger.info("Prediction filename=%s top=%s confidence=%.2f margin=%.2f status=%s debug=%s", upload.filename, ranked[0][0] if ranked else "none", max_confidence, margin, status, debug)
        items=[]
        for slug,confidence in ranked:
            herb=db.scalar(select(Herb).where(Herb.slug==slug))
            items.append(PredictionItem(label=herb.common_name if herb else slug.replace("-"," ").title(),slug=slug,confidence=round(confidence,2),herb=herb if profile_allowed else None,visual_evidence=evidence if not items else []))
        history=PredictionHistory(filename=name,image_url=f"/media/{image_name}",top_prediction=items[0].label,confidence=items[0].confidence,predictions=[i.model_dump(exclude={"herb"}) for i in items],inference_ms=elapsed)
        db.add(history); db.commit(); db.refresh(history)
        report_name=f"{token}_report.pdf"
        create_report(MEDIA/report_name,Path(image_path),items[0],items)
        output.append(PredictionResult(id=history.id,filename=name,image_url=history.image_url,heatmap_url=f"/media/{heat_name}",report_url=f"/media/{report_name}",status=status,message=message,confidence_band=confidence_band,predictions=items,top_prediction=items[0],is_confident=profile_allowed,debug=debug,inference_ms=elapsed))
    return output

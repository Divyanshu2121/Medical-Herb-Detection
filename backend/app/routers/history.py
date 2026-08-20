from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session
from ..db.database import get_db
from ..db.models import PredictionHistory
from ..schemas import HistoryOut

router=APIRouter(prefix="/api/history",tags=["history"])

@router.get("",response_model=list[HistoryOut])
def list_history(skip:int=Query(0,ge=0),limit:int=Query(20,ge=1,le=100),query:str|None=None,db:Session=Depends(get_db)):
    stmt=select(PredictionHistory).order_by(PredictionHistory.created_at.desc()).offset(skip).limit(limit)
    if query:
        q=f"%{query.strip()[:80]}%"
        stmt=stmt.where(or_(PredictionHistory.filename.ilike(q),PredictionHistory.top_prediction.ilike(q)))
    return db.scalars(stmt).all()

@router.delete("/{history_id}")
def delete_history(history_id:int,db:Session=Depends(get_db)):
    item=db.get(PredictionHistory,history_id)
    if not item: raise HTTPException(404,"History record not found")
    db.delete(item); db.commit()
    return {"deleted":history_id}

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..db.database import get_db
from ..db.models import Herb
from ..schemas import HerbOut

router=APIRouter(prefix="/api/herbs",tags=["herbs"])

@router.get("",response_model=list[HerbOut])
def list_herbs(db: Session=Depends(get_db)):
    return db.scalars(select(Herb).order_by(Herb.common_name)).all()

@router.get("/{herb_id}",response_model=HerbOut)
def get_herb(herb_id:int,db:Session=Depends(get_db)):
    herb=db.get(Herb,herb_id)
    if not herb: raise HTTPException(404,"Herb not found")
    return herb

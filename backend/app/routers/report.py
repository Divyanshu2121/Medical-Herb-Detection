from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from ..schemas import PredictionItem

def create_report(destination:Path,image_path:Path,top:PredictionItem,items:list[PredictionItem]):
    c=canvas.Canvas(str(destination),pagesize=letter); width,height=letter
    c.setFillColorRGB(.08,.22,.14); c.setFont("Helvetica-Bold",22); c.drawString(48,height-58,"HerbVision AI identification report")
    try: c.drawImage(ImageReader(str(image_path)),48,height-330,width=220,height=220,preserveAspectRatio=True,anchor='c')
    except Exception: pass
    c.setFillColorRGB(.1,.1,.1); c.setFont("Helvetica-Bold",16); c.drawString(300,height-135,f"{top.label}")
    c.setFont("Helvetica",11); c.drawString(300,height-158,f"Confidence: {top.confidence:.1f}%")
    c.drawString(300,height-182,"Top alternatives")
    y=height-202
    for item in items: c.drawString(300,y,f"{item.label}: {item.confidence:.1f}%"); y-=18
    if top.herb:
        h=top.herb; y=height-365
        c.setFont("Helvetica-Bold",13); c.drawString(48,y,h.common_name); y-=18
        c.setFont("Helvetica-Oblique",10); c.drawString(48,y,f"{h.scientific_name} · {h.family}"); y-=24
        c.setFont("Helvetica-Bold",11); c.drawString(48,y,"Traditional uses"); y-=16; c.setFont("Helvetica",9)
        for use in h.medicinal_uses: c.drawString(60,y,"• "+use); y-=14
        y-=8; c.setFont("Helvetica-Bold",11); c.drawString(48,y,"Where and how it is used"); y-=16; c.setFont("Helvetica",9)
        for line in [h.where_used[i:i+100] for i in range(0,len(h.where_used),100)][:3]: c.drawString(60,y,line); y-=13
        y-=5; c.setFont("Helvetica-Bold",11); c.drawString(48,y,"Application areas"); y-=16; c.setFont("Helvetica",9)
        for line in [" • "+x for x in (h.application_types or [])][:5]: c.drawString(60,y,line); y-=13
        y-=5; c.setFont("Helvetica-Bold",11); c.drawString(48,y,"Condition areas (not a diagnosis)"); y-=16; c.setFont("Helvetica",9)
        for line in [" • "+x for x in (h.conditions or [])][:5]: c.drawString(60,y,line); y-=13
        y-=8; c.setFont("Helvetica-Bold",11); c.drawString(48,y,"Precautions"); y-=16; c.setFont("Helvetica",9)
        for line in [h.precautions[i:i+100] for i in range(0,len(h.precautions),100)]: c.drawString(60,y,line); y-=13
    c.setFont("Helvetica-Oblique",8); c.drawString(48,35,"Educational information only — not medical advice. Consult a qualified clinician.")
    c.save()

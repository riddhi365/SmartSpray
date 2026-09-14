"""
app/main.py

The entry point for the SmartSpray backend.
"""

from fastapi import FastAPI

from app.db import init_db

from app.field_survey.router import router as field_survey_router
from app.detection.router import router as detection_router
from app.classification.router import router as classification_router


app = FastAPI(title="SmartSpray API")


@app.on_event("startup")
def on_startup():
    init_db()


# Module 1 — Field Survey
app.include_router(field_survey_router)

# Module 2 — Plant Detection
app.include_router(detection_router)

# Module 3 — Disease Classification
app.include_router(classification_router)

# Module 4 — Disease Severity Estimation
from app.severity.router import router as severity_router
app.include_router(severity_router)

# Module 5 — Spatial Mapping
from app.spatial_mapping.router import router as spatial_mapping_router
app.include_router(spatial_mapping_router)









"""
app/main.py

The entry point for the SmartSpray backend.


from fastapi import FastAPI
from app.db import init_db
from app.field_survey.router import router as field_survey_router
from app.detection.router import router as detection_router   # ← ADD THIS

app = FastAPI(title="SmartSpray API")

@app.on_event("startup")
def on_startup():
    init_db()

app.include_router(field_survey_router)
app.include_router(detection_router)    
"""
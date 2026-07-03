"""
app/main.py

The entry point for the SmartSpray backend.
"""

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
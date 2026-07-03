"""
app/field_survey/router.py

The HTTP API for Module 1: POST /survey/register
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.field_survey import service

router = APIRouter()


class SurveyRegisterRequest(BaseModel):
    """Describes exactly what JSON this endpoint expects.
    If someone sends {"survey_id": 5} (a number, not text) or leaves
    survey_id out entirely, FastAPI rejects it automatically before
    any of our code runs."""
    survey_id: str


@router.post("/survey/register")
def register_survey(request: SurveyRegisterRequest):
    try:
        return service.register_survey(request.survey_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
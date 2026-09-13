"""
app/classification/router.py

API routes for Module 3 — Disease Classification.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import app.classification.service as classification_service
from app.classification.classifier import get_classifier
from app.classification.prediction import MODEL_VERSION


router = APIRouter(
    prefix="/classify",
    tags=["Disease Classification"],
)


class ClassifyRequest(BaseModel):
    survey_id: str


@router.post("")
def classify(request: ClassifyRequest):
    """
    Run disease classification for all detected plants in a survey.
    """
    try:
        result = classification_service.classify_survey(
            request.survey_id
        )
        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


@router.get("/health")
def classification_health():
    """
    Health check for the disease classification module.
    """
    try:
        classifier = get_classifier()
        model_loaded = classifier.is_ready()
    except Exception:
        model_loaded = False

    return {
        "module": "Disease Classification",
        "status": "ok",
        "model_loaded": model_loaded,
        "model_version": MODEL_VERSION,
    }
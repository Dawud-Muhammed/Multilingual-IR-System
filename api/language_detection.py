import logging

from fastapi import APIRouter, HTTPException, Query

from core.language_detection import detect_language


logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/detect-language")
def get_detected_language(text: str = Query(...)):
    if not text.strip():
        raise HTTPException(status_code=400, detail="text cannot be empty")

    language = detect_language(text)
    return {
        "text": text,
        "language": language,
    }
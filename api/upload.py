
import logging
from io import BytesIO
import os

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from core.language_detection import detect_language
from database import get_db
from models.document_model import Document

logger = logging.getLogger(__name__)
router = APIRouter()

# Optional imports for richer extraction. These are imported lazily below so
# the package remains importable even if the optional deps are not installed.


@router.post("/upload")
async def upload_document(
    title: str = Form(...),
    content: str = Form(...),
    source: str | None = Form(None),
    file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
):
    try:
        final_content = content

        if file is not None:
            # Read raw bytes once
            raw = await file.read()
            filename = (file.filename or "").lower()

            # PPT / PPTX extraction using python-pptx
            if filename.endswith(".ppt") or filename.endswith(".pptx"):
                try:
                    from pptx import Presentation

                    prs = Presentation(BytesIO(raw))
                    parts: list[str] = []
                    for slide in prs.slides:
                        for shape in slide.shapes:
                            # text_frame is the reliable attribute for text-containing shapes
                            if hasattr(shape, "has_text_frame") and shape.has_text_frame:
                                text = shape.text
                                if text:
                                    parts.append(text)
                            # some shapes expose .text directly
                            elif hasattr(shape, "text"):
                                text = getattr(shape, "text")
                                if text:
                                    parts.append(text)
                    final_content = "\n".join(parts).strip()
                except Exception as exc:
                    logger.exception("ppt extraction failed: %s", exc)
                    # fall back to a best-effort text decode
                    final_content = raw.decode("utf-8", errors="ignore")

            # PDF extraction using PyPDF2 (optional, install if desired)
            elif filename.endswith(".pdf"):
                try:
                    from PyPDF2 import PdfReader

                    reader = PdfReader(BytesIO(raw))
                    parts = []
                    for page in reader.pages:
                        try:
                            txt = page.extract_text() or ""
                            if txt:
                                parts.append(txt)
                        except Exception:
                            continue
                    final_content = "\n".join(parts).strip()
                except Exception as exc:
                    logger.exception("pdf extraction failed: %s", exc)
                    final_content = raw.decode("utf-8", errors="ignore")

            else:
                # Unknown binary: try to decode as text and avoid storing raw binary blobs
                try:
                    final_content = raw.decode("utf-8", errors="ignore")
                except Exception:
                    # As a last resort, store a short placeholder to avoid large binary
                    final_content = ""

        language = detect_language(final_content)
        if language == "unknown":
            raise HTTPException(status_code=400, detail="Unable to detect language")

        document = Document(title=title, content=final_content, language=language, source=source)
        db.add(document)
        db.commit()
        db.refresh(document)

        return {
            "message": "Document ingested successfully",
            "document_id": document.id,
            "language": language,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Upload failed: %s", exc)
        raise HTTPException(status_code=500, detail="Document upload failed") from exc

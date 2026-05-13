import logging
import os

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from api.language_detection import router as language_detection_router
from api.search import router as search_router
from api.upload import router as upload_router
from database import init_db


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Multilingual IR System", version="1.0.0")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates_dir = os.path.join(os.path.dirname(__file__), "templates")
templates = Jinja2Templates(directory=templates_dir)

app.include_router(upload_router, prefix="/api", tags=["upload"])
app.include_router(search_router, prefix="/api", tags=["search"])
app.include_router(language_detection_router, prefix="/api", tags=["language-detection"])


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    logger.info("Application startup complete")


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/docs")
async def documentation(request: Request):
    """Serve documentation page"""
    return templates.TemplateResponse(request=request, name="docs.html", context={})


@app.get("/api/docs/readme")
async def get_readme():
    """Serve README documentation"""
    try:
        with open("README.md", "r", encoding="utf-8") as f:
            content = f.read()
        return {"content": content}
    except FileNotFoundError:
        return {"content": "Documentation not found", "error": "README.md not found"}

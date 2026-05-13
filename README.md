# Multilingual Information Retrieval System

Production-ready starter project for cross-language information retrieval between English and Amharic using FastAPI and MySQL.

## Features

- FastAPI application with modular routers
- MySQL persistence through SQLAlchemy
- Upload and ingest documents through API endpoints
- Language detection with `langdetect`
- Query translation with `googletrans`
- Preprocessing for English and Amharic
- In-memory inverted index with TF-IDF and BM25 ranking
- Jinja2 web UI
- Evaluation helpers for precision, recall, and P@K

## Local setup

1. Create a MySQL database in XAMPP, for example `multilingual_ir`.
2. Copy `.env.example` to `.env` and adjust credentials if needed.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
uvicorn main:app --reload
```

The application defaults to `localhost`, `root`, and an empty password for XAMPP-friendly testing.

## API

- `POST /api/upload` to ingest documents
- `GET /api/search?q=...&ranking=bm25|tfidf` to search

## Project layout

- `core/` core IR logic
- `api/` FastAPI routes
- `models/` SQLAlchemy models
- `templates/` Jinja2 UI
- `utils/` shared configuration
- `tests/` unit tests

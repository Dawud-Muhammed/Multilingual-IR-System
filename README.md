# Multilingual Information Retrieval System

Production-ready starter project for cross-language information retrieval between English and Amharic using FastAPI and MySQL.

## Features

- FastAPI application with modular routers
- MySQL persistence through SQLAlchemy
- Upload and ingest documents through API endpoints
- Language detection with `langdetect`
- Query translation with `deep-translator`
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
- `GET /api/search?q=...&ranking=bm25|tfidf|semantic&top_k=10&min_similarity=0.05` to search
- `GET /api/detect-language?text=...` to detect the input language

## Dataset Description

Use the table below to document the corpus that powers the assignment submission. If you do not have final numbers yet, keep the placeholder values and replace them before submission.

| Item | Value |
| --- | --- |
| Total documents | [Fill in exact count, target range: 5-20] |
| Source categories | [e.g. news, education, government] |
| English documents | [Fill in count] |
| Amharic documents | [Fill in count] |

## Project layout

- `core/` core IR logic
- `api/` FastAPI routes
- `models/` SQLAlchemy models
- `templates/` Jinja2 UI
- `utils/` shared configuration
- `tests/` unit tests

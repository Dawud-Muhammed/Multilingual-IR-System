from __future__ import annotations

import logging
import os
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from math import log
from typing import Any, DefaultDict, Dict, Iterable, List

import mysql.connector
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from core.translation import translate_text


logger = logging.getLogger(__name__)

ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
LATIN_RE = re.compile(r"[A-Za-z]")
ENGLISH_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
AMHARIC_TOKEN_RE = re.compile(r"[\u1200-\u137F]+")
WHITESPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s\u1200-\u137F]+", re.UNICODE)

AMHARIC_STOPWORDS = {
    "እና",
    "ነው",
    "እንደ",
    "የ",
    "በ",
    "ለ",
    "ከ",
    "ስለ",
    "ላይ",
    "ይህ",
    "ያ",
}

_ENGLISH_STOPWORDS_CACHE: set[str] | None = None
_PORTER_STEMMER = PorterStemmer()


@dataclass
class InvertedIndexEntry:
    """A single term-document posting row."""

    term: str
    document_id: int
    term_frequency: int
    document_frequency: int
    total_documents: int


@dataclass
class InvertedIndex:
    """In-memory inverted index with enough metadata to persist to MySQL."""

    postings: DefaultDict[str, Dict[int, int]] = field(default_factory=lambda: defaultdict(dict))
    document_lengths: Dict[int, int] = field(default_factory=dict)
    documents: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    document_frequencies: Dict[str, int] = field(default_factory=dict)
    total_documents: int = 0

    def add_document(self, doc_id: int, tokens: Iterable[str], metadata: Dict[str, Any] | None = None) -> None:
        token_list = list(tokens)
        self.documents[doc_id] = metadata.copy() if metadata else {"id": doc_id, "tokens": token_list}
        self.document_lengths[doc_id] = len(token_list)

        term_frequency: Dict[str, int] = defaultdict(int)
        for token in token_list:
            term_frequency[token] += 1

        for term, frequency in term_frequency.items():
            self.postings[term][doc_id] = frequency

        self.finalize()

    def finalize(self) -> None:
        self.total_documents = len(self.documents)
        self.document_frequencies = {term: len(postings) for term, postings in self.postings.items()}

    @property
    def document_count(self) -> int:
        return self.total_documents

    def idf(self, term: str) -> float:
        document_frequency = self.document_frequencies.get(term, len(self.postings.get(term, {})))
        if document_frequency == 0 or self.total_documents == 0:
            return 0.0
        return log((self.total_documents + 1) / (document_frequency + 1)) + 1.0

    def average_document_length(self) -> float:
        if not self.document_lengths:
            return 0.0
        return sum(self.document_lengths.values()) / len(self.document_lengths)

    @property
    def doc_lengths(self) -> Dict[int, int]:
        """Backward-compatible alias for older retrieval helpers."""

        return self.document_lengths

    def to_entries(self) -> List[InvertedIndexEntry]:
        entries: List[InvertedIndexEntry] = []
        for term, postings in self.postings.items():
            document_frequency = self.document_frequencies.get(term, len(postings))
            for doc_id, term_frequency in postings.items():
                entries.append(
                    InvertedIndexEntry(
                        term=term,
                        document_id=doc_id,
                        term_frequency=term_frequency,
                        document_frequency=document_frequency,
                        total_documents=self.total_documents,
                    )
                )
        return entries


class IRCore:
    """Core multilingual IR engine for English and Amharic corpora.

    The class keeps an in-memory inverted index for ranking and provides
    MySQL persistence helpers with utf8mb4-safe schema creation.
    """

    def __init__(self, db_config: dict | None = None, k1: float = 1.5, b: float = 0.75, *, create_schema: bool = True):
        self.k1 = float(k1)
        self.b = float(b)
        self.db_config = self._build_db_config(db_config or {})
        self.documents: List[dict[str, Any]] = []
        self.index = InvertedIndex()
        self._schema_ready = False

        if create_schema:
            self.ensure_schema()

    def _build_db_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        return {
            "host": overrides.get("host", os.getenv("DB_HOST", "localhost")),
            "port": int(overrides.get("port", os.getenv("DB_PORT", 3306))),
            "user": overrides.get("user", os.getenv("DB_USER", "root")),
            "password": overrides.get("password", os.getenv("DB_PASSWORD", "")),
            "database": overrides.get("database", os.getenv("DB_NAME", "multilingual_ir")),
            "charset": overrides.get("charset", "utf8mb4"),
            "collation": overrides.get("collation", "utf8mb4_unicode_ci"),
        }

    def detect_language(self, text: str) -> str:
        """Detect English or Amharic from Unicode character ranges.

        The heuristic favors Ethiopic script whenever present, otherwise Latin
        script, which is stable for short queries and mixed corpora.
        """

        if not text or not text.strip():
            return "unknown"

        ethiopic_count = len(ETHIOPIC_RE.findall(text))
        latin_count = len(LATIN_RE.findall(text))

        if ethiopic_count and ethiopic_count >= latin_count:
            return "am"
        if latin_count:
            return "en"
        return "unknown"

    def preprocess(self, text: str, language: str | None = None) -> list[str]:
        """Normalize and tokenize text using language-specific rules."""

        if not text or not text.strip():
            return []

        language = (language or self.detect_language(text)).lower()
        if language.startswith("en"):
            return self._preprocess_english(text)
        if language.startswith("am"):
            return self._preprocess_amharic(text)
        return self._preprocess_generic(text)

    def load_documents(self, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate and normalize a batch of source documents."""

        if not isinstance(documents, list):
            raise TypeError("documents must be a list of dictionaries")

        normalized_documents: list[dict[str, Any]] = []
        temp_id = -1

        for document in documents:
            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary")

            content = str(document.get("content", "")).strip()
            title = str(document.get("title", "")).strip()
            if not content or not title:
                raise ValueError("Each document requires non-empty 'title' and 'content'")

            document_id = document.get("id", document.get("document_id"))
            if not isinstance(document_id, int) or document_id <= 0:
                document_id = temp_id
                temp_id -= 1

            language = str(document.get("language") or self.detect_language(content)).lower()
            if language not in {"en", "am"}:
                language = self.detect_language(content)

            normalized_documents.append(
                {
                    "id": document_id,
                    "title": title,
                    "content": content,
                    "language": language,
                    "source": document.get("source"),
                }
            )

        self.documents = normalized_documents
        return normalized_documents

    def build_index(self, documents: list[dict[str, Any]]) -> None:
        """Build the in-memory inverted index from a document corpus."""

        normalized_documents = self.load_documents(documents)
        index = InvertedIndex()

        for document in normalized_documents:
            tokens = self.preprocess(document["content"], document["language"])
            index.add_document(document["id"], tokens, metadata=document)

        index.finalize()
        self.index = index

    def compute_bm25(self, query: str) -> list[dict[str, Any]]:
        """Rank the current corpus for a query using BM25.

        Cross-language search is supported by expanding the query into the other
        language using the translation helper when possible.
        """

        self._ensure_index_loaded()

        query_variants: list[tuple[str, str]] = []
        detected_language = self.detect_language(query)
        query_variants.append((detected_language, query))

        if detected_language == "en":
            translated = translate_text(query, "am")
            if translated and translated != query:
                query_variants.append(("am", translated))
        elif detected_language == "am":
            translated = translate_text(query, "en")
            if translated and translated != query:
                query_variants.append(("en", translated))

        scores: Dict[int, float] = defaultdict(float)
        for language, query_text in query_variants:
            query_tokens = self.preprocess(query_text, language)
            for term in query_tokens:
                postings = self.index.postings.get(term, {})
                if not postings:
                    continue

                df = self.index.document_frequencies.get(term, len(postings))
                idf = log((self.index.total_documents - df + 0.5) / (df + 0.5) + 1.0)

                for document_id, term_frequency in postings.items():
                    doc_length = self.index.document_lengths.get(document_id, 0) or 1
                    average_length = self.index.average_document_length() or 1.0
                    norm = term_frequency * (self.k1 + 1.0)
                    denom = term_frequency + self.k1 * (1.0 - self.b + self.b * (doc_length / average_length))
                    scores[document_id] += idf * (norm / denom)

        ranked_results = self._results_from_scores(scores)
        return ranked_results

    def query_index(self, query: str, top_k: int = 10, persist_scores: bool = True) -> list[dict[str, Any]]:
        """Query the corpus and optionally persist the scored ranking to MySQL."""

        results = self.compute_bm25(query)[:top_k]
        if persist_scores and results:
            self.save_bm25_scores_to_mysql(query, results)
        return results

    def save_documents_to_mysql(self, documents: list[dict[str, Any]]) -> None:
        """Persist documents to MySQL using utf8mb4-safe parameterized queries."""

        self.ensure_schema()
        normalized_documents = self.load_documents(documents)

        connection = self._connect()
        cursor = connection.cursor()

        try:
            for document in normalized_documents:
                if isinstance(document.get("id"), int) and document["id"] > 0:
                    cursor.execute(
                        """
                        INSERT INTO documents (id, title, content, language, source)
                        VALUES (%s, %s, %s, %s, %s)
                        ON DUPLICATE KEY UPDATE
                            title = VALUES(title),
                            content = VALUES(content),
                            language = VALUES(language),
                            source = VALUES(source)
                        """,
                        (document["id"], document["title"], document["content"], document["language"], document["source"]),
                    )
                else:
                    cursor.execute(
                        """
                        INSERT INTO documents (title, content, language, source)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (document["title"], document["content"], document["language"], document["source"]),
                    )
                    document["id"] = int(cursor.lastrowid)

            connection.commit()
            self.documents = normalized_documents
            if self.index.documents:
                self.build_index(self.documents)
        except mysql.connector.Error as exc:
            connection.rollback()
            logger.exception("Failed to save documents to MySQL")
            raise RuntimeError("Failed to save documents to MySQL") from exc
        finally:
            cursor.close()
            connection.close()

    def save_inverted_index_to_mysql(self) -> None:
        """Persist the current inverted index to MySQL."""

        self.ensure_schema()
        if not self.index.total_documents:
            raise ValueError("Index is empty. Build the index before saving it.")

        connection = self._connect()
        cursor = connection.cursor()

        try:
            for entry in self.index.to_entries():
                cursor.execute(
                    """
                    INSERT INTO inverted_index
                        (term, document_id, term_frequency, document_frequency, total_documents)
                    VALUES (%s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        term_frequency = VALUES(term_frequency),
                        document_frequency = VALUES(document_frequency),
                        total_documents = VALUES(total_documents)
                    """,
                    (
                        entry.term,
                        entry.document_id,
                        entry.term_frequency,
                        entry.document_frequency,
                        entry.total_documents,
                    ),
                )

            connection.commit()
        except mysql.connector.Error as exc:
            connection.rollback()
            logger.exception("Failed to save inverted index to MySQL")
            raise RuntimeError("Failed to save inverted index to MySQL") from exc
        finally:
            cursor.close()
            connection.close()

    def save_bm25_scores_to_mysql(self, query: str, results: list[dict[str, Any]]) -> None:
        """Persist BM25 ranking results for a given query."""

        self.ensure_schema()
        connection = self._connect()
        cursor = connection.cursor()

        try:
            for rank, result in enumerate(results, start=1):
                cursor.execute(
                    """
                    INSERT INTO bm25_scores (query_text, document_id, rank_position, score, ranking_method)
                    VALUES (%s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        rank_position = VALUES(rank_position),
                        score = VALUES(score),
                        ranking_method = VALUES(ranking_method)
                    """,
                    (
                        query,
                        int(result["id"]),
                        rank,
                        float(result["score"]),
                        "bm25",
                    ),
                )

            connection.commit()
        except mysql.connector.Error as exc:
            connection.rollback()
            logger.exception("Failed to save BM25 scores to MySQL")
            raise RuntimeError("Failed to save BM25 scores to MySQL") from exc
        finally:
            cursor.close()
            connection.close()

    def load_documents_from_mysql(self) -> list[dict[str, Any]]:
        """Load document records from the documents table."""

        self.ensure_schema()
        connection = self._connect()
        cursor = connection.cursor(dictionary=True)

        try:
            cursor.execute("SELECT id, title, content, language, source FROM documents ORDER BY id ASC")
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except mysql.connector.Error as exc:
            logger.exception("Failed to load documents from MySQL")
            raise RuntimeError("Failed to load documents from MySQL") from exc
        finally:
            cursor.close()
            connection.close()

    def ensure_schema(self) -> None:
        """Create utf8mb4-safe database tables if they do not already exist."""

        if self._schema_ready:
            return

        connection = self._connect(connect_database=False)
        cursor = connection.cursor()

        try:
            cursor.execute(
                f"""
                CREATE DATABASE IF NOT EXISTS `{self.db_config['database']}`
                CHARACTER SET utf8mb4
                COLLATE utf8mb4_unicode_ci
                """
            )
            cursor.execute(f"USE `{self.db_config['database']}`")
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    title VARCHAR(255) NOT NULL,
                    content LONGTEXT NOT NULL,
                    language VARCHAR(16) NOT NULL,
                    source VARCHAR(255) NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    INDEX idx_documents_language (language)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS inverted_index (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    term VARCHAR(255) NOT NULL,
                    document_id INT NOT NULL,
                    term_frequency INT NOT NULL,
                    document_frequency INT NOT NULL,
                    total_documents INT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    UNIQUE KEY uq_term_document (term, document_id),
                    INDEX idx_term (term),
                    INDEX idx_document_id (document_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS bm25_scores (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    document_id INT NOT NULL,
                    rank_position INT NOT NULL,
                    score DOUBLE NOT NULL,
                    ranking_method VARCHAR(32) NOT NULL DEFAULT 'bm25',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    UNIQUE KEY uq_query_document (query_text(255), document_id, ranking_method),
                    INDEX idx_query_method (ranking_method)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
            connection.commit()
            self._schema_ready = True
        except mysql.connector.Error as exc:
            connection.rollback()
            logger.exception("Failed to create schema")
            raise RuntimeError("Failed to create schema") from exc
        finally:
            cursor.close()
            connection.close()

    def _ensure_index_loaded(self) -> None:
        if self.index.total_documents:
            return

        if self.documents:
            self.build_index(self.documents)
            return

        try:
            loaded_documents = self.load_documents_from_mysql()
        except RuntimeError:
            loaded_documents = []

        if loaded_documents:
            self.build_index(loaded_documents)

    def _results_from_scores(self, scores: Dict[int, float]) -> list[dict[str, Any]]:
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results: list[dict[str, Any]] = []

        for rank, (document_id, score) in enumerate(ranked, start=1):
            document = self.index.documents.get(document_id, {})
            results.append(
                {
                    "rank": rank,
                    "id": document_id,
                    "title": document.get("title"),
                    "content": document.get("content", ""),
                    "language": document.get("language"),
                    "source": document.get("source"),
                    "score": float(score),
                    "snippet": str(document.get("content", ""))[:240],
                }
            )

        return results

    def _preprocess_english(self, text: str) -> list[str]:
        normalized = self._normalize_common(text).lower()
        tokens = ENGLISH_TOKEN_RE.findall(normalized)
        stop_words = self._english_stopwords()
        processed: list[str] = []

        for token in tokens:
            if token in stop_words:
                continue
            stemmed = _PORTER_STEMMER.stem(token)
            if stemmed:
                processed.append(stemmed)

        return processed

    def _preprocess_amharic(self, text: str) -> list[str]:
        normalized = self._normalize_common(text)
        normalized = self._normalize_amharic_text(normalized)
        tokens = AMHARIC_TOKEN_RE.findall(normalized)
        processed: list[str] = []

        for token in tokens:
            if token in AMHARIC_STOPWORDS:
                continue
            processed.append(self._light_amharic_normalize(token))

        return [token for token in processed if token]

    def _preprocess_generic(self, text: str) -> list[str]:
        normalized = self._normalize_common(text).lower()
        return [token for token in re.findall(r"\w+", normalized) if token]

    def _normalize_common(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", str(text))
        text = text.replace("\u200c", "").replace("\u200d", "")
        text = WHITESPACE_RE.sub(" ", text)
        return text.strip()

    def _normalize_amharic_text(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\u200c", "").replace("\u200d", "")
        text = PUNCT_RE.sub(" ", text)
        text = WHITESPACE_RE.sub(" ", text)
        return text.strip()

    def _light_amharic_normalize(self, token: str) -> str:
        token = token.strip()
        for suffix in ("ዎች", "ኛ", "ች", "ው", "ን", "ም"):
            if token.endswith(suffix) and len(token) > len(suffix) + 1:
                return token[: -len(suffix)]
        return token

    def _english_stopwords(self) -> set[str]:
        global _ENGLISH_STOPWORDS_CACHE
        if _ENGLISH_STOPWORDS_CACHE is not None:
            return _ENGLISH_STOPWORDS_CACHE

        try:
            try:
                stopwords.words("english")
            except LookupError:
                nltk.download("stopwords", quiet=True)
            _ENGLISH_STOPWORDS_CACHE = set(stopwords.words("english"))
        except Exception:
            _ENGLISH_STOPWORDS_CACHE = {
                "a",
                "an",
                "and",
                "are",
                "as",
                "at",
                "be",
                "but",
                "by",
                "for",
                "if",
                "in",
                "into",
                "is",
                "it",
                "no",
                "not",
                "of",
                "on",
                "or",
                "such",
                "that",
                "the",
                "their",
                "then",
                "there",
                "these",
                "they",
                "this",
                "to",
                "was",
                "will",
                "with",
            }

        return _ENGLISH_STOPWORDS_CACHE

    def _connect(self, *, connect_database: bool = True) -> mysql.connector.MySQLConnection:
        config = self.db_config.copy()
        if not connect_database:
            config = config.copy()
            config.pop("database", None)

        return mysql.connector.connect(
            host=config["host"],
            port=config["port"],
            user=config["user"],
            password=config["password"],
            database=config.get("database"),
            charset=config["charset"],
            collation=config["collation"],
            use_unicode=True,
            autocommit=False,
        )


def build_index(tokenized_documents: Dict[int, List[str]]) -> InvertedIndex:
    """Backward-compatible helper for existing callers.

    The current FastAPI search route still expects a simple in-memory inverted
    index, so this wrapper preserves that behavior while the production class is
    added alongside it.
    """

    index = InvertedIndex()
    for doc_id, tokens in tokenized_documents.items():
        index.add_document(doc_id, tokens)
    index.finalize()
    return index


__all__ = ["IRCore", "InvertedIndex", "InvertedIndexEntry", "build_index"]

"""
tests/test_retrieval.py
------------------------
Tests for SemanticRetriever — uses a tiny in-memory FAISS index
so no pre-built index file or GPU is required.
"""

import json
import sqlite3
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'backend'))

from data_processing import create_database


# ── Helpers ───────────────────────────────────────────────────────────────────
def _seed_db(db_path: str):
    """Insert 3 sample rows into the qna table."""
    rows = [
        ("id1", "What is diabetes?", "[]", "[]", "Diabetes is a chronic condition.", "[]", "yes", "json", "Diabetes", "information"),
        ("id2", "Symptoms of hypertension?", "[]", "[]", "Hypertension causes headaches.", "[]", "yes", "json", "Hypertension", "symptoms"),
        ("id3", "How is cancer treated?", "[]", "[]", "Cancer is treated with chemotherapy.", "[]", "yes", "json", "Cancer", "treatment"),
    ]
    conn = sqlite3.connect(db_path)
    conn.executemany(
        "INSERT OR REPLACE INTO qna "
        "(id, question, contexts, labels, long_answer, meshes, final_decision, source_file, focus, qtype) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def seeded_db(tmp_path):
    db = str(tmp_path / 'test.db')
    create_database(db)
    _seed_db(db)
    return db


@pytest.fixture
def retriever_with_mock_index(seeded_db, tmp_path):
    """
    Build a SemanticRetriever using a real (tiny) sentence-transformers model
    but a temporary DB and index so tests are self-contained.
    """
    from retrieval import SemanticRetriever
    index_path      = str(tmp_path / 'test.faiss')
    id_mapping_path = str(tmp_path / 'id_mapping.json')

    r = SemanticRetriever(
        db_path=seeded_db,
        index_path=index_path,
        id_mapping_path=id_mapping_path,
    )
    r.build_index()
    return r


# ── Tests ─────────────────────────────────────────────────────────────────────
class TestBuildIndex:
    def test_index_file_created(self, retriever_with_mock_index, tmp_path):
        assert (tmp_path / 'test.faiss').exists()

    def test_id_mapping_file_created(self, retriever_with_mock_index, tmp_path):
        assert (tmp_path / 'id_mapping.json').exists()

    def test_index_has_correct_vectors(self, retriever_with_mock_index):
        assert retriever_with_mock_index.index.ntotal == 3


class TestLoadIndex:
    def test_load_returns_true(self, retriever_with_mock_index):
        # index is already loaded during fixture build; reload to test load path
        retriever_with_mock_index.index = None
        result = retriever_with_mock_index.load_index()
        assert result is True
        assert retriever_with_mock_index.index is not None

    def test_load_returns_false_when_files_missing(self, seeded_db, tmp_path):
        from retrieval import SemanticRetriever
        r = SemanticRetriever(
            db_path=seeded_db,
            index_path=str(tmp_path / 'nonexistent.faiss'),
            id_mapping_path=str(tmp_path / 'nonexistent.json'),
        )
        assert r.load_index() is False


class TestRetrieve:
    def test_returns_results(self, retriever_with_mock_index):
        results = retriever_with_mock_index.retrieve("diabetes symptoms", top_k=2)
        assert len(results) > 0

    def test_result_has_required_keys(self, retriever_with_mock_index):
        results = retriever_with_mock_index.retrieve("cancer treatment", top_k=1)
        assert results
        keys = {"rank", "id", "distance", "question", "long_answer", "contexts", "meshes", "focus", "qtype"}
        assert keys.issubset(results[0].keys())

    def test_distance_is_float(self, retriever_with_mock_index):
        results = retriever_with_mock_index.retrieve("headache", top_k=1)
        assert isinstance(results[0]["distance"], float)

    def test_top_k_respected(self, retriever_with_mock_index):
        results = retriever_with_mock_index.retrieve("treatment", top_k=2)
        assert len(results) <= 2

    def test_rank_is_sequential(self, retriever_with_mock_index):
        results = retriever_with_mock_index.retrieve("medicine", top_k=3)
        for i, r in enumerate(results):
            assert r["rank"] == i + 1

    def test_returns_empty_when_index_missing(self, seeded_db, tmp_path):
        from retrieval import SemanticRetriever
        r = SemanticRetriever(
            db_path=seeded_db,
            index_path=str(tmp_path / 'no.faiss'),
            id_mapping_path=str(tmp_path / 'no.json'),
        )
        # load_index will fail silently → retrieve should return []
        results = r.retrieve("test")
        assert results == []

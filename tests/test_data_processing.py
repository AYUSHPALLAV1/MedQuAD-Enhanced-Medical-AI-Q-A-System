"""
tests/test_data_processing.py
------------------------------
Unit tests for the data ingestion pipeline.
Uses a temporary SQLite database so the production DB is never touched.
"""

import json
import sqlite3
import sys
import tempfile
import os
from pathlib import Path
import pytest

# Allow importing from backend/
sys.path.insert(0, str(Path(__file__).parent.parent / 'backend'))

from data_processing import create_database, load_json_dataset, load_xml_datasets


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def tmp_db(tmp_path):
    """Provide a fresh, temporary SQLite DB path."""
    db = str(tmp_path / 'test.db')
    create_database(db)
    return db


@pytest.fixture
def sample_json(tmp_path):
    """Write a minimal ori_pqaa-style JSON file and return its Path."""
    data = {
        "12345678": {
            "QUESTION": "Is aspirin effective for headaches?",
            "CONTEXTS": ["Aspirin is a common analgesic.", "It blocks prostaglandin synthesis."],
            "LABELS": ["BACKGROUND", "RESULTS"],
            "LONG_ANSWER": "Yes, aspirin is effective for mild to moderate headaches.",
            "MESHES": ["Aspirin", "Headache"],
            "final_decision": "yes"
        },
        "87654321": {
            "QUESTION": "Does ibuprofen reduce fever?",
            "CONTEXTS": ["Ibuprofen is an NSAID."],
            "LABELS": ["BACKGROUND"],
            "LONG_ANSWER": "Yes, ibuprofen effectively reduces fever.",
            "MESHES": ["Ibuprofen", "Fever"],
            "final_decision": "yes"
        }
    }
    p = tmp_path / 'sample.json'
    p.write_text(json.dumps(data), encoding='utf-8')
    return p


@pytest.fixture
def sample_xml_dir(tmp_path):
    """Create a minimal XML QA file mimicking MedQuAD structure."""
    xml_dir = tmp_path / 'TestSource_QA'
    xml_dir.mkdir()
    xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
<Document id="0000001_1" source="TestSource" url="https://example.com">
<Focus>Test Disease</Focus>
<QAPairs>
  <QAPair pid="1">
    <Question qid="0000001_1-1" qtype="information">What is Test Disease?</Question>
    <Answer>Test Disease is a fictional condition used for unit testing.</Answer>
  </QAPair>
  <QAPair pid="2">
    <Question qid="0000001_1-2" qtype="treatment">How is Test Disease treated?</Question>
    <Answer>Test Disease is treated with fictional medication.</Answer>
  </QAPair>
</QAPairs>
</Document>'''
    (xml_dir / '0000001_1.xml').write_text(xml_content, encoding='utf-8')
    return tmp_path   # return the parent so load_xml_datasets can walk it


# ── Tests ─────────────────────────────────────────────────────────────────────
class TestCreateDatabase:
    def test_creates_db_file(self, tmp_db):
        assert os.path.exists(tmp_db)

    def test_qna_table_exists(self, tmp_db):
        conn = sqlite3.connect(tmp_db)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        conn.close()
        assert 'qna' in tables

    def test_idempotent(self, tmp_db):
        """Calling create_database twice should not raise."""
        create_database(tmp_db)


class TestLoadJsonDataset:
    def test_inserts_correct_count(self, tmp_db, sample_json):
        load_json_dataset(sample_json, 'test_source', tmp_db)
        conn = sqlite3.connect(tmp_db)
        count = conn.execute('SELECT COUNT(*) FROM qna').fetchone()[0]
        conn.close()
        assert count == 2

    def test_question_field_stored(self, tmp_db, sample_json):
        load_json_dataset(sample_json, 'test_source', tmp_db)
        conn = sqlite3.connect(tmp_db)
        row = conn.execute(
            "SELECT question FROM qna WHERE id = '12345678'"
        ).fetchone()
        conn.close()
        assert row is not None
        assert "aspirin" in row[0].lower()

    def test_long_answer_stored(self, tmp_db, sample_json):
        load_json_dataset(sample_json, 'test_source', tmp_db)
        conn = sqlite3.connect(tmp_db)
        row = conn.execute(
            "SELECT long_answer FROM qna WHERE id = '12345678'"
        ).fetchone()
        conn.close()
        assert "effective" in row[0].lower()

    def test_handles_missing_file_gracefully(self, tmp_db, tmp_path):
        """Should log an error but NOT raise."""
        load_json_dataset(tmp_path / 'nonexistent.json', 'missing', tmp_db)

    def test_duplicate_insert_uses_replace(self, tmp_db, sample_json):
        load_json_dataset(sample_json, 'test_source', tmp_db)
        load_json_dataset(sample_json, 'test_source', tmp_db)   # second call
        conn = sqlite3.connect(tmp_db)
        count = conn.execute('SELECT COUNT(*) FROM qna').fetchone()[0]
        conn.close()
        assert count == 2    # still 2, not 4


class TestLoadXmlDatasets:
    def test_inserts_xml_records(self, tmp_db, sample_xml_dir):
        load_xml_datasets(sample_xml_dir, tmp_db)
        conn = sqlite3.connect(tmp_db)
        count = conn.execute('SELECT COUNT(*) FROM qna').fetchone()[0]
        conn.close()
        assert count == 2

    def test_focus_field_populated(self, tmp_db, sample_xml_dir):
        load_xml_datasets(sample_xml_dir, tmp_db)
        conn = sqlite3.connect(tmp_db)
        row = conn.execute(
            "SELECT focus FROM qna WHERE id = '0000001_1-1'"
        ).fetchone()
        conn.close()
        assert row is not None
        assert row[0] == 'Test Disease'

    def test_qtype_field_populated(self, tmp_db, sample_xml_dir):
        load_xml_datasets(sample_xml_dir, tmp_db)
        conn = sqlite3.connect(tmp_db)
        row = conn.execute(
            "SELECT qtype FROM qna WHERE id = '0000001_1-2'"
        ).fetchone()
        conn.close()
        assert row[0] == 'treatment'

    def test_handles_missing_dir_gracefully(self, tmp_db, tmp_path):
        """Should log a warning but NOT raise."""
        load_xml_datasets(tmp_path / 'nonexistent_dir', tmp_db)

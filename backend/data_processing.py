"""
data_processing.py
-------------------
Parses ALL data sources for MedQuAD:
  1. ori_pqaa.json  (BioASQ-style, yes/no answer type)
  2. ori_pqau.json  (BioASQ unanswerable)
  3. MedQuAD-master/*.xml (12 NIH source XML folders, 47,457 QA pairs)

Stores everything in a single SQLite database: backend/medquad.db
"""

import json
import sqlite3
import os
import xml.etree.ElementTree as ET
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ── Paths ────────────────────────────────────────────────────────────────────
BACKEND_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT  = BACKEND_DIR.parent.resolve()
DB_PATH       = str(BACKEND_DIR / 'medquad.db')
XML_ROOT      = PROJECT_ROOT / 'MedQuAD-master'
PQAA_PATH     = PROJECT_ROOT / 'ori_pqaa.json'
PQAU_PATH     = PROJECT_ROOT / 'ori_pqau.json'


# ── Database ─────────────────────────────────────────────────────────────────
def create_database(db_path: str = DB_PATH):
    """Create the SQLite DB schema (idempotent)."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS qna (
            id            TEXT PRIMARY KEY,
            question      TEXT NOT NULL,
            contexts      TEXT,
            labels        TEXT,
            long_answer   TEXT,
            meshes        TEXT,
            final_decision TEXT,
            source_file   TEXT,
            focus         TEXT,
            qtype         TEXT
        )
    ''')
    conn.commit()
    conn.close()
    logging.info(f"Database ready at {db_path}")


# ── JSON ingestion ────────────────────────────────────────────────────────────
def _insert_batch(db_path, records):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.executemany('''
        INSERT OR REPLACE INTO qna
        (id, question, contexts, labels, long_answer, meshes, final_decision, source_file, focus, qtype)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', records)
    conn.commit()
    conn.close()


def load_json_dataset(file_path: Path, source_name: str, db_path: str = DB_PATH):
    """Load ori_pqaa.json or ori_pqau.json into the database."""
    if not file_path.exists():
        logging.error(f"File {file_path} not found – skipping.")
        return
    logging.info(f"Loading JSON: {file_path.name} …")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    records, chunk_size = [], 5000
    for doc_id, content in data.items():
        q = content.get('QUESTION', '')
        if not q:
            continue
        records.append((
            doc_id,
            q,
            json.dumps(content.get('CONTEXTS', [])),
            json.dumps(content.get('LABELS', [])),
            content.get('LONG_ANSWER', ''),
            json.dumps(content.get('MESHES', [])),
            content.get('final_decision', ''),
            source_name,
            '',   # focus
            ''    # qtype
        ))

    for i in range(0, len(records), chunk_size):
        _insert_batch(db_path, records[i:i + chunk_size])

    logging.info(f"  ✓ Inserted {len(records)} records from {source_name}")


# ── XML ingestion ─────────────────────────────────────────────────────────────
def load_xml_datasets(xml_root: Path = XML_ROOT, db_path: str = DB_PATH):
    """
    Walk every subdirectory in MedQuAD-master and parse all *.xml files.
    Each XML file may contain multiple <QAPair> elements.
    """
    if not xml_root.exists():
        logging.error(f"XML root {xml_root} not found – skipping XML ingestion.")
        return

    xml_files = list(xml_root.rglob('*.xml'))
    logging.info(f"Found {len(xml_files)} XML files in {xml_root}")

    records, total, chunk_size = [], 0, 2000

    for xml_file in xml_files:
        try:
            tree = ET.parse(str(xml_file))
            root = tree.getroot()

            source = root.attrib.get('source', xml_file.parent.name)
            focus  = root.findtext('Focus', default='')

            for pair in root.findall('.//QAPair'):
                q_el = pair.find('Question')
                a_el = pair.find('Answer')
                if q_el is None or a_el is None:
                    continue

                qid      = q_el.attrib.get('qid', f"{xml_file.stem}_{pair.attrib.get('pid','')}")
                question = (q_el.text or '').strip()
                answer   = (a_el.text or '').strip()
                qtype    = q_el.attrib.get('qtype', '')

                if not question or not answer:
                    continue

                records.append((
                    qid,
                    question,
                    json.dumps([]),       # contexts (not in XML format)
                    json.dumps([]),       # labels
                    answer,
                    json.dumps([]),       # meshes
                    '',                   # final_decision
                    source,
                    focus,
                    qtype
                ))
                total += 1

        except ET.ParseError as e:
            logging.warning(f"XML parse error in {xml_file.name}: {e}")
        except Exception as e:
            logging.warning(f"Unexpected error parsing {xml_file.name}: {e}")

        # flush in chunks
        if len(records) >= chunk_size:
            _insert_batch(db_path, records)
            records = []

    if records:
        _insert_batch(db_path, records)

    logging.info(f"  ✓ Inserted {total} records from XML sources")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    create_database(DB_PATH)
    load_json_dataset(PQAA_PATH, 'ori_pqaa', DB_PATH)
    load_json_dataset(PQAU_PATH, 'ori_pqau', DB_PATH)
    load_xml_datasets(XML_ROOT, DB_PATH)

    # Quick count
    conn = sqlite3.connect(DB_PATH)
    count = conn.execute('SELECT COUNT(*) FROM qna').fetchone()[0]
    conn.close()
    logging.info(f"Total records in database: {count}")

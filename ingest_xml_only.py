"""
ingest_xml_only.py
-------------------
Quick ingestion of ONLY the NIH XML files (MedQuAD-master/).
This completes in seconds and gives you ~47,000 records to start with.
Run this first, then optionally run data_processing.py for the BioASQ JSONs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'backend'))

from data_processing import create_database, load_xml_datasets, DB_PATH, XML_ROOT

import sqlite3, os

create_database(DB_PATH)
load_xml_datasets(XML_ROOT, DB_PATH)

conn = sqlite3.connect(DB_PATH)
total = conn.execute("SELECT COUNT(*) FROM qna").fetchone()[0]
conn.close()
print(f"\nQuick ingestion complete. Total records: {total:,}")
print("DB saved to:", DB_PATH)

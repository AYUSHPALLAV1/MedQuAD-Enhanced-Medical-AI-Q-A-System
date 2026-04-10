"""
retrieval.py
-------------
Builds and loads a FAISS semantic search index over the MedQuAD SQLite database.
All paths are resolved relative to this file so the module works regardless of CWD.
"""

import sqlite3
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ── Absolute paths (safe regardless of CWD) ──────────────────────────────────
BACKEND_DIR     = Path(__file__).parent.resolve()
DB_PATH         = str(BACKEND_DIR / 'medquad.db')
FAISS_INDEX_PATH = str(BACKEND_DIR / 'medquad.faiss')
ID_MAPPING_PATH  = str(BACKEND_DIR / 'id_mapping.json')

MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'


class SemanticRetriever:
    def __init__(
        self,
        db_path: str = DB_PATH,
        index_path: str = FAISS_INDEX_PATH,
        id_mapping_path: str = ID_MAPPING_PATH,
    ):
        self.db_path         = db_path
        self.index_path      = index_path
        self.id_mapping_path = id_mapping_path

        logging.info(f"Loading embedding model: {MODEL_NAME}")
        self.model     = SentenceTransformer(MODEL_NAME)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index     = None
        self.id_mapping: List[str] = []

    # ── Index building ────────────────────────────────────────────────────────
    def build_index(self, max_records: int = None):
        """Fetch records from SQLite, compute embeddings, and build a FAISS index."""
        if not os.path.exists(self.db_path):
            logging.error(f"Database not found at {self.db_path}")
            return

        conn   = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = "SELECT id, question, long_answer FROM qna WHERE question != '' AND long_answer != ''"
        if max_records:
            query += f" LIMIT {max_records}"

        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()

        logging.info(f"Loaded {len(rows)} records from database.")
        if not rows:
            logging.error("No records found. Run data_processing.py first.")
            return

        texts_to_embed = []
        self.id_mapping = []

        for record_id, question, long_answer in rows:
            combined = f"Question: {question}\nAnswer: {long_answer or ''}"
            texts_to_embed.append(combined[:512])   # keep under model's effective limit
            self.id_mapping.append(record_id)

        logging.info("Encoding texts … (this may take a while for large datasets)")
        embeddings = self.model.encode(
            texts_to_embed,
            batch_size=128,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        embeddings = embeddings.astype(np.float32)

        logging.info("Building FAISS IndexFlatL2 …")
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)

        faiss.write_index(self.index, self.index_path)
        with open(self.id_mapping_path, 'w', encoding='utf-8') as f:
            json.dump(self.id_mapping, f)

        logging.info(f"FAISS index saved → {self.index_path} ({self.index.ntotal} vectors)")

    # ── Index loading ─────────────────────────────────────────────────────────
    def load_index(self) -> bool:
        """Load a pre-built FAISS index. Returns True on success."""
        if os.path.exists(self.index_path) and os.path.exists(self.id_mapping_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.id_mapping_path, 'r', encoding='utf-8') as f:
                self.id_mapping = json.load(f)
            logging.info(f"FAISS index loaded ({self.index.ntotal} vectors).")
            return True
        logging.warning("FAISS index not found. Run: python retrieval.py  (inside backend/)")
        return False

    # ── Retrieval ─────────────────────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the top_k most semantically similar QA pairs."""
        if self.index is None:
            if not self.load_index():
                return []

        q_emb = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        distances, indices = self.index.search(q_emb, top_k)

        results = []
        conn   = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx < 0 or idx >= len(self.id_mapping):
                continue
            record_id = self.id_mapping[idx]
            cursor.execute(
                "SELECT question, contexts, long_answer, meshes, focus, qtype "
                "FROM qna WHERE id = ?",
                (record_id,),
            )
            row = cursor.fetchone()
            if row:
                question, contexts_json, long_answer, meshes_json, focus, qtype = row
                results.append({
                    "rank":        rank + 1,
                    "id":          record_id,
                    "distance":    float(dist),
                    "question":    question,
                    "long_answer": long_answer or "",
                    "contexts":    json.loads(contexts_json) if contexts_json else [],
                    "meshes":      json.loads(meshes_json)   if meshes_json   else [],
                    "focus":       focus or "",
                    "qtype":       qtype or "",
                })

        conn.close()
        return results


# ── CLI entry-point ───────────────────────────────────────────────────────────
if __name__ == '__main__':
    retriever = SemanticRetriever()

    # Build index — by default use all records. Pass max_records=N for a quick test.
    retriever.build_index()

    # Smoke-test
    test_query = "What is the treatment for breast cancer?"
    print(f"\nTest retrieval: '{test_query}'")
    for r in retriever.retrieve(test_query, top_k=3):
        print(f"  [{r['rank']}] dist={r['distance']:.4f} | {r['question'][:80]}")

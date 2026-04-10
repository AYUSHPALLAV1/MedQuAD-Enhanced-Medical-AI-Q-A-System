"""Quick script to verify database contents and smoke-test API imports."""
import sys, sqlite3, os
from pathlib import Path

BACKEND = Path(__file__).parent / 'backend'
DB = str(BACKEND / 'medquad.db')

# ── DB stats ──────────────────────────────────────────────────────────────────
if not os.path.exists(DB):
    print("ERROR: medquad.db not found. Run: cd backend && python data_processing.py")
    sys.exit(1)

conn = sqlite3.connect(DB)
total      = conn.execute("SELECT COUNT(*) FROM qna").fetchone()[0]
json_c     = conn.execute("SELECT COUNT(*) FROM qna WHERE source_file IN ('ori_pqaa','ori_pqau')").fetchone()[0]
xml_c      = conn.execute("SELECT COUNT(*) FROM qna WHERE source_file NOT IN ('ori_pqaa','ori_pqau') AND source_file != ''").fetchone()[0]
xml_sample = conn.execute("SELECT id, question, focus, qtype, source_file FROM qna WHERE qtype != '' LIMIT 3").fetchall()
conn.close()

print("=" * 60)
print("DATABASE HEALTH CHECK")
print("=" * 60)
print(f"  Total records : {total:,}")
print(f"  JSON records  : {json_c:,}  (ori_pqaa + ori_pqau)")
print(f"  XML records   : {xml_c:,}   (NIH sources)")
print()

if xml_c > 0:
    print("  Sample XML rows:")
    for row in xml_sample:
        doc_id, q, focus, qtype, src = row
        print(f"    [{src}] focus={focus!r} | type={qtype!r}")
        print(f"      Q: {q[:70]}")
else:
    print("  WARNING: No XML records found. Data from MedQuAD-master/ XML files")
    print("  was not ingested yet. Run:  python backend/data_processing.py")

# ── Import checks ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("IMPORT / MODULE CHECKS")
print("=" * 60)
sys.path.insert(0, str(BACKEND))

modules = [
    ("safety",          "apply_safety_layer"),
    ("verification",    "get_pubmed_citations"),
    ("data_processing", "create_database"),
    ("retrieval",       "SemanticRetriever"),
    ("generation",      "AnswerGenerator"),
]

all_ok = True
for mod, attr in modules:
    try:
        m = __import__(mod)
        getattr(m, attr)
        print(f"  OK  {mod}.{attr}")
    except ImportError as e:
        print(f"  FAIL {mod}: {e}")
        all_ok = False
    except Exception as e:
        print(f"  WARN {mod}.{attr}: {e}")

print()
print("=" * 60)
if all_ok and total > 0:
    print("  ALL CHECKS PASSED")
else:
    print("  SOME ISSUES FOUND  (see above)")
print("=" * 60)

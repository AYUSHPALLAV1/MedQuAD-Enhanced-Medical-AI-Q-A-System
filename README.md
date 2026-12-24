# 🏥 MedQuAD Enhanced — Medical AI Q&A System

The API defaults to `google/flan-t5-small`. The larger fine-tuning notebook is optional. The example PMID below illustrates the response format and has not been verified. Use this prototype only for retrieval experiments.

An advanced Medical Question Answering system built on top of the [MedQuAD dataset](https://github.com/abachaa/MedQuAD) from 12 NIH sources, enhanced with semantic search, generative AI, PubMed citations, safety detection, and a modern React frontend.

---

## 📁 Project Structure

```
MedQuAD-master/
├── MedQuAD-master/          # Original 47,457 XML Q&A pairs from 12 NIH sources
├── ori_pqaa.json             # BioASQ-yes/no dataset (~680k entries)
├── ori_pqau.json             # BioASQ-unanswerable dataset
│
├── backend/
│   ├── data_processing.py    # Parses XML + JSON → SQLite DB
│   ├── retrieval.py          # FAISS semantic search engine
│   ├── generation.py         # Flan-T5 answer generation
│   ├── safety.py             # Emergency detection + confidence scoring
│   ├── verification.py       # PubMed live citations via NCBI API
│   ├── api.py                # FastAPI server (main entry point)
│   ├── requirements.txt      # Python dependencies
│   ├── medquad.db            # SQLite database (auto-created)
│   ├── medquad.faiss         # FAISS index (auto-created)
│   └── id_mapping.json       # FAISS ↔ SQLite mapping (auto-created)
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # Main chat interface component
│   │   ├── App.css           # Component styles (glassmorphism)
│   │   ├── index.css         # Global CSS variables & animations
│   │   └── main.jsx          # React entry point
│   ├── index.html
│   └── package.json
│
├── tests/
│   ├── test_data_processing.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_safety.py
│
├── colab_training_pipeline.ipynb   # Google Colab fine-tuning notebook
└── pyproject.toml                  # pytest configuration
```

---

## 📦 Note on Large Files (GitHub Size Limits)

To comply with GitHub's 100MB file size limits, the following large files are ignored in `.gitignore` and **must be downloaded/handled separately** if you are cloning this repository from scratch:
- `ori_pqaa.json` (~500MB) – BioASQ dataset (required for database building)
- `ori_pqau.json` (~140MB) – BioASQ dataset
- `backend/medquad_flan_t5_finetuned/` (~3GB) – Fine-tuned model generated from Colab
- `backend/medquad.db` & `backend/medquad.faiss` – Re-generated automatically by running `data_processing.py` and `retrieval.py`

---

## ⚙️ Prerequisites

- **Python 3.10+**
- **Node.js 18+** and **npm**
- Internet connection (for PubMed API + first-run model downloads)
- Optional: NVIDIA GPU for faster generation

---

## 🚀 Setup & Run — Step by Step

### Step 1 — Clone / Navigate to project

```powershell
cd MedQuAD-Enhanced-Medical-AI-Q-A-System
```

---

### Step 2 — Install Python dependencies

```powershell
pip install -r backend/requirements.txt
```

> **Note:** `torch` will download ~2 GB. `sentence-transformers` will download the MiniLM model (~90 MB) on first run.

---

### Step 3 — Build the database

This parses all XML files (47,457 NIH Q&A pairs) **and** the two BioASQ JSON datasets into a single SQLite database:

```powershell
cd backend
python data_processing.py
```

Expected output:
```
✓ Inserted N records from ori_pqaa
✓ Inserted N records from ori_pqau
✓ Inserted N records from XML sources
Total records in database: ~XXXXX
```

> ⏱️ This takes **2–5 minutes** due to the large JSON files.

---

### Step 4 — Build the FAISS semantic index

This encodes all questions into embeddings and saves the FAISS index:

```powershell
# Still inside backend/
python retrieval.py
```

> ⏱️ This takes **5–20 minutes** depending on your CPU. It runs once and is cached.
> For a quick test, edit `retrieval.py` line `retriever.build_index()` to `retriever.build_index(max_records=5000)`.

---

### Step 5 — Start the backend API

```powershell
# Inside backend/
python api.py
```

The API will be live at: **http://localhost:8000**

- `GET  /health` — Check API + model status
- `POST /chat`   — Send a medical question

> **Verify it works:** Open http://localhost:8000/docs in your browser to see the interactive Swagger UI.

---

### Step 6 — Start the frontend

Open a **new terminal**:

```powershell
cd frontend
npm install        # only needed once
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## 🧪 Running Tests

```powershell
# From project root
python -m pytest
```

Or run individual test files:

```powershell
python -m pytest tests/test_safety.py -v
python -m pytest tests/test_data_processing.py -v
python -m pytest tests/test_retrieval.py -v
python -m pytest tests/test_generation.py -v
```

> `test_retrieval.py` downloads the MiniLM model (~90 MB) on first run.

---

## 🤖 Colab Training (Fine-tuning Flan-T5-Large)

### Before you start:
1. Upload `ori_pqaa.json` to **Google Drive → My Drive/** (the root).  
   *(You can see from the screenshot that `ori_pqaa.json` is already there at the root of My Drive.)*

### Steps:
1. Open `colab_training_pipeline.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run all cells in order.
4. The notebook will:
   - Mount your Google Drive automatically
   - Load `ori_pqaa.json` from `My Drive/`
   - Fine-tune `google/flan-t5-large` with FP16 + gradient accumulation
   - Save the trained model to `My Drive/medquad_flan_t5_finetuned/`

### After training:
1. Download `medquad_flan_t5_finetuned/` from Google Drive.
2. Place it inside `backend/`:
   ```
   backend/medquad_flan_t5_finetuned/
   ```
3. Edit **`backend/api.py`** line ~56:
   ```python
   # Change this:
   generator = AnswerGenerator("google/flan-t5-small")
   # To this:
   generator = AnswerGenerator("./medquad_flan_t5_finetuned")
   ```
4. Restart the backend server.

---

## 🔒 Safety Features

The system automatically detects potential medical emergencies and appends an urgent disclaimer. Test phrases that trigger it:
- *"I'm having a heart attack"*
- *"I can't breathe"*
- *"I took an overdose"*
- *"I'm having a seizure"*

---

## 📡 API Reference

### `POST /chat`

**Request:**
```json
{ "query": "What is the treatment for type 2 diabetes?" }
```

**Response:**
```json
{
  "query": "What is the treatment for type 2 diabetes?",
  "answer": "Type 2 diabetes is treated with...\n\n---\n*Disclaimer...*",
  "is_emergency": false,
  "confidence": "High",
  "sources": [
    {
      "question": "How is diabetes managed?",
      "long_answer": "Diabetes management includes...",
      "focus": "Diabetes",
      "qtype": "treatment",
      "distance": 0.312
    }
  ],
  "citations": [
    {
      "pmid": "12345678",
      "title": "Type 2 Diabetes Treatment Guidelines",
      "authors": "Smith J et al.",
      "journal": "NEJM",
      "date": "2023",
      "url": "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    }
  ],
  "retrieval_ok": true,
  "generation_ok": true
}
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `faiss-cpu` install fails | Try `pip install faiss-cpu --no-cache-dir` |
| FAISS index not found on startup | Run `cd backend && python retrieval.py` |
| Model download very slow | Set `HF_HUB_OFFLINE=1` after first download |
| PubMed returns no citations | Check internet connection; API is rate-limited |
| Frontend shows "connecting to backend" | Ensure `python api.py` is running on port 8000 |
| `npm run dev` fails | Run `npm install` first inside `frontend/` |

---

## 📊 Data Sources

| Source | Records | Format |
|---|---|---|
| NIH CancerGov | ~1,000+ | XML |
| NIH GARD | ~6,000+ | XML |
| NIH GHR | ~3,000+ | XML |
| NIH MedlinePlus Health Topics | ~5,000+ | XML |
| NIH NIDDK, NINDS, SeniorHealth, NHLBI, CDC | ~10,000+ | XML |
| NIH Drugs & Supplements | ~1,200+ | XML |
| BioASQ ori_pqaa | ~670k | JSON |
| BioASQ ori_pqau | ~245k | JSON |

---

## ⚠️ Disclaimer

This system is for **educational and research purposes only**. It is **not a substitute** for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.

## Live CPU inference check

Run `python check_public_models.py` from the project root after installing backend/requirements.txt. The initial run downloads public MiniLM and FLAN-T5 weights. It builds a temporary FAISS index from four nonmedical examples without touching the application database.

In the [first grounded run](https://github.com/AYUSHPALLAV1/MedQuAD-Enhanced-Medical-AI-Q-A-System/actions/runs/51651687118), MiniLM ranked the intended passage first for 4/4 questions. The standalone FLAN-T5 probe missed the French capital. With retrieved passages the model returned Paris, Mars, green and 3. The strict text check counted 3/4 because the reference was "Three". This tiny fixture checks integration and exposes a scoring limitation. It does not measure clinical correctness.

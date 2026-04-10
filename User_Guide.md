# MedQuAD Enhanced: User Guide & Setup Instructions

Welcome to the MedQuAD Enhanced project! This guide will walk you through the step-by-step process of setting up, building, and running both the Python backend and the React frontend on your local machine.

---

## 1. Prerequisites

Before you begin, ensure you have the following installed on your system:
- **Python:** Version 3.10 or higher.
- **Node.js & npm:** Version 18+ (required for the Vite frontend).
- **Git:** For cloning or managing the repository (optional if you already downloaded the ZIP).

---

## 2. Backend Setup (Python)

The backend is powered by FastAPI, Sentence Transformers, and FAISS.

### 2.1 Navigate to the Backend Directory
Open a terminal and navigate to the backend folder:
```bash
cd backend
```

### 2.2 Create a Virtual Environment (Recommended)
It is highly recommended to isolate your dependencies using a virtual environment:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 2.3 Install Dependencies
Install the required Python packages from the `requirements.txt` file (if available), or install them manually:
```bash
pip install fastapi uvicorn pydantic sentence-transformers faiss-cpu torch transformers requests
```
*(Note: If you have an NVIDIA GPU, you may want to install `faiss-gpu` and the CUDA-enabled version of PyTorch instead).*

---

## 3. Data Processing & Indexing

Before starting the server, you must process the raw XML/JSON medical datasets and build the semantic search index.

### 3.1 Build the SQLite Database
Run the data processing script to parse the `MedQuAD-master` XML files and JSON datasets into a local SQLite database (`medquad.db`):
```bash
python data_processing.py
```
*Wait for this to finish. You should see logs indicating that thousands of records were successfully inserted into the database.*

### 3.2 Build the FAISS Semantic Index
Once the database is built, you need to create the FAISS vector index so the system can perform rapid semantic search:
```bash
python retrieval.py
```
*This step downloads the `all-MiniLM-L6-v2` embedding model and converts the database texts into vectors. It may take a few minutes depending on your CPU/GPU.*

---

## 4. Running the Backend Server

With the database and index ready, you can start the FastAPI backend server.

Ensure you are still in the `backend` directory, then run:
```bash
python api.py
```
*(Alternatively, you can run `uvicorn api:app --host 0.0.0.0 --port 8000 --reload`)*

You should see output similar to:
```text
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     === MedQuAD API startup ===
```
**Leave this terminal window open** so the backend continues running.

---

## 5. Frontend Setup (React/Vite)

Now, open a **new terminal window** to set up the user interface.

### 5.1 Navigate to the Frontend Directory
Navigate from the project root into the frontend directory:
```bash
cd frontend
```

### 5.2 Install Node Modules
Install the required React dependencies:
```bash
npm install
```

### 5.3 Start the Development Server
Launch the Vite development server:
```bash
npm run dev
```
You will see output indicating the server is running, typically at `http://localhost:5173/`.

---

## 6. Using the Application

1. **Open your Web Browser:** Navigate to the URL provided by Vite (e.g., `http://localhost:5173/`).
2. **Start Chatting:** You will see the MedQuAD Assistant interface. Type a medical query into the chat box (e.g., "What are the symptoms of a heart attack?").
3. **View Results:** The system will return a generated answer, along with verified PubMed citations at the bottom of the response.
4. **Emergency Detection:** Try typing an emergency phrase like "I have severe chest pain" to see the safety layer's emergency alert UI in action.

---

## 7. Troubleshooting

- **FAISS Index Not Found:** If the backend logs complain about a missing FAISS index, ensure you successfully ran `python retrieval.py`.
- **Model Download Issues:** The first time you run `retrieval.py` or `api.py`, it will download NLP models from HuggingFace. Ensure you have a stable internet connection.
- **Frontend Cannot Connect:** If the frontend chat shows an API error, ensure your backend terminal is actively running the FastAPI server on port 8000.
- **GPU Out of Memory (OOM):** If you are using the fine-tuned T5 model and run out of VRAM, the system will automatically fall back to the base model if you remove or rename the `medquad_flan_t5_finetuned` directory.

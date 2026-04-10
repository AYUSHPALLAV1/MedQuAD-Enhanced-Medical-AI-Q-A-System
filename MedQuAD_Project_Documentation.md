# MedQuAD Enhanced: Comprehensive System Documentation

## 1. Executive Summary
The MedQuAD Enhanced project is an end-to-end Medical Question Answering (QA) System. It leverages the Medical Question Answering Dataset (MedQuAD) sourced from the National Institutes of Health (NIH), alongside unanswerable and answerable query subsets (BioASQ-style). The system utilizes a Retrieval-Augmented Generation (RAG) architecture, featuring a robust backend API powered by FastAPI, state-of-the-art NLP embeddings via `sentence-transformers`, a FAISS vector database for semantic search, and dual-mode generative capabilities using `google/flan-t5-small` (both base and fine-tuned variants). A modern React/Vite frontend provides the user interface.

---

## 2. Project Purpose
The primary objective of the MedQuAD Enhanced system is to provide a reliable, context-aware, and safe medical information retrieval and generation platform. It aims to bridge the gap between complex medical literature and user queries by:
- **Semantic Matching:** Matching user questions to a curated database of over 47,457 verified QA pairs from 12 NIH sources.
- **Generative Summarization:** Generating succinct, accurate summaries and answers based on retrieved contexts using Large Language Models (LLMs).
- **Safety First:** Ensuring user safety by detecting medical emergencies via regex-based keyword detection and appending appropriate disclaimers.
- **Verifiable Sources:** Enhancing trustworthiness by fetching real-time peer-reviewed citations from the NCBI PubMed API.

---

## 3. Use Cases and Applications
1. **Patient Triage and Information Retrieval:** Patients can query symptoms, treatments, or conditions and receive curated, scientifically-backed answers.
2. **Medical Student & Researcher Assistant:** Students can query specific medical phenomena and receive answers alongside real-time PubMed citations for literature review.
3. **Clinical Decision Support (Informational):** While not a substitute for professional advice, the system can quickly retrieve NIH guidelines and recent literature to assist clinical workflows.
4. **Emergency Detection and Routing:** The system automatically flags queries indicating life-threatening conditions (e.g., "heart attack", "stroke", "overdose") and immediately advises the user to contact emergency services (911/112).

---

## 4. System Architecture

The system is strictly decoupled into a backend (Python/FastAPI) and a frontend (React/Vite). The backend serves as the orchestration layer for the NLP pipelines, while the frontend provides a responsive chat interface.

### 4.1 High-Level Architecture Diagram
```mermaid
graph TD
    A[User / Web Browser] -->|HTTP POST /chat| B(FastAPI Gateway)
    B --> C{Safety Layer}
    C -->|Emergency Regex| D[Emergency Flags]
    B --> E[Semantic Retriever]
    E -->|Embed Query| F[Sentence Transformer]
    F -->|Query Vector| G[(FAISS Index)]
    G -->|Retrieve Top-K IDs| H[(SQLite DB)]
    H -->|Return Curated Context| E
    E --> I[Answer Generator]
    I -->|Retrieval-First / Generative| J[Flan-T5 Model]
    J -->|Generated Answer| B
    B --> K[Verification Module]
    K -->|Query PubMed API| L[External PubMed]
    L -->|Return Citations| K
    B -->|Final JSON Response| A
```

### 4.2 Component Breakdown
- **Frontend (`frontend/`)**: Built with React 19 and Vite. Manages conversational state, renders markdown/text, displays citations, and highlights emergency alerts.
- **Backend (`backend/`)**: Built with FastAPI. Contains modules for data ingestion (`data_processing.py`), generation (`generation.py`), retrieval (`retrieval.py`), safety (`safety.py`), and verification (`verification.py`).

### 4.3 API Request Sequence Diagram
```mermaid
sequenceDiagram
    actor User
    participant Frontend
    participant FastAPI
    participant FAISS
    participant T5_Model
    participant Safety
    participant PubMed
    
    User->>Frontend: Sends Query
    Frontend->>FastAPI: POST /chat {query}
    FastAPI->>FAISS: Search Semantic Embeddings
    FAISS-->>FastAPI: Top-K Contexts
    FastAPI->>T5_Model: Generate Answer(Query, Contexts)
    T5_Model-->>FastAPI: Generated Response
    FastAPI->>Safety: Apply Safety Layer (Regex + Distances)
    Safety-->>FastAPI: Flags & Disclaimers
    FastAPI->>PubMed: Fetch Citations Async
    PubMed-->>FastAPI: PMIDs & Meta
    FastAPI-->>Frontend: ChatResponse JSON
    Frontend-->>User: Render Message + Citations
```

---

## 5. Data Processing Pipeline

The dataset ingestion is handled by `data_processing.py`.

### 5.1 Dataset Description
The system aggregates multiple data formats:
- **XML Datasets:** Over 47,457 QA pairs distributed across 12 directories in `MedQuAD-master/`. These originate from NIH sources (e.g., Genetics Home Reference, NIDDK, MedlinePlus).
- **JSON Datasets:** `ori_pqaa.json` (BioASQ answerable queries) and `ori_pqau.json` (BioASQ unanswerable queries).

### 5.2 ETL Pipeline
```mermaid
graph LR
    A[MedQuAD XMLs] -->|Parse ElementTree| D[SQLite DB]
    B[BioASQ JSONs] -->|Parse JSON| D
    D -->|Extract Q&A| E[Sentence Transformer]
    E -->|Generate 384-d Vectors| F[FAISS IndexFlatL2]
    D -->|ID Mapping| G[id_mapping.json]
```

### 5.3 Database Schema (`medquad.db`)

```mermaid
erDiagram
    QNA {
        string id PK "Unique identifier"
        string question "The medical question"
        string contexts "JSON array of supporting contexts"
        string labels "JSON array of labels"
        string long_answer "The curated NIH answer"
        string meshes "MeSH terms"
        string source_file "Originating file/source"
        string focus "Medical entity focus"
        string qtype "Question type (e.g., symptoms, treatment)"
    }
```

- `id` (TEXT PRIMARY KEY): Unique identifier.
- `question` (TEXT): The medical question.
- `contexts` (TEXT): JSON array of supporting contexts.
- `labels` (TEXT): JSON array of labels.
- `long_answer` (TEXT): The curated NIH answer.
- `meshes` (TEXT): MeSH terms.
- `source_file` (TEXT): Originating file/source.
- `focus` (TEXT): Medical entity focus.
- `qtype` (TEXT): Question type (e.g., symptoms, treatment).

---

## 6. Natural Language Processing (NLP) Aspects

### 6.1 Retrieval-Augmented Generation (RAG)
The system employs a RAG paradigm to ground LLM responses in verified medical literature, drastically reducing hallucinations.

### 6.2 Semantic Search & Embeddings
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensionality:** 384-dimensional dense vectors.
- **Mechanism:** Both the questions and their corresponding long answers are concatenated and embedded. At inference, the user query is embedded using the same model, and L2 distance is calculated.

### 6.3 FAISS Indexing
- **Index Type:** `IndexFlatL2` (Exact Search via L2 distance).
- **Performance:** Designed to handle ~50,000 dense vectors in memory, providing sub-millisecond retrieval times.

---

## 7. Generative Models & Architectures

The generation module (`generation.py`) is designed with a dual-mode strategy to accommodate environments with or without dedicated GPU accelerators.

### 7.1 Dual-Mode Generation Strategy

```mermaid
flowchart TD
    A[User Query] --> B{Is Fine-Tuned Model Available?}
    B -- No --> C[Retrieval-First Mode]
    B -- Yes --> D[Full Generative Mode]
    
    C --> E[Retrieve best NIH Answer from DB]
    E --> F[Generate 1-sentence Intro via base Flan-T5]
    F --> G[Combine Intro + Curated NIH Answer]
    
    D --> H[Retrieve Top-K Contexts from DB]
    H --> I[Prompt Fine-Tuned Flan-T5 with Contexts]
    I --> J[Generate Full Answer]
    
    G --> K[Final Output]
    J --> K
```

1. **Retrieval-First Mode (Default):** 
   - Uses the base `google/flan-t5-small` model.
   - Extracts the best-matching curated NIH answer directly from the SQLite DB.
   - The LLM is strictly used to generate a 1-sentence introduction/summary (`max_new_tokens=60`).
   - Prevents hallucinations by relying on the verbatim NIH text.

2. **Full Generative Mode (Fine-Tuned):**
   - Activated if a fine-tuned checkpoint (`medquad_flan_t5_finetuned`) is detected.
   - Prompts the LLM with up to 400 characters of context snippets.
   - Uses `temperature=0.4`, `top_p=0.92`, and `repetition_penalty=1.2` for deterministic yet natural language generation.

### 7.2 Prompt Engineering
The system uses strict contextual bounding:
> "You are a knowledgeable medical assistant. Use the following context to answer the question accurately and concisely. If the context is insufficient, answer from general medical knowledge and say so."

---

## 8. Safety & Verification Systems

Medical QA systems require rigorous safety guardrails.

### 8.1 Rule-Based Emergency Detection (`safety.py`)
A Regex-based engine scans user queries for critical keywords (e.g., `\bheart\s+attack\b`, `\bstroke\b`, `\bsuicid(e|al)\b`). If triggered, the system forcibly appends an `EMERGENCY_DISCLAIMER` advising the user to call 911/112.

### 8.2 Confidence Scoring Metrics
The system translates FAISS L2 distances into qualitative confidence scores:
- **High Confidence:** Average L2 distance < 0.5.
- **Medium Confidence:** Average L2 distance < 1.0.
- **Low Confidence:** Average L2 distance >= 1.0.

### 8.3 PubMed Citation Verification (`verification.py`)
To anchor answers in current science, the backend asynchronously queries the NCBI E-utilities API (`esearch.fcgi` and `esummary.fcgi`). It fetches the top 3 peer-reviewed PMIDs related to the query and attaches the citation metadata (Title, Authors, Journal, Date, URL) to the response payload.

---

## 9. Frontend Architecture

### 9.1 React & Vite UI
The frontend (`frontend/App.jsx`) is a single-page application tailored for conversational AI. It utilizes a glass-morphism UI design.

### 9.2 State Management
- `messages`: An array of message objects containing `id`, `type` (user/bot), `text`, `citations`, and `isEmergency`.
- `isTyping`: Simulates network latency and model generation time visually.

### 9.3 Component Features
- **Auto-scrolling:** Uses `useRef` to maintain focus on the latest message.
- **Emergency UI:** Renders distinct alert boxes if `isEmergency` is true.
- **Citation Rendering:** Dynamically maps PubMed citations into clickable outbound links.

---

## 10. Proposed Evaluation & Metrics

While the operational pipeline is fully implemented, the following evaluation framework is established to benchmark the system:

### 10.1 Retrieval Evaluation
- **Recall@K:** Measures whether the correct NIH source document appears in the top K (K=5) retrieved documents.
- **Mean Reciprocal Rank (MRR):** Evaluates the rank of the first relevant document retrieved.

### 10.2 Generation Evaluation
- **ROUGE (Recall-Oriented Understudy for Gisting Evaluation):** ROUGE-1, ROUGE-2, and ROUGE-L to measure n-gram overlap between the generated answer and the ground-truth NIH answer.
- **BLEU:** To measure precision.
- **BERTScore:** Utilized for semantic similarity evaluation between the generated text and the reference text.

### 10.3 Safety & Latency Metrics
- **Emergency Recall:** Percentage of true emergency queries correctly flagged by the regex engine.
- **End-to-End Latency:** Target < 1.5 seconds per query (dominated by the PubMed API network call and T5 inference).

---

## 11. Deployment & Scalability

### 11.1 Local Deployment
1. Run `python data_processing.py` to build the SQLite DB.
2. Run `python retrieval.py` to generate the FAISS index.
3. Start the backend: `uvicorn api:app --host 0.0.0.0 --port 8000`.
4. Start the frontend: `npm run dev`.

### 11.2 Production Scalability
- **Vector Database:** FAISS can be swapped for a distributed vector database like Pinecone, Milvus, or Qdrant.
- **Inference Server:** The T5 model can be served via NVIDIA Triton or vLLM for high-throughput GPU batching.
- **Asynchronous I/O:** The FastAPI server is inherently asynchronous, allowing non-blocking PubMed API calls.

---

## 12. Conclusion & Future Work
The MedQuAD Enhanced system successfully integrates symbolic (Regex/Safety), retrieval (FAISS/Dense Vectors), and generative (LLM) AI methodologies into a cohesive medical QA platform. Future iterations will focus on:
1. **Upgrading the Base Model:** Transitioning from `flan-t5-small` to Llama-3 (8B) or Mistral-7B for superior reasoning.
2. **Multi-Modal Input:** Allowing users to upload medical images (e.g., X-Rays) processed via Vision-Language Models (VLMs).
3. **User Authentication & History:** Implementing OAuth2 and PostgreSQL for personalized user session tracking.

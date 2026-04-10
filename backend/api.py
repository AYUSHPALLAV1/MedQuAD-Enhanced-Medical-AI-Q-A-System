"""
api.py
-------
FastAPI application — the entry point for the MedQuAD enhanced backend.

Run from the project root OR from the backend/ folder:
    python backend/api.py
or:
    cd backend && python api.py
"""

import sys
import logging
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure the backend package is importable regardless of CWD
BACKEND_DIR = Path(__file__).parent.resolve()
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from retrieval import SemanticRetriever
from generation import AnswerGenerator
from safety import apply_safety_layer
from verification import get_pubmed_citations

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

# ── Global singletons (loaded once at startup) ────────────────────────────────
retriever: SemanticRetriever | None = None
generator: AnswerGenerator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML components when the server starts."""
    global retriever, generator

    log.info("=== MedQuAD API startup ===")

    # Retriever
    retriever = SemanticRetriever()
    ok = retriever.load_index()
    if not ok:
        log.warning(
            "FAISS index not found. Retrieval will be skipped until you build the index.\n"
            "Run:  cd backend  &&  python retrieval.py"
        )
        retriever = None

    # Generator: auto-detect fine-tuned model if present, otherwise use base model.
    # The base model uses "retrieval-first" mode (curated NIH answers + light T5 intro).
    # To switch to fine-tuned model later, just drop the folder here and restart:
    #   backend/medquad_flan_t5_finetuned/
    import torch as _torch
    has_gpu = _torch.cuda.is_available()

    finetuned_path = BACKEND_DIR / "medquad_flan_t5_finetuned"
    if finetuned_path.exists() and (finetuned_path / "config.json").exists() and has_gpu:
        model_id = str(finetuned_path)
        log.info(f"Found fine-tuned model at {finetuned_path}")
    else:
        model_id = "google/flan-t5-small"
        if not has_gpu:
            log.info("No GPU detected — skipping 3 GB fine-tuned model. Using lightweight flan-t5-small.")
        else:
            log.info("No fine-tuned model found. Using retrieval-first mode with flan-t5-small.")

    try:
        generator = AnswerGenerator(model_id)
    except Exception as e:
        log.error(f"Generator failed to load: {e}")
        generator = None

    log.info("=== Startup complete ===")
    yield
    log.info("=== MedQuAD API shutdown ===")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="MedQuAD Enhanced API",
    description="Medical Q&A with semantic retrieval, generative answers, PubMed citations, and safety checks.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # In production, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query: str

class Citation(BaseModel):
    pmid:    str
    title:   str
    authors: str
    journal: str
    date:    str
    url:     str

class SourceSnippet(BaseModel):
    question:    str
    long_answer: str
    focus:       str
    qtype:       str
    distance:    float

class ChatResponse(BaseModel):
    query:        str
    answer:       str
    is_emergency: bool
    confidence:   str
    sources:      list[SourceSnippet]
    citations:    list[Citation]
    retrieval_ok: bool
    generation_ok: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check")
async def health_check():
    return {
        "status":        "ok",
        "retrieval_ok":  retriever is not None,
        "generation_ok": generator is not None,
    }


@app.post("/chat", response_model=ChatResponse, summary="Ask a medical question")
async def chat_endpoint(request: ChatRequest):
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # 1. Semantic retrieval
    retrieved = []
    distances = []
    if retriever:
        retrieved = retriever.retrieve(query, top_k=5)
        distances = [r["distance"] for r in retrieved]

    # 2. Answer generation
    raw_answer = "The generation model is not available at this time."
    gen_ok = False
    if generator:
        raw_answer = generator.generate_answer(query, retrieved)
        gen_ok = True

    # 3. Safety layer
    safety = apply_safety_layer(query, raw_answer, distances)

    # 4. PubMed citations (non-blocking — run in thread pool)
    try:
        citations = await asyncio.get_event_loop().run_in_executor(
            None, lambda: get_pubmed_citations(query, max_results=3)
        )
    except Exception:
        citations = []

    # 5. Build source snippets (top 3)
    sources = [
        SourceSnippet(
            question=r["question"],
            long_answer=(r["long_answer"] or "")[:200] + "…",
            focus=r.get("focus", ""),
            qtype=r.get("qtype", ""),
            distance=r["distance"],
        )
        for r in retrieved[:3]
    ]

    return ChatResponse(
        query=query,
        answer=safety["final_answer"],
        is_emergency=safety["is_emergency"],
        confidence=safety["confidence"],
        sources=sources,
        citations=[Citation(**c) for c in citations],
        retrieval_ok=retriever is not None,
        generation_ok=gen_ok,
    )


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True, reload_dirs=[str(BACKEND_DIR)])

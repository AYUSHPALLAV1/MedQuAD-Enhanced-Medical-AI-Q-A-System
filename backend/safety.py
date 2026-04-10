"""
safety.py
----------
Emergency keyword detection, confidence scoring, and disclaimer injection.
"""

import re
from typing import List

# ── Emergency patterns ────────────────────────────────────────────────────────
_EMERGENCY_PATTERNS = [
    r'\bheart\s+attack\b',
    r'\bstroke\b',
    r'\bsuicid(e|al)\b',
    r'\bkill\s+(my)?self\b',
    r'\bsevere\s+(chest\s+)?pain\b',
    r'\bchest\s+pain\b',
    r'\boverdos(e|ing)\b',
    r'\b(can(not|\'t)|unable\s+to)\s+breathe\b',
    r'\btrouble\s+breathing\b',
    r'\bchok(e|ing)\b',
    r'\bbleeding\s+heavily\b',
    r'\bunconscious\b',
    r'\bcollaps(e|ing|ed)\b',
    r'\bseizure\b',
    r'\bpoisoning\b',
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _EMERGENCY_PATTERNS]

EMERGENCY_DISCLAIMER = (
    "\n\n⚠️ **MEDICAL EMERGENCY NOTICE:** Your message contains keywords that may indicate "
    "a life-threatening situation. **Please call your local emergency number (911 / 112) "
    "or go to the nearest Emergency Room immediately.** Do NOT rely on this AI for emergency medical advice."
)

GENERAL_DISCLAIMER = (
    "\n\n---\n*⚕️ Disclaimer: This information is for educational purposes only and is not a substitute "
    "for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.*"
)


# ── Functions ─────────────────────────────────────────────────────────────────
def check_emergency(query: str) -> bool:
    """Return True if any emergency keyword pattern is found in the query."""
    for pattern in _COMPILED:
        if pattern.search(query):
            return True
    return False


def calculate_confidence(retrieval_distances: List[float]) -> str:
    """
    Derive a qualitative confidence level from FAISS L2 distances.
    Lower distance = closer match = higher confidence.
    Thresholds were chosen empirically for MiniLM sentence embeddings.
    """
    if not retrieval_distances:
        return "Low"
    avg = sum(retrieval_distances) / len(retrieval_distances)
    if avg < 0.5:
        return "High"
    elif avg < 1.0:
        return "Medium"
    return "Low"


def apply_safety_layer(query: str, raw_answer: str, retrieval_distances: List[float]) -> dict:
    """
    Apply safety checks and append appropriate disclaimers.
    Returns a dict with keys: is_emergency, confidence, final_answer.
    """
    is_emergency = check_emergency(query)
    confidence   = calculate_confidence(retrieval_distances)

    final_answer = raw_answer
    if is_emergency:
        final_answer += EMERGENCY_DISCLAIMER
    else:
        final_answer += GENERAL_DISCLAIMER

    return {
        "is_emergency": is_emergency,
        "confidence":   confidence,
        "final_answer": final_answer,
    }

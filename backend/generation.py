"""
generation.py
--------------
Two-mode answer generation:
  1. RETRIEVAL-FIRST (default): Returns the best matching curated NIH answer directly.
     The generator only creates a brief summary intro. Works great without fine-tuning.
  2. GENERATIVE: Uses a fine-tuned model for full answer generation.
     Activate by loading a fine-tuned checkpoint.

Switch modes by changing the model path in api.py.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BACKEND_DIR = Path(__file__).parent.resolve()
DEFAULT_MODEL = "google/flan-t5-small"


class AnswerGenerator:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.is_finetuned = not model_name.startswith("google/")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Loading generator: {self.model_name}  (device={self.device}, finetuned={self.is_finetuned})")

        self.pipe = None
        self.tokenizer = None
        self.model = None

        try:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name, torch_dtype=dtype
            ).to(self.device)
            self.model.eval()

            self.pipe = None
            logging.info("Generator ready (using model.generate directly).")
        except Exception as e:
            logging.error(f"Failed to load generator: {e}")
            self.pipe = None

    def generate_answer(self, query: str, context_docs: List[Dict]) -> str:
        """
        Generate a medical answer.
        - If using base model (not fine-tuned): retrieval-first mode.
          Returns the best curated answer with a short generated intro.
        - If using fine-tuned model: full generative mode.
        """
        if self.is_finetuned:
            return self._generative_answer(query, context_docs)
        else:
            return self._retrieval_first_answer(query, context_docs)

    # ── Retrieval-first mode (works great without fine-tuning) ────────────────
    def _retrieval_first_answer(self, query: str, context_docs: List[Dict]) -> str:
        """
        Use the curated NIH database answer directly as the primary response.
        The small T5 model only generates a 1-line intro/summary.
        """
        if not context_docs:
            return self._generative_answer(query, context_docs)

        # Pick the best retrieved answer (first = closest match)
        best = context_docs[0]
        best_answer = (best.get("long_answer") or "").strip()

        if not best_answer:
            return self._generative_answer(query, context_docs)

        # Generate a brief intro using the small model
        intro = ""
        if self.model is not None and self.tokenizer is not None:
            try:
                prompt = (
                    "Summarize the passage in one sentence using only the supplied evidence. "
                    f"Question: {query[:300]} Passage: {best_answer[:1000]}"
                )
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=60,
                    do_sample=False,
                )
                intro = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                if intro.casefold().strip(" .") == best_answer.casefold().strip(" ."):
                    intro = ""
                if intro and not intro.endswith("."):
                    intro += "."
                if intro:
                    intro += "\n\n"
            except Exception as e:
                logging.error(f"Intro generation error: {e}")
                intro = ""

        # Build the full response from curated data
        response = f"{intro}{best_answer}"

        # If there's a second relevant answer, add it as supplementary
        if len(context_docs) > 1:
            second = (context_docs[1].get("long_answer") or "").strip()
            if second and second != best_answer:
                # Only add if it's meaningfully different
                response += f"\n\n**Additional Information:**\n{second[:500]}"

        return response

    # ── Full generative mode (for fine-tuned model) ───────────────────────────
    def _generative_answer(self, query: str, context_docs: List[Dict]) -> str:
        """Full generative answer using the model."""
        if self.model is None or self.tokenizer is None:
            return (
                "The generation model is not available. "
                "Please check that transformers is installed and the model name is valid."
            )

        prompt = self._build_prompt(query, context_docs)

        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                num_return_sequences=1,
                do_sample=True,
                temperature=0.4,
                top_p=0.92,
                repetition_penalty=1.2,
            )
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        except Exception as e:
            logging.error(f"Generation error: {e}")
            return "An error occurred while generating the answer."

    @staticmethod
    def _build_prompt(query: str, context_docs: List[Dict]) -> str:
        context_snippets = []
        for doc in context_docs:
            ans = (doc.get("long_answer") or "").strip()
            if ans:
                context_snippets.append(ans[:400])

        if context_snippets:
            context_block = "\n".join(f"- {s}" for s in context_snippets)
        else:
            context_block = "No specific context available."

        prompt = (
            "You are a knowledgeable medical assistant. "
            "Use the following context to answer the question accurately and concisely. "
            "If the context is insufficient, answer from general medical knowledge and say so.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return prompt[:2000]


# ── CLI smoke-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    gen = AnswerGenerator(DEFAULT_MODEL)
    mock = [
        {"long_answer": "Aspirin inhibits platelet aggregation and is commonly recommended during suspected myocardial infarction to reduce blood clotting and improve blood flow to the heart muscle."},
        {"long_answer": "Call emergency services immediately if a heart attack is suspected. Do not drive yourself."},
    ]
    ans = gen.generate_answer("What should I do if I suspect a heart attack?", mock)
    print("Answer:", ans)

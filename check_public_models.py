"""Exercise real public weights with nonmedical synthetic questions."""
import sqlite3
import tempfile
import time
from pathlib import Path
from backend.retrieval import SemanticRetriever
from backend.generation import AnswerGenerator


def main():
    samples = [
        ("What is the capital of France?", "Paris", "Which city is France's capital?"),
        ("Which planet is the red planet?", "Mars", "Name the planet called red."),
        ("What color is grass?", "Green", "What colour is a grassy lawn?"),
        ("How many sides does a triangle have?", "Three", "Count the sides of a triangle."),
    ]
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        db = str(base / "checks.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE qna(id TEXT,question TEXT,contexts TEXT,long_answer TEXT,meshes TEXT,focus TEXT,qtype TEXT)")
        con.executemany("INSERT INTO qna VALUES(?,?,'[]',?,'[]','','')",
                        [(str(i), q, answer) for i,(q,answer,_) in enumerate(samples)])
        con.commit()
        con.close()
        retriever = SemanticRetriever(db, str(base/"index"), str(base/"ids.json"))
        retriever.build_index()
        hits = 0
        for i, (_, _, query) in enumerate(samples):
            result = retriever.retrieve(query, top_k=1)
            hits += int(bool(result) and result[0]["id"] == str(i))
        print(f"RESULT MiniLM retrieval top1={hits}/{len(samples)}", flush=True)
        assert hits >= 3
        generator = AnswerGenerator()
        assert generator.model is not None, "FLAN-T5 failed to load"
        inputs = generator.tokenizer("Answer briefly: What is the capital of France?", return_tensors="pt").to(generator.device)
        start = time.perf_counter()
        tokens = generator.model.generate(**inputs, max_new_tokens=12, do_sample=False)
        answer = generator.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
        print(f"RESULT FLAN-T5 answer={answer!r} elapsed_ms={(time.perf_counter()-start)*1000:.0f}")
        assert answer and "paris" in answer.lower()


if __name__ == "__main__":
    main()

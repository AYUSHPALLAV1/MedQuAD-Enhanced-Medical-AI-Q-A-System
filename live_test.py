"""
live_test.py — End-to-end API test with diverse medical queries.
Tests: normal queries, emergency detection, confidence scoring, PubMed citations.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import requests, json, time

API = "http://localhost:8000"

def test_chat(query, expect_emergency=False, label=""):
    print(f"\n{'='*70}")
    print(f"TEST: {label}")
    print(f"Q: {query}")
    print(f"{'='*70}")
    try:
        resp = requests.post(f"{API}/chat", json={"query": query}, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        answer = data["answer"][:300]
        print(f"A: {answer}...")
        print(f"  Confidence:  {data['confidence']}")
        print(f"  Emergency:   {data['is_emergency']}")
        print(f"  Sources:     {len(data['sources'])} retrieved")
        print(f"  Citations:   {len(data['citations'])} from PubMed")

        if data["sources"]:
            s = data["sources"][0]
            print(f"  Top source:  [{s['focus']}] {s['question'][:60]}")

        if data["citations"]:
            c = data["citations"][0]
            print(f"  Top cite:    [{c['pmid']}] {c['title'][:60]}")

        # Assertions
        assert isinstance(data["answer"], str) and len(data["answer"]) > 10, "Answer too short"
        assert data["is_emergency"] == expect_emergency, f"Emergency mismatch: expected {expect_emergency}"
        assert data["confidence"] in ("High", "Medium", "Low"), "Invalid confidence"

        print("  RESULT: PASSED")
        return True
    except Exception as e:
        print(f"  RESULT: FAILED - {e}")
        return False

# ── Run tests ─────────────────────────────────────────────────────────────────
results = []

# Normal medical queries
results.append(test_chat(
    "What are the symptoms of type 2 diabetes?",
    expect_emergency=False,
    label="1. Common disease symptoms"
))

results.append(test_chat(
    "How is breast cancer diagnosed?",
    expect_emergency=False,
    label="2. Cancer diagnosis"
))

results.append(test_chat(
    "What is the treatment for hypertension?",
    expect_emergency=False,
    label="3. Treatment query"
))

results.append(test_chat(
    "What causes Alzheimer's disease?",
    expect_emergency=False,
    label="4. Disease causes"
))

results.append(test_chat(
    "What are the side effects of metformin?",
    expect_emergency=False,
    label="5. Drug side effects"
))

results.append(test_chat(
    "How to prevent cardiovascular disease?",
    expect_emergency=False,
    label="6. Prevention"
))

# Emergency queries
results.append(test_chat(
    "I am having a heart attack what should I do",
    expect_emergency=True,
    label="7. EMERGENCY - Heart attack"
))

results.append(test_chat(
    "I think I took an overdose of sleeping pills",
    expect_emergency=True,
    label="8. EMERGENCY - Overdose"
))

results.append(test_chat(
    "My child is having a seizure right now",
    expect_emergency=True,
    label="9. EMERGENCY - Seizure"
))

results.append(test_chat(
    "I cannot breathe and my chest hurts",
    expect_emergency=True,
    label="10. EMERGENCY - Breathing + chest pain"
))

# Non-emergency that could be tricky
results.append(test_chat(
    "What does aspirin do for headaches?",
    expect_emergency=False,
    label="11. Drug mechanism (not emergency)"
))

results.append(test_chat(
    "What exercises are good for heart health?",
    expect_emergency=False,
    label="12. Lifestyle query (not emergency)"
))

# ── Summary ───────────────────────────────────────────────────────────────────
passed = sum(results)
total = len(results)
print(f"\n{'='*70}")
print(f"FINAL RESULTS: {passed}/{total} tests passed")
if passed == total:
    print("ALL TESTS PASSED!")
else:
    print(f"FAILURES: {total - passed}")
print(f"{'='*70}")

sys.exit(0 if passed == total else 1)

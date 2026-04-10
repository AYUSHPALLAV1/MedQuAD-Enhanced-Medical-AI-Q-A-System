"""
tests/test_safety.py
---------------------
Unit tests for the safety layer (emergency detection + confidence scoring).
No ML models are loaded — pure unit tests.
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'backend'))

from safety import check_emergency, calculate_confidence, apply_safety_layer


class TestCheckEmergency:
    # ── Should trigger ────────────────────────────────────────────────────────
    @pytest.mark.parametrize("query", [
        "I am having a heart attack",
        "She had a stroke last night",
        "I want to kill myself",
        "I took an overdose of pills",
        "I cannot breathe properly",
        "He is unconscious on the floor",
        "I am choking on food",
        "There is severe chest pain",
        "I am having a seizure",
        "I think I am collapsing",
        "The child is bleeding heavily",
        "Possible poisoning from chemicals",
    ])
    def test_detects_emergency(self, query):
        assert check_emergency(query) is True, f"Expected emergency for: '{query}'"

    # ── Should NOT trigger ────────────────────────────────────────────────────
    @pytest.mark.parametrize("query", [
        "What is the treatment for breast cancer?",
        "How does aspirin work?",
        "What are the side effects of metformin?",
        "Symptoms of type 2 diabetes",
        "How is hypertension diagnosed?",
    ])
    def test_no_false_positives(self, query):
        assert check_emergency(query) is False, f"False positive for: '{query}'"

    def test_case_insensitive(self):
        assert check_emergency("HEART ATTACK symptoms") is True
        assert check_emergency("Heart Attack") is True

    def test_empty_query(self):
        assert check_emergency("") is False

    def test_partial_word_no_match(self):
        # 'stroked' should not match '\bstroke\b'
        assert check_emergency("I stroked the cat") is False


class TestCalculateConfidence:
    def test_high_confidence_low_distance(self):
        assert calculate_confidence([0.1, 0.2, 0.3]) == "High"

    def test_medium_confidence(self):
        assert calculate_confidence([0.6, 0.7, 0.8]) == "Medium"

    def test_low_confidence_high_distance(self):
        assert calculate_confidence([1.5, 2.0, 2.5]) == "Low"

    def test_empty_distances_returns_low(self):
        assert calculate_confidence([]) == "Low"

    def test_single_distance_high(self):
        assert calculate_confidence([0.4]) == "High"

    def test_single_distance_low(self):
        assert calculate_confidence([1.2]) == "Low"


class TestApplySafetyLayer:
    def test_emergency_disclaimer_appended(self):
        result = apply_safety_layer("I am having a heart attack", "Call a doctor.", [0.3])
        assert result["is_emergency"] is True
        assert "EMERGENCY" in result["final_answer"].upper() or "emergency" in result["final_answer"].lower()

    def test_general_disclaimer_appended_for_normal_query(self):
        result = apply_safety_layer("What is diabetes?", "Diabetes is...", [0.4])
        assert result["is_emergency"] is False
        assert "disclaimer" in result["final_answer"].lower() or "educational" in result["final_answer"].lower()

    def test_confidence_in_result(self):
        result = apply_safety_layer("test query", "some answer", [0.2])
        assert result["confidence"] in ("High", "Medium", "Low")

    def test_result_keys(self):
        result = apply_safety_layer("test", "answer", [])
        assert set(result.keys()) == {"is_emergency", "confidence", "final_answer"}

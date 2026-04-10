"""
tests/test_generation.py
-------------------------
Unit tests for AnswerGenerator.
The actual HuggingFace pipeline is mocked so these run fast with no GPU.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'backend'))


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_generator():
    """AnswerGenerator with the HuggingFace pipeline fully mocked."""
    with patch('generation.pipeline') as mock_pipe_fn:
        mock_pipe = MagicMock()
        mock_pipe.return_value = [{"generated_text": "Mocked medical answer."}]
        mock_pipe_fn.return_value = mock_pipe

        from generation import AnswerGenerator
        gen = AnswerGenerator("google/flan-t5-small")
        gen.pipe = mock_pipe     # ensure the mock is actually used
        yield gen


@pytest.fixture
def mock_context():
    return [
        {"long_answer": "Aspirin reduces inflammation.", "question": "What does aspirin do?"},
        {"long_answer": "Ibuprofen is an NSAID.", "question": "What is ibuprofen?"},
    ]


# ── Tests ─────────────────────────────────────────────────────────────────────
class TestAnswerGenerator:
    def test_generate_returns_string(self, mock_generator, mock_context):
        ans = mock_generator.generate_answer("What is aspirin?", mock_context)
        assert isinstance(ans, str)

    def test_generate_uses_context(self, mock_generator, mock_context):
        mock_generator.generate_answer("What is aspirin?", mock_context)
        # The mocked pipe should have been called once
        mock_generator.pipe.assert_called_once()

    def test_generate_with_empty_context(self, mock_generator):
        ans = mock_generator.generate_answer("What is cancer?", [])
        assert isinstance(ans, str)
        assert len(ans) > 0

    def test_prompt_contains_question(self, mock_generator, mock_context):
        """Verify the built prompt actually includes the user query."""
        query = "How does penicillin work?"
        # Capture the prompt passed to the pipe
        captured = {}
        def capture_call(prompt, **kwargs):
            captured['prompt'] = prompt
            return [{"generated_text": "Captured."}]

        mock_generator.pipe.side_effect = capture_call
        mock_generator.generate_answer(query, mock_context)
        assert query in captured.get('prompt', '')

    def test_answer_contains_context(self, mock_generator, mock_context):
        """In retrieval-first mode, the answer should contain the curated context."""
        mock_generator.pipe.return_value = [{"generated_text": "Brief intro."}]
        answer = mock_generator.generate_answer("Test", mock_context)
        # Retrieval-first mode returns the curated answer which has "Aspirin"
        assert "Aspirin" in answer

    def test_fallback_when_pipe_is_none(self):
        """If the pipeline fails to load, generate_answer should return a safe string."""
        from generation import AnswerGenerator
        with patch('generation.pipeline', side_effect=Exception("model not found")):
            gen = AnswerGenerator("bad-model-name")
        ans = gen.generate_answer("test", [])
        assert isinstance(ans, str)
        assert len(ans) > 0

    def test_pipeline_exception_handled(self, mock_generator):
        """RuntimeError inside the pipe should return an error message, not crash."""
        mock_generator.pipe.side_effect = RuntimeError("CUDA OOM")
        ans = mock_generator.generate_answer("test", [])
        assert isinstance(ans, str)
        assert "error" in ans.lower()

    def test_build_prompt_length_cap(self, mock_generator):
        """Prompt should never exceed 2000 chars (hard cap in _build_prompt)."""
        long_context = [{"long_answer": "X" * 10000}]
        prompt = mock_generator._build_prompt("query", long_context)
        assert len(prompt) <= 2000

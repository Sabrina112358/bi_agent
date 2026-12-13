import pytest


@pytest.fixture(autouse=True)
def _no_openai_key(monkeypatch):
    """Os testes usam o modo local, a menos que injetem um cliente LLM falso."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

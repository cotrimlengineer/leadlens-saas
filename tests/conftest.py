"""Shared test fixtures.

Two process-globals need isolation between tests:

- The rate limiter (app/ratelimit.py): without a reset, a test that posts to a
  limited route would eat the budget of the next test in the same run.

- The Gemini client (engine/llm.py): the app's lifespan configures it with
  whatever GEMINI_API_KEY is in the developer's real .env — tests must NEVER
  hit the network. Patching `_generate_text` to raise makes every LLM path
  exercise its fallback by default; tests that assert LLM behavior re-patch it
  with their own fake.
"""
import pytest

import engine.llm as llm
from app.ratelimit import limiter


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    limiter.reset()
    yield


@pytest.fixture(autouse=True)
def _no_llm_network(monkeypatch):
    def _blocked(*args, **kwargs):
        raise RuntimeError("chamada ao Gemini bloqueada nos testes")

    monkeypatch.setattr(llm, "_generate_text", _blocked)
    llm._cache.clear()  # um teste não pode herdar cache de outro
    yield

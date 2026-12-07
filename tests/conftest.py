import importlib
import json
import pkgutil
from pathlib import Path

import pydantic_ai.models
import pytest
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

import bench
from bench import config, llm

# Every bench module, imported here before any test patches config: a module first imported mid-test would
# build its paths from the patched DATA_DIR and keep them after the test, and a module left out would write
# to the real data/ folder.
MODULES = [importlib.import_module(f"bench.{m.name}") for m in pkgutil.iter_modules(bench.__path__) if m.name != "__main__"]
SETTINGS = config.Settings(llm_url="http://llm.invalid/v1", llm_key="test", llm_model="test-model", reasoning="none",
                           ollama_url="http://ollama.invalid/v1")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Every test gets its own data/ and pdfs/ folders, fixed settings (no .env), and no real model calls
    (FunctionModel still works)."""
    data, pdfs = tmp_path / "data", tmp_path / "pdfs"
    data.mkdir()
    pdfs.mkdir()
    real_data, real_pdfs = config.DATA_DIR, config.PDF_DIR  # before the loop patches config itself
    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", False)
    for module in MODULES:
        for attr, value in list(vars(module).items()):
            if isinstance(value, Path) and (value == real_data or real_data in value.parents):
                monkeypatch.setattr(module, attr, data / value.relative_to(real_data))
            elif isinstance(value, Path) and value == real_pdfs:
                monkeypatch.setattr(module, attr, pdfs)
        if hasattr(module, "settings"):
            monkeypatch.setattr(module, "settings", lambda: SETTINGS)
    return tmp_path


@pytest.fixture
def agents(monkeypatch):
    """agents(reply): every agent answers reply(instructions, prompt) as JSON, never from the cache. The prompt is the
    conversation's first, so an answer asked again after an unreadable one gets the same reply."""
    def use(reply):
        monkeypatch.setattr(llm, "USE_CACHE", False)
        monkeypatch.setattr(llm, "model", lambda: FunctionModel(lambda messages, info: ModelResponse(
            parts=[TextPart(json.dumps(reply(messages[-1].instructions, messages[0].parts[-1].content)))])))
    return use

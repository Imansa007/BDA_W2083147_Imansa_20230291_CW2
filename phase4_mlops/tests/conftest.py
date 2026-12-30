"""Make the coursework scripts importable from the tests, whatever folder they are in."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "__pycache__"}
for name in ("llm_inference.py", "content_safety_check.py"):
    hits = [p for p in ROOT.rglob(name) if not SKIP & set(p.relative_to(ROOT).parts)]
    if not hits:
        raise RuntimeError(f"{name} not found under {ROOT}")
    sys.path.insert(0, str(hits[0].parent))


@pytest.fixture(autouse=True)
def no_azure(monkeypatch):
    """CI must never call Azure: remove every credential before each test."""
    for var in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "CONTENT_SAFETY_KEY", "CONTENT_SAFETY_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def records():
    """Ten small constructed records with the native Kaggle field names."""
    return [{"ProductID": 6000 + i, "ProductCategory": "Smartphones", "ProductBrand": "Samsung",
             "ProductPrice": 1000.0 + 100 * i, "CustomerSatisfaction": 1 + i % 5,
             "PurchaseFrequency": 3, "PurchaseIntent": i % 2} for i in range(10)]


@pytest.fixture
def context(records):
    import llm_inference
    return llm_inference.build_context(records)

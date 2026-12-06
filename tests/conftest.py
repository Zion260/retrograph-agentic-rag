from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / ".pytest-tmp"
TEST_DB = TEST_DIR / "retrograph-test.db"

os.environ["DATABASE_PATH"] = str(TEST_DB)
os.environ["LLM_API_KEY"] = ""
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["MILVUS_URI"] = ""

from retrograph.config import get_settings  # noqa: E402

get_settings.cache_clear()

from retrograph.seed import seed_if_empty  # noqa: E402
from retrograph.services.chat import ChatService  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def prepared_database():
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR, ignore_errors=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    seed_if_empty(force=True)
    yield
    shutil.rmtree(TEST_DIR, ignore_errors=True)


@pytest.fixture(scope="session")
def service() -> ChatService:
    return ChatService()

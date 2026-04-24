from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = BASE_DIR / ".env"
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FIXTURES_DIR = DATA_DIR / "fixtures"
CHROMA_DIR = DATA_DIR / "chroma"
CHROMA_COLLECTION_NAME = "policy_chunks"
DEFAULT_POLICY_FILE_PATH = RAW_DATA_DIR / "policy.txt"
LEGACY_POLICY_FILE_PATH = BASE_DIR / "policy.txt"
POLICY_FILE_PATH = (
    DEFAULT_POLICY_FILE_PATH
    if DEFAULT_POLICY_FILE_PATH.exists()
    else LEGACY_POLICY_FILE_PATH
)

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


load_dotenv(dotenv_path=ENV_FILE_PATH)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

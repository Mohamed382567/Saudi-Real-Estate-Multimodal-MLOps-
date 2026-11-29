"""
Shared configuration loader and strictly isolated MongoDB accessor.

CRITICAL DATABASE ISOLATION RULE:
All MongoDB interactions MUST target ONLY `saudi_real_estate_db`.
Never list, read, query, or touch any other database on the cluster.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
REQUIRED_DB_NAME = "saudi_real_estate_db"


def load_env() -> None:
    """
    Load environment variables from the repository `.env`.
    Preserves non-empty shell variables while filling unset or blank variables from `.env`.
    """
    from dotenv import dotenv_values

    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
        for key, value in dotenv_values(env_path).items():
            if value is not None and not os.environ.get(key, "").strip():
                os.environ[key] = value
    else:
        load_dotenv(override=False)


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and parse `configs/config.yaml`."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_isolated_mongodb(cfg: dict[str, Any] | None = None, timeout_ms: int = 10000):
    """
    Create a MongoClient and return `(client, db)` strictly scoped to `saudi_real_estate_db`.

    Enforces `assert db.name == "saudi_real_estate_db"` and NEVER lists or inspects
    any other databases on the MongoDB Atlas cluster.
    """
    from pymongo import MongoClient

    load_env()
    config = cfg or load_config()
    configured_db = config.get("mongodb", {}).get("database_name", REQUIRED_DB_NAME)
    if configured_db != REQUIRED_DB_NAME:
        raise ValueError(
            f"CRITICAL ISOLATION VIOLATION: config database_name='{configured_db}' "
            f"does not match required '{REQUIRED_DB_NAME}'."
        )

    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise EnvironmentError("Missing required environment variable: MONGODB_URI")

    client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)
    db = client[REQUIRED_DB_NAME]
    assert db.name == "saudi_real_estate_db", (
        f"CRITICAL ISOLATION VIOLATION: Refusing to access database '{db.name}'."
    )
    return client, db

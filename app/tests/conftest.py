"""Shared fixtures for the desktop application tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent


def resolve_artifacts_dir() -> Path | None:
    env = os.environ.get("STEAM_RECOMMENDER_ARTIFACTS")
    if env:
        return Path(env)
    for name in ("games_app_table.pkl.gz", "games_app_table.parquet"):
        if (APP_DIR / name).exists():
            return APP_DIR
    return None


@pytest.fixture(scope="session")
def artifacts_dir() -> Path:
    path = resolve_artifacts_dir()
    if path is None:
        pytest.skip(
            "Model artifacts not found. Run notebook 3 or set STEAM_RECOMMENDER_ARTIFACTS "
            "to the folder with games_app_table and model files."
        )
    return path


@pytest.fixture(scope="session")
def core(artifacts_dir: Path):
    from desktop.core import RecommenderCore

    return RecommenderCore(artifacts_dir)

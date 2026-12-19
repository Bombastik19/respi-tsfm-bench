"""Phase 0 smoke tests verifying repository scaffolding and environment setup."""

import importlib
from pathlib import Path

import pytest

from src import PREDICTION_SCHEMA_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = [
    "pandas",
    "numpy",
    "pyarrow",
    "scipy",
    "statsmodels",
    "sklearn",
    "lightgbm",
    "statsforecast",
    "epiweeks",
    "epidatpy",
    "requests",
    "matplotlib",
    "seaborn",
    "pytest",
    "dotenv",
]

REQUIRED_DIRS = [
    "configs",
    "data/raw",
    "data/processed",
    "src/data",
    "src/eval",
    "src/models",
    "src/analysis",
    "notebooks",
    "results/predictions",
    "results/figures",
    "tests",
]


@pytest.mark.parametrize("package_name", REQUIRED_PACKAGES)
def test_required_package_imports(package_name: str) -> None:
    module = importlib.import_module(package_name)
    assert module is not None


@pytest.mark.parametrize("rel_dir", REQUIRED_DIRS)
def test_required_directories_exist(rel_dir: str) -> None:
    assert (REPO_ROOT / rel_dir).is_dir()


def test_gitignore_excludes_data_and_env() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in gitignore.splitlines() if line.strip() and not line.strip().startswith("#")}
    assert "data/" in lines
    assert ".env" in lines


def test_env_example_defines_required_keys() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "HF_TOKEN=" in env_example
    assert "DELPHI_EPIDATA_KEY=" in env_example


def test_prediction_schema_columns_exact() -> None:
    expected = [
        "model",
        "tier",
        "covariate_set",
        "region",
        "origin_date",
        "horizon",
        "q0.1",
        "q0.2",
        "q0.3",
        "q0.4",
        "q0.5",
        "q0.6",
        "q0.7",
        "q0.8",
        "q0.9",
        "y_true",
    ]
    assert PREDICTION_SCHEMA_COLUMNS == expected
    assert len(PREDICTION_SCHEMA_COLUMNS) == 16

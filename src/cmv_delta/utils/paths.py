"""Path utilities."""

from pathlib import Path

_ROOT = None


def project_root() -> Path:
    """Return the project root directory (cached)."""
    global _ROOT
    if _ROOT is None:
        _ROOT = Path(__file__).resolve().parents[3]
    return _ROOT


def data_dir() -> Path:
    return project_root() / "data"


def processed_dir() -> Path:
    return data_dir() / "processed"

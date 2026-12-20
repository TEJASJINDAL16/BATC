"""Baseline oversight-scoring interfaces for competing allocation strategies."""

from __future__ import annotations

from typing import Any


def oversight_score(*args: Any, **kwargs: Any) -> float:
    """Placeholder for a baseline review-scoring function.

    The exact formula and method comparison policy remain unresolved until the
    methodology audit identifies the appropriate benchmark definitions.
    """
    raise NotImplementedError(
        "Baseline oversight scoring is intentionally unimplemented in the scaffold. "
        "Choose the benchmark-specific scoring rule before evaluation."
    )


__all__ = ["oversight_score"]

"""Match-level walk-forward cross-validation (DESIGN.md S8).

Split by MATCH, never by row (rows within a match are autocorrelated). Walk
forward by order: earlier matches form the train fold, strictly later matches the
test fold. v1 has no fitted params, so this mainly enforces the evaluation
discipline and exposes per-fold instability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class Fold:
    train: list[str]
    test: list[str]


def walk_forward_folds(match_ids: Sequence[str], n_folds: int = 4) -> list[Fold]:
    """Expanding-window folds over chronologically ordered match ids."""
    ids = list(match_ids)
    n = len(ids)
    if n < n_folds + 1:
        # too few matches: single fold, all-but-last train / last test
        return [Fold(train=ids[:-1], test=ids[-1:])] if n >= 2 else []
    fold_size = n // (n_folds + 1)
    folds: list[Fold] = []
    for k in range(1, n_folds + 1):
        cut = fold_size * k
        folds.append(Fold(train=ids[:cut], test=ids[cut:cut + fold_size]))
    return folds

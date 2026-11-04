"""Data splitting strategies.

* :func:`stratified_split`: train / validation / test, stratified on
  ``(source, label)`` so every corpus is represented in every split.
  Duplicates were already removed upstream, so no copy of a test email can
  sit in the training set.
* :func:`leave_one_source_out`: hold out an *entire corpus*. This approximates
  the real deployment question: does the model generalise to mail it has never
  seen, from a different time, organisation and attacker population?
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import pandas as pd
from sklearn.model_selection import train_test_split

from phishguard.training.config import SplitConfig


def _strata(df: pd.DataFrame) -> pd.Series:
    return cast(pd.Series, df["source"].astype(str) + ":" + df["label"].astype(str))


def stratified_split(
    df: pd.DataFrame, config: SplitConfig, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into ``(train, val, test)``."""
    train_val, test = cast(
        list[pd.DataFrame],
        train_test_split(df, test_size=config.test_size, stratify=_strata(df), random_state=seed),
    )
    val_fraction = config.val_size / (1.0 - config.test_size)
    train, val = cast(
        list[pd.DataFrame],
        train_test_split(
            train_val, test_size=val_fraction, stratify=_strata(train_val), random_state=seed
        ),
    )
    return train, val, test


def leave_one_source_out(df: pd.DataFrame) -> Iterator[tuple[str, pd.Index, pd.Index]]:
    """Yield ``(held_out_source, train_index, test_index)`` for every corpus."""
    for source in sorted(df["source"].unique()):
        mask = df["source"] == source
        yield str(source), df.index[~mask], df.index[mask]

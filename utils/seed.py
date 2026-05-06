"""
utils/seed.py
==============
Reproducibility helpers — set seeds across all relevant libraries.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """
    Seed Python, NumPy for full reproducibility.

    Parameters
    ----------
    seed : int — master seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def make_rng(seed: int) -> np.random.Generator:
    """Return a fresh numpy Generator seeded from *seed*."""
    return np.random.default_rng(seed)

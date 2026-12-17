"""Cohort score calibration for speaker identification.

Raw cosine similarity drops across the board on far-field speech and echo
cancellation, while clean broadcast voices sit closer to the middle of the
embedding space and score higher against everyone. Comparing both the
enrolled voiceprint and the incoming clip against a fixed 256-speaker
reference cohort (Adaptive Symmetric Score Normalization) keeps the score on
the configured threshold scale while rescuing quiet household commands and
pushing studio impostors down.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

COHORT_FILE = Path(__file__).resolve().parent / "data" / "cohort.npz"


class CohortScorer:
    """Top-K Adaptive Symmetric Score Normalization mapped to the cosine scale."""

    def __init__(self, cohort: np.ndarray, top_k: int = 40, sigma_floor: float = 0.045) -> None:
        norms = np.linalg.norm(cohort.astype(np.float32), axis=1, keepdims=True)
        self.cohort = (cohort.astype(np.float32) / np.maximum(norms, 1e-9)).astype(np.float32)
        self.dim = int(self.cohort.shape[1]) if self.cohort.ndim == 2 else 0
        self.top_k = min(top_k, len(self.cohort))
        self.sigma_floor = sigma_floor

    def stats(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Top-K cohort mean and std for a 1D embedding or 2D voiceprint matrix."""
        if rows.size == 0:
            return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)
        single = rows.ndim == 1
        x = rows[None, :] if single else rows
        if x.shape[1] != self.dim or self.top_k == 0:
            z = np.zeros(len(x), dtype=np.float32)
            o = np.ones(len(x), dtype=np.float32)
            return (z[0], o[0]) if single else (z, o)
        sims = x @ self.cohort.T
        part = np.partition(sims, -self.top_k, axis=1)[:, -self.top_k:]
        mu = np.mean(part, axis=1).astype(np.float32)
        sd = np.maximum(np.std(part, axis=1), self.sigma_floor).astype(np.float32)
        if single:
            return mu[0], sd[0]
        return mu, sd

    def calibrate(
        self,
        rows: np.ndarray,
        row_mu: np.ndarray,
        row_sd: np.ndarray,
        emb: np.ndarray,
        threshold: float,
        *,
        z_at_threshold: float = 3.5,
        slope: float = 0.065,
        blend: float = 0.65,
        floor_drop: float = 0.09,
        max_boost: float = 0.08,
        min_household_gap: float = 0.06,
        allow_boost: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (calibrated_scores, raw_scores) for ``rows @ emb``."""
        raw = (rows @ emb).astype(np.float32)
        if (rows.size == 0 or rows.ndim != 2 or emb.ndim != 1
                or rows.shape[1] != self.dim or emb.shape[0] != self.dim
                or len(row_mu) != len(rows)):
            return raw, raw
        u_mu, u_sd = self.stats(emb)
        z = 0.5 * ((raw - row_mu) / row_sd + (raw - float(u_mu)) / float(u_sd))
        mapped = threshold + slope * (z - z_at_threshold)
        blended = (1.0 - blend) * raw + blend * mapped
        cap = max_boost if allow_boost else 0.0
        eff = np.minimum(blended, raw + cap)
        raw_floor = max(0.32, threshold - floor_drop)
        eff = np.where(raw < raw_floor, np.minimum(eff, raw), eff)
        if len(raw) >= 2:
            order = np.argsort(raw)[::-1]
            if float(raw[order[0]] - raw[order[1]]) < min_household_gap:
                eff = np.minimum(eff, raw)
            else:
                for idx in order[1:]:
                    eff[idx] = min(float(eff[idx]), float(raw[idx]))
        return eff.astype(np.float32), raw


@lru_cache(maxsize=4)
def cohort_for(model_key: str) -> CohortScorer | None:
    """Load and cache the reference cohort for ``model_key`` when bundled."""
    if not COHORT_FILE.is_file():
        return None
    with np.load(COHORT_FILE) as data:
        if model_key not in data:
            return None
        return CohortScorer(data[model_key])

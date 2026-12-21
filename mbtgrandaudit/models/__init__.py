"""Model registry and ensemble."""
from __future__ import annotations

import json

import numpy as np

from ..config import WEIGHTS_FILE
from .base import MatchContext, Model
from .form import FormModel, H2HModel
from .ratings import Elo, PiRating
from .strength import BivariatePoisson, DixonColes, NegativeBinomial, StrengthModel, XGPoisson


def build_models(settings) -> list[Model]:
    return [
        DixonColes(settings.xi),
        StrengthModel(settings.xi),
        BivariatePoisson(settings.xi),
        NegativeBinomial(settings.xi),
        XGPoisson(settings.xi),
        Elo(settings.xi),
        PiRating(settings.xi),
        FormModel(settings.form_matches),
        H2HModel(),
    ]


def load_weights(settings, league_key: str | None = None, default: dict | None = None) -> dict:
    """Backtest-tuned weights (per league if available), else the defaults.

    ``default``: the fallback for a different model set (the cup predictor); the file's
    shared "default" entry is skipped then, since it names the league models."""
    if WEIGHTS_FILE.exists():
        try:
            saved = json.loads(WEIGHTS_FILE.read_text())
            w = saved.get(league_key) if league_key else None
            if default is None:
                w = w or saved.get("default")
            if w:
                return _with_market(w, settings) if default is None else dict(w)
        except json.JSONDecodeError:
            pass
    return dict(settings.default_weights if default is None else default)


def _with_market(w: dict, settings) -> dict:
    """Weights tuned before the market view existed: give it its default share."""
    if "market_view" in w or "market_view" not in settings.default_weights:
        return dict(w)
    d = settings.default_weights
    share = d["market_view"] / sum(d.values())
    total = sum(w.values())
    out = {k: v / total * (1 - share) for k, v in w.items()}
    out["market_view"] = share
    return out


def ensemble(matrices: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    avail = {k: m for k, m in matrices.items() if m is not None and weights.get(k, 0) > 0}
    if not avail:
        raise ValueError("no model produced a prediction")
    total = sum(weights[k] for k in avail)
    out = sum(weights[k] / total * (m / m.sum()) for k, m in avail.items())
    return out / out.sum()


def boost_high_draws(matrix: np.ndarray, factor: float) -> np.ndarray:
    """Scale the 2-2, 3-3, ... cells by ``factor`` and renormalise.

    The blend of the statistical models and the market view gives high-scoring draws too
    little weight (Settings.high_draw_boost explains the fit). Every other scoreline keeps
    its share relative to the rest."""
    if factor == 1.0:
        return matrix
    m = np.array(matrix, dtype=float)
    n = min(m.shape)
    idx = np.arange(2, n)
    m[idx, idx] *= factor
    return m / m.sum()


__all__ = ["MatchContext", "Model", "boost_high_draws", "build_models", "ensemble", "load_weights"]

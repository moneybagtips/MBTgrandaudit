"""Turn a scoreline probability matrix into betting-market probabilities."""
from __future__ import annotations

import numpy as np


def normalise(m: np.ndarray) -> np.ndarray:
    m = np.clip(np.nan_to_num(m, nan=0.0), 0, None)
    s = m.sum()
    return m / s if s > 0 else m


AH_LINES = tuple(x / 2 for x in range(-6, 7))   # -3.0 .. +3.0 in half-goal steps


def ah_key(side: str, line: float, push: bool = False) -> str:
    """'ah_home_-1.5' = home side with a -1.5 handicap; 'ah_away_+1' = away side with +1.
    The _push key is the chance a whole-goal line lands exactly (stake refunded)."""
    line = float(line) + 0.0   # -0.0 -> 0.0, so the level line is always "+0"
    return f"ah_{side}_{line:+g}" + ("_push" if push else "")


def markets(m: np.ndarray, ou_lines=(0.5, 1.5, 2.5, 3.5, 4.5), ah_lines=AH_LINES) -> dict:
    """m[i, j] = P(home scores i, away scores j).

    Asian handicaps: ``ah_<side>_<line>`` is the chance the side wins with that handicap
    added to its score. Whole-goal lines can also land level (a push, stake refunded):
    ``ah_<side>_<line>_push`` holds that chance, so win + push + lose = 1."""
    m = normalise(m)
    n = m.shape[0]
    i, j = np.indices(m.shape)
    total = i + j
    out = {
        "home": float(m[i > j].sum()),
        "draw": float(m[i == j].sum()),
        "away": float(m[i < j].sum()),
        "btts_yes": float(m[1:, 1:].sum()),
        "gg2_yes": float(m[2:, 2:].sum()),
        "xg_home": float((m.sum(axis=1) * np.arange(n)).sum()),
        "xg_away": float((m.sum(axis=0) * np.arange(n)).sum()),
    }
    out["btts_no"] = 1 - out["btts_yes"]
    out["gg2_no"] = 1 - out["gg2_yes"]
    for line in ou_lines:
        over = float(m[total > line].sum())
        out[f"over_{line}"] = over
        out[f"under_{line}"] = 1 - over
    diff = i - j   # home margin
    for line in ah_lines:
        out[ah_key("home", line)] = float(m[diff + line > 0].sum())
        out[ah_key("away", line)] = float(m[-diff + line > 0].sum())
        if float(line).is_integer():
            out[ah_key("home", line, True)] = float(m[diff + line == 0].sum())
            out[ah_key("away", line, True)] = float(m[-diff + line == 0].sum())
    flat = np.argsort(m, axis=None)[::-1][:5]
    out["top_scores"] = [(int(a), int(b), float(m[a, b])) for a, b in zip(*np.unravel_index(flat, m.shape))]
    return out


def ah_push(probs: dict, key: str) -> float:
    """Push chance for an Asian handicap key (0 for half-goal lines and other markets)."""
    return probs.get(key + "_push", 0.0) if key.startswith("ah_") else 0.0


def edge(probs: dict, key: str, odds: float) -> float:
    """Expected profit per unit staked: p * odds - 1, plus the refunded stake on a push."""
    return probs[key] * odds + ah_push(probs, key) - 1


def fair_odds(p: float) -> float:
    return 1 / p if p > 1e-9 else float("inf")


def demargin(odds: list[float]) -> list[float]:
    """Remove the bookmaker margin with the power method: p_i = (1/o_i)^k, k chosen so
    the probabilities sum to 1. Unlike proportional scaling, it takes more margin off
    long shots, where bookmakers load it (favourite-long-shot bias); on the backfill it
    cut long-shot over-estimation from 13.8% to 12.7% (actual 12.1%)."""
    inv = np.array([1 / o for o in odds], dtype=float)
    if inv.sum() <= 1.0:            # no margin (or an arbitrage): nothing to remove
        return [float(x) for x in inv / inv.sum()]
    lo, hi = 1.0, 3.0
    for _ in range(60):             # bisection: sum(inv**k) falls as k rises
        k = (lo + hi) / 2
        lo, hi = (k, hi) if (inv ** k).sum() > 1 else (lo, k)
    p = inv ** ((lo + hi) / 2)
    return [float(x) for x in p / p.sum()]


def implied_from_odds(odds: dict) -> dict:
    """De-margined (power method) probabilities from decimal bookmaker odds."""
    out = {}
    if all(odds.get(k) for k in "HDA"):
        ph, pd_, pa = demargin([odds["H"], odds["D"], odds["A"]])
        out.update({"home": ph, "draw": pd_, "away": pa})
    if odds.get("over") and odds.get("under") and odds.get("line") is not None:
        po, pu = demargin([odds["over"], odds["under"]])
        out[f"over_{odds['line']}"] = po
        out[f"under_{odds['line']}"] = pu
    return out

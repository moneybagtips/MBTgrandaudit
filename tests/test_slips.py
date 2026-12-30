"""Flexibet slip maths, the builders and settlement (no database needed)."""
import math
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from mbtgrandaudit import slips as sl


def test_esp_matches_brute_force():
    v = [0.5, 1.2, 3.0, 0.1, 2.2]
    e = sl.esp(v, 3)
    for k in range(4):
        assert e[k] == pytest.approx(sum(math.prod(c) for c in combinations(v, k)))


def test_loss_dist_is_binomial_for_equal_legs():
    d = sl.loss_dist([0.8] * 10)
    assert d.sum() == pytest.approx(1)
    for m in range(11):
        assert d[m] == pytest.approx(math.comb(10, m) * 0.2 ** m * 0.8 ** (10 - m))


def test_cut_odds_steps_match_real_slip_ratios():
    # a real 50-leg SportyBet slip: full 62,491,510.82; 1 cut 7,567,522.56; 2 cuts 495,218.91.
    # The rule's step ratio from 1 to 2 cuts is sum(e0..e2)/sum(e0..e1), independent of c.
    o = [3.97, 1.09, 4.21, 1.08, 1.12, 1.11, 1.14, 1.13, 1.12, 1.04] + [1.12] * 30 + [3.5] * 10
    r = sl.cut_odds(o, 1) / sl.cut_odds(o, 2)
    assert 5 < r < 50                       # same order as the real 15.3
    assert sl.cut_odds(o, 0) > sl.cut_odds(o, 1) > sl.cut_odds(o, 2) > sl.cut_odds(o, 3)


def test_multiplier_interpolates():
    assert sl.multiplier(30) == pytest.approx(2.0)
    assert sl.multiplier(50) == pytest.approx(4.3)
    assert 2.0 < sl.multiplier(40) < 4.3


def _pool(n=150, seed=1):
    rng = np.random.default_rng(seed)
    py = rng.uniform(0.10, 0.31, n)
    margin = 1.06
    return pd.DataFrame(dict(
        event_id=[f"e{i}" for i in range(n)], league=["L"] * n,
        kickoff=[f"2026-11-21 {12 + i % 9}:00" for i in range(n)], match=[f"H{i} v A{i}" for i in range(n)],
        py=py, pn=1 - py, oy=np.round(1 / (py * margin), 2), on=np.round(1 / ((1 - py) * margin), 2)))


def test_aggressive_slips_reach_the_max_payout():
    df = _pool()
    slips = sl.aggressive(df, n_slips=3, tries=800)
    assert slips
    for s in slips:
        assert len(s.legs) == 50 and sum(l.pick == "Yes" for l in s.legs) == 11 and s.cuts == 2
        assert s.est_cut_odds * 10 >= sl.MAX_PAYOUT
        assert len({l.event_id for l in s.legs}) == 50


def test_middle_slips_hit_their_floor_and_use_fewer_yes_legs():
    df = _pool()
    slips = sl.middle(df, n_slips=3, tries=800)
    assert slips
    for s in slips:
        y = sum(l.pick == "Yes" for l in s.legs)
        assert 7 <= y <= 9 and s.cuts in (1, 2)
        assert s.est_cut_odds >= 15000
    # the No legs are the most confident ones
    no = {l.event_id for l in slips[0].legs if l.pick == "No"}
    yes = {l.event_id for l in slips[0].legs if l.pick == "Yes"}
    best_no = [i for i in df.sort_values("pn", ascending=False)["event_id"] if i not in yes][: len(no)]
    assert no == set(best_no)


def test_too_small_a_pool_builds_nothing():
    assert sl.aggressive(_pool(20), tries=50) == []
    assert sl.middle(_pool(20), tries=50) == []


def test_leg_result():
    assert sl.leg_result("Yes", 2, 2) == "won"
    assert sl.leg_result("Yes", 2, 1) == "lost"
    assert sl.leg_result("No", 3, 1) == "won"
    assert sl.leg_result("No", 2, 3) == "lost"
    assert sl.leg_result("No", None, None) == "open"


def test_settle_counts_cuts(tmp_path):
    legs = [sl.Leg(f"e{i}", "L", "2026-11-21 15:00", f"H{i} v A{i}", "No", 0.85, 1.12) for i in range(10)]
    legs[0].pick, legs[0].odds = "Yes", 4.0
    s = sl.Slip("middle", "Middle slip 1", 1, legs)
    from datetime import datetime, timezone
    sl.save([s], tmp_path / "s.json", 10, datetime(2026, 11, 20, tzinfo=timezone.utc))
    [s2], stake = sl.load(tmp_path / "s.json")
    res = {f"e{i}": (1, 0) for i in range(10)}            # Yes leg loses, every No wins
    md, done = sl.settle([s2], res, stake)
    assert done and "WON with 1 lost" in md
    res["e1"] = (2, 2)                                     # a second loss: over the 1 cut
    md, _ = sl.settle([s2], res, stake)
    assert "| Lost |" in md
    md, done = sl.settle([s2], {"e0": (2, 2)}, stake)      # others still to play
    assert not done and "Still alive" in md


def test_entered_odds_stay_out_of_the_model_by_default(monkeypatch):
    from mbtgrandaudit.config import Settings
    monkeypatch.delenv("MBT_ENTERED_ODDS_IN_MODEL", raising=False)
    assert Settings().entered_odds_in_model is False
    monkeypatch.setenv("MBT_ENTERED_ODDS_IN_MODEL", "1")
    assert Settings().entered_odds_in_model is True


# ---------------------------------------------------------------- BTTS / Draw swap

def _swap_pool():
    df = _pool(40)
    df["p_btts_yes"], df["o_btts_yes"] = 0.55, 1.95          # value 1.07
    df["p_btts_no"], df["o_btts_no"] = 0.45, 1.85            # value 0.83
    df["p_draw"], df["o_draw"] = 0.27, 4.50                  # value 1.22: draws skip the value test
    df["p_over_2.5"], df["o_over_2.5"] = 0.52, 1.90          # value 0.99
    return df


def test_swap_picks_best_value_above_the_floor():
    out = sl.swap_no_legs(_swap_pool(), floor=0.30)
    # GG2+ No is priced at its fair odds less the margin (value ~0.94): BTTS Yes wins
    assert set(out["no_pick"]) == {"BTTS Yes"}
    assert (out["pn"] == 0.55).all() and (out["on"] == 1.95).all()
    out = sl.swap_no_legs(_swap_pool(), floor=0.25)     # the draw's value never decides the swap
    assert "Draw" not in set(out["no_pick"])


def test_swap_can_pick_over_25():
    df = _swap_pool()
    df["o_over_2.5"] = 2.30                                  # value 1.20, beats BTTS Yes
    out = sl.swap_no_legs(df, floor=0.30)
    assert set(out["no_pick"]) == {"Over 2.5"}


def test_swap_keeps_gg2_no_when_it_is_the_best_value():
    df = _swap_pool()
    df["on"] = 2.0                                           # GG2+ No value >= 1.38
    out = sl.swap_no_legs(df, floor=0.30, draws=0)
    assert set(out["no_pick"]) == {"No"}


def test_swap_needs_a_clear_gain_over_gg2_no():
    df = _swap_pool()
    df["on"] = np.round(1.04 / df["pn"], 4)                  # GG2+ No value 1.04; BTTS Yes 1.07 is +3%
    assert set(sl.swap_no_legs(df, floor=0.30, draws=0)["no_pick"]) == {"No"}
    assert set(sl.swap_no_legs(df, floor=0.30, min_gain=0.02)["no_pick"]) == {"BTTS Yes"}


def test_no_legs_list_the_other_options_on_the_slip_page():
    out = sl.swap_no_legs(_swap_pool(), floor=0.30)
    assert out.loc[0, "no_options"].startswith("GG2+ No ")
    assert "BTTS No 45% @ 1.85" in out.loc[0, "no_options"] and "BTTS Yes" not in out.loc[0, "no_options"]
    slips = sl.middle(out, n_slips=1, tries=300, min_cut=100.0)
    md = sl.to_markdown(slips, 10, pd.Timestamp("2026-12-21"), "t")
    assert "Other options" in md and "GG2+ No " in md


def test_swap_lets_unpriced_gg2_games_fill_the_no_side_only():
    df = _swap_pool()
    df.loc[:9, ["oy", "on"]] = np.nan
    out = sl.swap_no_legs(df, floor=0.30)
    assert len(out) == 40
    slips = sl.middle(out, n_slips=2, tries=300, min_cut=100.0)
    assert slips
    unpriced = set(df.loc[:9, "event_id"])
    for s in slips:
        assert not any(l.pick == "Yes" and l.event_id in unpriced for l in s.legs)
        assert all(l.pick in ("Yes", "BTTS Yes") for l in s.legs)   # BTTS Yes is the best value here


@pytest.mark.parametrize("pick,score,res", [
    ("Draw", (1, 1), "won"), ("Draw", (2, 1), "lost"),
    ("BTTS Yes", (1, 1), "won"), ("BTTS Yes", (2, 0), "lost"),
    ("BTTS No", (0, 0), "won"), ("BTTS No", (3, 1), "lost"),
    ("Over 2.5", (2, 1), "won"), ("Over 2.5", (1, 1), "lost"),
    ("Yes", (2, 2), "won"), ("No", (2, 2), "lost"), ("No", (1, 1), "won"),
])
def test_leg_result_handles_every_pick(pick, score, res):
    assert sl.leg_result(pick, *score) == res
def test_value_slips_are_short_straight_accas_of_the_best_edges():
    df = _pool()
    df.loc[0, ["py", "oy"]] = [0.30, 4.0]  # a Yes edge of 1.2 must lead the value legs
    slips = sl.value(df)
    assert len(slips) == 10
    assert all(len(s.legs) == 4 and s.cuts == 0 and s.tier == "value" for s in slips)
    ids = [l.event_id for s in slips for l in s.legs]
    assert len(set(ids)) == 40
    lead = [l for l in slips[0].legs if l.event_id == "e0"]
    assert lead and lead[0].pick == "Yes"
    assert slips[0].est_cut_odds == slips[0].full_odds
    assert sl.value(_pool(20)) == []


def test_calm_slips_sit_between_middle_and_value():
    slips = sl.calm(_pool(), n_slips=3, min_cut=500, tries=600)
    assert slips
    for s in slips:
        assert len(s.legs) == 22 and sum(l.pick == "Yes" for l in s.legs) == 7 and s.cuts == 1
        assert s.est_cut_odds >= 500


def _draw_pool():
    df = _pool(12)
    df["kickoff"] = ["2026-12-29 19:45"] * 6 + ["2026-12-30 19:45"] * 6
    df["on"] = 2.0                                           # GG2+ No beats every other option
    df["p_draw"] = [0.29, 0.27, 0.26, 0.25, 0.28, 0.20, 0.31, 0.30, 0.24, 0.22, 0.21, 0.26]
    df["o_draw"] = 3.40
    return df


def test_draws_swap_the_strongest_gg2_no_games_each_day():
    out = sl.swap_no_legs(_draw_pool(), draws=2)
    drawn = set(out.loc[out["no_pick"] == "Draw", "event_id"])
    assert drawn == {"e0", "e4", "e6", "e7"}                 # top 2 by draw chance on each day
    row = out.set_index("event_id").loc["e0"]
    assert row["pn"] == 0.29 and row["on"] == 3.40 and row["no_options"].startswith("GG2+ No ")


def test_draws_need_the_draw_floor_and_can_be_turned_off():
    out = sl.swap_no_legs(_draw_pool(), draws=5, draw_floor=0.28)
    assert set(out.loc[out["no_pick"] == "Draw", "event_id"]) == {"e0", "e4", "e6", "e7"}
    assert set(sl.swap_no_legs(_draw_pool(), draws=0)["no_pick"]) == {"No"}


def test_draws_only_replace_gg2_no_legs():
    df = _draw_pool()
    df["p_btts_yes"], df["o_btts_yes"] = 0.60, 4.0           # value 2.4: beats GG2+ No everywhere
    out = sl.swap_no_legs(df, draws=3)
    assert set(out["no_pick"]) == {"BTTS Yes"}

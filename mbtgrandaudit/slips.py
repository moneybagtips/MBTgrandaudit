"""GG/NG 2+ Flexibet accumulator slips: build them from logged predictions and entered odds,
and settle them against final scores.

Flexibet (SportyBet) pays a reduced price when k or fewer legs lose. Calibrated on real
slips, the price at "k cuts" is close to

    odds_k = c(n) * F / sum_{j<=k} e_j(o_i - 1)

where F is the full accumulator price, e_j the j-th elementary symmetric polynomial of the
legs' (odds - 1) and c(n) a multiplier that grows with the number of legs n (about 1.4 at
20 legs, 2 at 30, 4.3 at 50). The step ratios between cut levels match real slips to ~5%;
c itself is only an estimate, so the slip pages say what the cut price should roughly show.

Two tiers are built:

* aggressive: 50 legs, 11 GG2+ Yes and 39 GG2+ No, 2 cuts, aimed at the max payout;
* middle: 7-9 Yes legs, 1-2 cuts, the cut price aimed at 15,000+, chosen to maximise
  chance x capped payout. The No legs are the model's most confident GG2+ No picks.

A slip's chance of paying is the Poisson-binomial probability of k or fewer losing legs
under the model's probabilities.

By default (``swap_no_legs``; ``slips build --no-swap`` turns it off) a No-side game can carry
BTTS Yes, BTTS No or Over 2.5 instead of GG2+ No, when that option's value (model chance x price)
beats GG2+ No's by at least ``min_gain`` (5%) and the model gives it at least ``floor`` (30%).
Draws are chosen differently: on each kick-off day the ``draws`` (3) GG2+ No games with the
highest model draw chance, if at least ``draw_floor`` (26%), carry Draw instead. On 1,582 settled
live games with a draw price, draws the model rated 26%+ ended level 30.6% of the time, and the
day's three strongest 31.7%, while the value test picked draws that landed only 13-22%.
Games with no GG2+ price take their best option, so books without the GG2+ market can
still fill the No side. Each No leg lists the other priced options beside it on the slip page.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# (legs, multiplier) points measured on real SportyBet slips
C_POINTS = [(20, 1.4), (30, 2.0), (50, 4.3)]
MAX_PAYOUT = 1_500_000.0     # GHS, SportyBet
MAX_CUTS = 3                 # what Flexibet allowed on a 50-leg slip


def multiplier(n: int) -> float:
    xs, ys = zip(*C_POINTS)
    return float(np.interp(n, xs, ys))


def esp(values, k: int) -> np.ndarray:
    """Elementary symmetric polynomials e_0..e_k of the values."""
    e = np.zeros(k + 1)
    e[0] = 1.0
    for v in values:
        for j in range(k, 0, -1):
            e[j] += e[j - 1] * v
    return e


def cut_odds(odds, k: int, n: int | None = None) -> float:
    """Estimated Flexibet price when up to k legs may lose (k=0 is the full price)."""
    o = np.asarray(odds, float)
    full = float(np.prod(o))
    if k == 0:
        return full
    return multiplier(n or len(o)) * full / float(esp(o - 1, k).sum())


def loss_dist(probs) -> np.ndarray:
    """P(exactly m legs lose) for m = 0..n, legs independent with these win probabilities."""
    d = np.zeros(len(probs) + 1)
    d[0] = 1.0
    for p in probs:
        nd = d * p
        nd[1:] += d[:-1] * (1 - p)
        d = nd
    return d


@dataclass
class Leg:
    event_id: str
    league: str
    kickoff: str
    match: str
    pick: str          # 'Yes' or 'No' (GG2+), or 'BTTS Yes', 'BTTS No', 'Draw', 'Over 2.5'
    prob: float        # model probability the pick wins
    odds: float
    options: str = ""  # the game's other priced options, shown beside a No-side leg


@dataclass
class Slip:
    tier: str
    name: str
    cuts: int
    legs: list[Leg] = field(default_factory=list)

    @property
    def full_odds(self) -> float:
        return float(np.prod([l.odds for l in self.legs]))

    @property
    def est_cut_odds(self) -> float:
        return cut_odds([l.odds for l in self.legs], self.cuts)

    @property
    def chance(self) -> float:
        return float(loss_dist([l.prob for l in self.legs])[: self.cuts + 1].sum())


# ---------------------------------------------------------------- the pool

# the alternatives to a GG2+ No leg: (market key in the log, pick label on the slip)
ALTERNATIVES = [("btts_yes", "BTTS Yes"), ("btts_no", "BTTS No"), ("draw", "Draw"), ("over_2.5", "Over 2.5")]
POOL_COLS = ["event_id", "league", "kickoff", "match", "py", "pn", "oy", "on"]


def pool(store, start: datetime, end: datetime, now: datetime, alternatives: bool = False) -> pd.DataFrame:
    """One row per logged fixture kicking off in [start, end] after now that has a live
    prediction and entered GG2+ odds on both sides: event_id, league, kickoff, match,
    py, pn (model GG2+ Yes / No), oy, on (latest entered prices).

    alternatives: also add p_<market> / o_<market> for BTTS Yes, BTTS No, Draw and Over 2.5 (NaN when
    unpriced), and keep games without GG2+ prices if one of those is priced (their oy / on
    are NaN, so they can only fill the No side once swap_no_legs has run)."""
    ev = store.upcoming(max(start, now), end)
    if ev.empty:
        return pd.DataFrame(columns=POOL_COLS)
    keys = ["gg2_yes", "gg2_no"] + ([k for k, _ in ALTERNATIVES] if alternatives else [])
    mo = store.market_odds_for(ev["event_id"])
    mo = mo[mo["market"].isin(keys)].sort_values("captured_at")
    last = mo.groupby(["event_id", "market"])["odds"].last().unstack() if not mo.empty else pd.DataFrame()
    last = last.reindex(columns=keys)
    rows = []
    for r in ev.drop_duplicates("event_id").itertuples():
        eid = str(r.event_id)
        if eid not in last.index:
            continue
        price = last.loc[eid]
        has_gg2 = price[["gg2_yes", "gg2_no"]].notna().all()
        if not has_gg2 and not (alternatives and price.drop(["gg2_yes", "gg2_no"]).notna().any()):
            continue
        pred = store.latest_prediction(eid)
        if pred is None:
            continue
        mk = json.loads(pred["markets"])
        if "gg2_yes" not in mk:
            continue
        row = dict(event_id=eid, league=r.league, kickoff=str(r.kickoff)[:16],
                   match=f"{pred['home']} v {pred['away']}", py=float(mk["gg2_yes"]),
                   pn=float(mk.get("gg2_no", 1 - mk["gg2_yes"])),
                   oy=float(price["gg2_yes"]) if has_gg2 else np.nan,
                   on=float(price["gg2_no"]) if has_gg2 else np.nan)
        if alternatives:
            for k, _ in ALTERNATIVES:
                row[f"p_{k}"] = float(mk[k]) if k in mk else np.nan
                row[f"o_{k}"] = float(price[k]) if pd.notna(price[k]) else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else POOL_COLS)


def _label(pick: str) -> str:
    return f"GG2+ {pick}" if pick in ("Yes", "No") else pick


def swap_no_legs(df: pd.DataFrame, floor: float = 0.30, min_gain: float = 0.05,
                 draws: int = 3, draw_floor: float = 0.26) -> pd.DataFrame:
    """Choose each game's No-side leg among GG2+ No, BTTS Yes, BTTS No, Draw and Over 2.5.

    GG2+ No stays unless BTTS Yes, BTTS No or Over 2.5, with a model chance of at least ``floor``,
    has a value (model chance x price) at least ``min_gain`` higher; without a GG2+ No price the
    best-value option is taken. Then, on each kick-off day, the ``draws`` games still on GG2+ No
    with the highest model draw chance (at least ``draw_floor``, and a draw price) switch to Draw.
    Draws skip the value test: on settled games it picked draws that rarely landed, while the
    model's draw chance alone ranks them well. Sets no_pick, no_options (the other priced
    options, for the slip page) and replaces pn / on with the chosen option's chance and price.
    Games with no usable option are dropped unless they can still be a Yes leg."""
    out = df.copy()
    rows = out.to_dict("records")   # not itertuples: it renames columns like p_over_2.5
    chosen, priced_all = [], []
    for d in rows:
        gg2 = ("No", d["pn"], d["on"])
        alts = [(label, d.get(f"p_{k}", np.nan), d.get(f"o_{k}", np.nan)) for k, label in ALTERNATIVES]
        priced = [o for o in [gg2] + alts if pd.notna(o[1]) and pd.notna(o[2])]
        ok = [o for o in alts if o in priced and o[0] != "Draw" and o[1] >= floor]
        if gg2 not in priced:   # no GG2+ price: any priced option, the draw included
            ok += [o for o in alts if o in priced and o[0] == "Draw" and o[1] >= floor]
        best = max(ok, key=lambda o: o[1] * o[2]) if ok else None
        if gg2 in priced and (best is None or best[1] * best[2] < gg2[1] * gg2[2] * (1 + min_gain)):
            best = gg2
        chosen.append(best or ("No", np.nan, np.nan))
        priced_all.append(priced)
    if draws > 0:
        cand = {}
        for n, (d, best, priced) in enumerate(zip(rows, chosen, priced_all)):
            dr = next((o for o in priced if o[0] == "Draw"), None)
            if best[0] == "No" and pd.notna(best[2]) and dr is not None and dr[1] >= draw_floor:
                cand.setdefault(str(d.get("kickoff", ""))[:10], []).append((dr[1], n, dr))
        for day in cand.values():
            for _, n, dr in sorted(day, key=lambda t: -t[0])[:draws]:
                chosen[n] = dr
    out["no_pick"] = [b[0] for b in chosen]
    out["pn"] = [b[1] for b in chosen]
    out["on"] = [b[2] for b in chosen]
    out["no_options"] = [" · ".join(f"{_label(o[0])} {o[1]:.0%} @ {o[2]:.2f}" for o in pr if o[0] != b[0])
                         for b, pr in zip(chosen, priced_all)]
    return out[out["on"].notna() | out["oy"].notna()].reset_index(drop=True)


def _legs(df: pd.DataFrame, yes_ids, no_ids) -> list[Leg]:
    by = df.set_index("event_id")
    no_pick = by["no_pick"] if "no_pick" in by else pd.Series("No", index=by.index)
    no_opts = by["no_options"] if "no_options" in by else pd.Series("", index=by.index)
    out = [Leg(i, by.at[i, "league"], by.at[i, "kickoff"], by.at[i, "match"], "Yes",
               by.at[i, "py"], by.at[i, "oy"]) for i in yes_ids]
    out += [Leg(i, by.at[i, "league"], by.at[i, "kickoff"], by.at[i, "match"], no_pick[i],
                by.at[i, "pn"], by.at[i, "on"], no_opts[i]) for i in no_ids]
    return sorted(out, key=lambda l: (l.league, l.kickoff, l.match))


# ---------------------------------------------------------------- builders

class _Scorer:
    """Scores a choice of Yes legs: the rest of the slip is the most confident No picks."""

    def __init__(self, df, n_legs, cuts, stake, min_cut, objective):
        self.df, self.n, self.k = df, n_legs, cuts
        self.stake, self.min_cut, self.objective = stake, min_cut, objective
        d = df.set_index("event_id")
        self.py, self.pn, self.oy, self.on = (d[c].to_dict() for c in ("py", "pn", "oy", "on"))
        self.no_order = df[df["on"].notna()].sort_values("pn", ascending=False)["event_id"].tolist()
        self.cache = {}

    def __call__(self, yes_ids):
        key = tuple(sorted(yes_ids))
        if key in self.cache:
            return self.cache[key]
        ys = set(key)
        no_ids = [i for i in self.no_order if i not in ys][: self.n - len(key)]
        out = None
        if len(key) + len(no_ids) >= self.n:
            odds = [self.oy[i] for i in key] + [self.on[i] for i in no_ids]
            od = cut_odds(odds, self.k)
            if od >= self.min_cut:
                p = float(loss_dist([self.py[i] for i in key] + [self.pn[i] for i in no_ids])[: self.k + 1].sum())
                val = p if self.objective == "chance" else p * min(od * self.stake, MAX_PAYOUT)
                out = (val, key, tuple(no_ids))
        self.cache[key] = out
        return out


def _score(df, yes_ids, n_legs, cuts, stake, min_cut, objective):
    s = _Scorer(df, n_legs, cuts, stake, min_cut, objective)(yes_ids)
    return s and (s[0], _legs(df, s[1], s[2]))


def _diverse(df, n_slips, n_legs, n_yes, cuts, stake, min_cut, objective, yes_pool, seed, tries):
    rng = random.Random(seed)
    cands = df[df["oy"].notna()].sort_values("py", ascending=False)["event_id"].tolist()[:yes_pool]
    if len(cands) < n_yes:
        return []
    score = _Scorer(df, n_legs, cuts, stake, min_cut, objective)
    for _ in range(tries):
        score(rng.sample(cands, n_yes))
    found = lambda: sorted((v for v in score.cache.values() if v), key=lambda v: -v[0])
    for v, ys, _ in found()[:30]:          # hill-climb the best few
        cur, cur_v, improved = set(ys), v, True
        while improved:
            improved = False
            for a in list(cur):
                for b in cands:
                    if b in cur:
                        continue
                    s = score(cur - {a} | {b})
                    if s and s[0] > cur_v:
                        cur, cur_v, improved = set(s[1]), s[0], True
                        break
                if improved:
                    break
    chosen = []
    for v, ys, nos in found():
        if all(len(set(ys) ^ set(c[0])) >= 4 for c in chosen):
            chosen.append((ys, nos))
        if len(chosen) == n_slips:
            break
    return [_legs(df, ys, nos) for ys, nos in chosen]


def aggressive(df, n_slips=10, n_legs=50, n_yes=11, cuts=2, stake=10.0, seed=7, tries=5000):
    target = MAX_PAYOUT / stake
    got = _diverse(df, n_slips, n_legs, n_yes, cuts, stake, target, "chance", 30, seed, tries)
    return [Slip("aggressive", f"Aggressive slip {i}", cuts, legs) for i, legs in enumerate(got, 1)]


def middle_shape(df, stake=10.0, min_cut=15000.0, yes_range=(7, 8, 9), cut_range=(1, 2),
                 leg_range=range(35, 51)):
    """The (yes legs, total legs, cuts) with the best chance x capped payout, using the top
    Yes and top No picks; None if no shape reaches min_cut."""
    top_y = df[df["oy"].notna()].sort_values("py", ascending=False)["event_id"].tolist()
    best = None
    for y in yes_range:
        for n in leg_range:
            if n > len(df):
                break
            for k in cut_range:
                s = _score(df, top_y[:y], n, k, stake, min_cut, "payout")
                if s and (best is None or s[0] > best[0]):
                    best = (s[0], y, n, k)
    return best and best[1:]


def middle(df, n_slips=10, stake=10.0, min_cut=15000.0, seed=11, tries=5000):
    shape = middle_shape(df, stake, min_cut)
    if not shape:
        return []
    y, n, k = shape
    got = _diverse(df, n_slips, n, y, k, stake, min_cut, "payout", 20, seed, tries)
    return [Slip("middle", f"Middle slip {i}", k, legs) for i, legs in enumerate(got, 1)]


def calm(df, n_slips=10, n_legs=22, n_yes=7, cuts=1, stake=10.0, min_cut=1500.0, seed=5, tries=3000):
    """Between middle and value: about 22 legs with 7 Yes and one cut, priced for a
    four- to five-figure return at far better odds of landing."""
    got = _diverse(df, n_slips, n_legs, n_yes, cuts, stake, min_cut, "chance", 20, seed, tries)
    return [Slip("calm", f"Calm slip {i}", cuts, legs) for i, legs in enumerate(got, 1)]


def value(df, n_slips=10, n_legs=4):
    """Short straight accumulators, no Flexibet cuts. For each fixture take the side whose
    model chance x price is highest, keep the best n_slips*n_legs of those, and deal them
    round the slips so every slip gets a similar mix."""
    if len(df) < n_slips * n_legs:
        return []
    ey, en = df["py"] * df["oy"], df["pn"] * df["on"]
    side = pd.DataFrame(dict(event_id=df["event_id"], yes=ey > en, edge=ey.where(ey > en, en)))
    top = side.sort_values("edge", ascending=False).head(n_slips * n_legs).reset_index(drop=True)
    out = []
    for i in range(n_slips):
        picks = top.iloc[i::n_slips]
        legs = _legs(df, picks.loc[picks["yes"], "event_id"], picks.loc[~picks["yes"], "event_id"])
        out.append(Slip("value", f"Value slip {i + 1}", 0, legs))
    return out


# ---------------------------------------------------------------- output

def to_markdown(slips: list[Slip], stake: float, now: datetime, title: str) -> str:
    out = [f"# {title}", "",
           f"Built {now:%d %b %Y %H:%M} UTC from the live prediction log and the latest entered "
           f"SportyBet GG/NG 2+ prices. Stake GHS {stake:g} per slip. Kick-off times are UTC.", "",
           "The cut price is an estimate (it can be a few % off). If SportyBet shows a little less, "
           "swap the weakest No leg for the next one down. A No-side leg lists the game's other "
           "priced options (model chance @ price) beside it, to use instead if you prefer.", ""]
    for tier, label in (("aggressive", "Aggressive"), ("middle", "Middle tier"), ("calm", "Calm"), ("value", "Value")):
        ts = [s for s in slips if s.tier == tier]
        if not ts:
            continue
        tot = sum(s.chance for s in ts)
        if tier == "value":
            ret = sum(s.chance * s.full_odds * stake for s in ts)
            out += [f"## {label}", "", f"{len(ts)} straight slips, no Flexibet. Model's expected return: "
                    f"about GHS {ret:,.0f} for GHS {stake * len(ts):g}.", ""]
        else:
            out += [f"## {label}", "",
                    f"{len(ts)} slips. Chance at least one pays: about 1 in {1 / tot:,.0f}." if tot else "", ""]
        for s in ts:
            y = sum(l.pick == "Yes" for l in s.legs)
            pay = min(s.est_cut_odds * stake, MAX_PAYOUT)
            if s.cuts:
                out += [f"### {s.name}: {len(s.legs)} legs ({y} Yes), Flexibet {s.cuts} cut{'s' * (s.cuts != 1)}", "",
                        f"Full odds {s.full_odds:,.0f}; est. {s.cuts}-cut odds {s.est_cut_odds:,.0f} "
                        f"(pays about GHS {pay:,.0f}); chance 1 in {1 / s.chance:,.0f}.", ""]
            else:
                out += [f"### {s.name}: {len(s.legs)} legs ({y} Yes), no cuts", "",
                        f"Odds {s.full_odds:,.2f} (pays GHS {pay:,.2f}); model chance {s.chance:.0%}.", ""]
            out += ["| # | League | Kick-off | Match | Pick | Model | Odds | Other options |",
                    "|---|---|---|---|---|---|---|---|"]
            for i, l in enumerate(s.legs, 1):
                pick = f"**{_label(l.pick)}**" if l.pick == "Yes" else _label(l.pick)
                out.append(f"| {i} | {l.league} | {l.kickoff[5:16]} | {l.match} | {pick} | {l.prob:.1%} "
                           f"| {l.odds:.2f} | {l.options} |")
            out.append("")
    return "\n".join(out)


def save(slips: list[Slip], path: Path, stake: float, now: datetime):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"built_at": now.isoformat(), "stake": stake,
                                "slips": [dict(asdict(s)) for s in slips]}, indent=1), encoding="utf-8")


def load(path: Path) -> tuple[list[Slip], float]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    slips = [Slip(s["tier"], s["name"], s["cuts"], [Leg(**l) for l in s["legs"]]) for s in d["slips"]]
    return slips, float(d.get("stake", 10))


# ---------------------------------------------------------------- settlement

def leg_result(pick: str, hg, ag) -> str:
    """'won', 'lost' or 'open' (no score yet). Picks: GG2+ 'Yes' / 'No', 'BTTS Yes',
    'BTTS No', 'Draw', 'Over 2.5'."""
    if hg is None or ag is None or (isinstance(hg, float) and math.isnan(hg)):
        return "open"
    if pick == "Draw":
        won = hg == ag
    elif pick == "Over 2.5":
        won = hg + ag >= 3
    elif pick in ("BTTS Yes", "BTTS No"):
        won = (hg >= 1 and ag >= 1) == (pick == "BTTS Yes")
    else:
        won = (hg >= 2 and ag >= 2) == (pick == "Yes")
    return "won" if won else "lost"


def settle(slips: list[Slip], results: dict, stake: float) -> tuple[str, bool]:
    """Markdown report and whether every leg has a result. `results` maps event id to
    (home goals, away goals); a fixture missing from it is still open."""
    lines = ["| Slip | Legs | Cuts allowed | Lost | Open | Result | Lost legs |", "|---|---|---|---|---|---|---|"]
    done = True
    for s in slips:
        lost, open_ = [], 0
        for l in s.legs:
            hg, ag = results.get(l.event_id, (None, None))
            r = leg_result(l.pick, hg, ag)
            if r == "open":
                open_ += 1
            elif r == "lost":
                lost.append(f"{l.match} ({l.pick}, {hg}-{ag})")
        done &= open_ == 0
        if len(lost) > s.cuts:
            res = "Lost"
        elif open_:
            res = "Still alive"
        else:
            # Flexibet pays the price of the cut level set on the slip, however many legs lost
            od = s.est_cut_odds if s.cuts else s.full_odds
            res = f"WON with {len(lost)} lost, about GHS {min(od * stake, MAX_PAYOUT):,.0f}"
        lines.append(f"| {s.name} | {len(s.legs)} | {s.cuts} | {len(lost)} | {open_} | {res} | {'; '.join(lost)} |")
    return "\n".join(lines), done

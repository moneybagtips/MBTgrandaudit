# MBTgrandaudit

A football (soccer) prediction engine. It pulls upcoming fixtures for major
professional leagues, analyses each match (recent form in all competitions and
head-to-head history), and prices four betting markets with an ensemble of nine
statistical models:

| Market | Meaning |
|---|---|
| **1X2** | Home win / draw / away win |
| **GG / BTTS** | Both teams score at least once |
| **GG2+** | Both teams score two or more |
| **O/U** | Total goals over/under 0.5, 1.5, 2.5, 3.5, 4.5 |

Every model produces a full **scoreline probability matrix** P(home = i, away = j).
All markets come from that one matrix, so 1X2, BTTS, GG2+ and O/U never
contradict each other.

## Quick start

```bash
pip install -r requirements.txt
python -m mbtgrandaudit predict                      # top-5 leagues, next 7 days
python -m mbtgrandaudit predict -l EPL -d 3 --detail # one league, per-model breakdown
python -m mbtgrandaudit predict -l all --html reports/week.html --open
python -m mbtgrandaudit match EPL "Arsenal" "Chelsea"
python -m mbtgrandaudit predict -l UCL UEL           # Champions League + Europa League
python -m mbtgrandaudit fixtures -l SERIEA -d 10
python -m mbtgrandaudit ratings -l BUNDES
python -m mbtgrandaudit backtest -l EPL --seasons 2 --save-weights
python -m mbtgrandaudit leagues
```

Outputs: console summary, `--html` (a self-contained report), `--json` (everything,
including per-model numbers and match analysis) and `--csv` (flat market probabilities).
Use `--offline` to run from cached data only.

## Leagues

EPL, Championship, La Liga, Bundesliga, Serie A, Ligue 1, Eredivisie, Primeira Liga,
Belgian Pro League (Jupiler), Süper Lig, Scottish Premiership, Greek Super League,
Swiss Super League, MLS, Danish Superliga, Norwegian Eliteserien, Japanese J1 League
(`python -m mbtgrandaudit leagues`). With no `--league`, it runs the big five.

The last five come from football-data.co.uk's "extra leagues" files, which differ:
* **Results and closing odds only.** No shots, xG or pre-match odds, so `xg_poisson`
  falls back to goals. In backtests the market view is left out (closing odds would
  leak future information) and the bookmaker benchmark uses closing odds.
  Live predictions still get the market view from ESPN's pre-match odds.
* **No second tier**, so promoted teams start from the below-average newcomer prior.
* **Seasons:** MLS and Eliteserien run on calendar years. Switzerland, Denmark and
  (from 2026-27) Japan run August to May.
* **Switzerland isn't covered by ESPN** for the current season. Fixtures (with 1X2 odds),
  closing odds and results all come from football-data. It publishes fixtures only a few
  days ahead, so Swiss games appear in the predictions close to each matchday, and
  without all-competition form.

Plus two UEFA club competitions, the Champions League (`UCL`) and Europa League (`UEL`),
which use a cross-league model of their own (below).

## UEFA cups (Champions League, Europa League)

`UCL` and `UEL` are competitions like the leagues: `predict -l UCL UEL`, and `-l all`
(the daily Predict run) includes them. They get their own pages on the site, are logged
under their own keys (so the track record keeps them apart), and are settled, priced at
closing and fetched from API-Football through ESPN's `uefa.champions` / `uefa.europa`
scoreboards, like any ESPN league.

The league models can't price them: each league is fitted on its own, with its own
intercept, so a rating only means something inside its league. The cups use a
**cross-league model** instead (`mbtgrandaudit/cup.py`):

* **Data.** Domestic results of every European league above (4 seasons, from
  football-data.co.uk), plus every Champions, Europa and Conference League result
  on ESPN (one scoreboard request per month). The domestic games rank clubs within each
  league; the European games place the leagues against each other.
* **Clubs.** An ESPN club is mapped to its football-data name through its ESPN domestic
  league, with the usual name matching. ESPN files many smaller clubs under the UEFA
  competition itself, so those only match by exact name or alias. A club from a covered
  country with no domestic record (e.g. just promoted) joins that league as a newcomer.
  Clubs from leagues the tool doesn't model (Austria, Czechia, Croatia ...) are rated
  from their European games alone, shrunk toward their country's other clubs. When ESPN
  doesn't say which country, they're shrunk toward all such clubs. Their predictions
  carry a warning.
* **`cross_dc`**: Dixon-Coles over all of it, with each team's ratings shrunk toward its
  league's mean (two fits: the second uses the first fit's league means as priors).
* **`cross_elo`**: rating = league offset + team rating. Domestic games move only team
  ratings. European games also move the two leagues' offsets. Rating gaps in European
  games are mapped to goal rates by Poisson regression.
* **`form`** and **`h2h`** come from ESPN all-competition schedules, as in the leagues.
  Form is measured against domestic opponents, so it gets a small weight.
* **`market_view`** comes from the fixture's ESPN (DraftKings) odds when there are any,
  and leads the blend as in the leagues. Weights: market view 71%, `cross_dc` and
  `cross_elo` 12% each, form 3%, h2h 2% (`Settings.cup_weights`). Without odds, the
  models share 100%.

`python -m mbtgrandaudit ratings -l UCL` lists this season's clubs on the common scale,
along with the league offsets.

**Backtest.** `backtest -l UCL UEL --seasons 2` is a walk-forward test on the 2024-25 and
2025-26 UCL + UEL seasons (756 games), refitted weekly. ESPN keeps no odds for past
European games, so it tests the models without the market view. The benchmark is the
base rates of the earlier seasons:

| | 1X2 | BTTS | GG2+ | O/U 1.5 | O/U 2.5 | O/U 3.5 | RPS | 1X2 hit |
|---|---|---|---|---|---|---|---|---|
| `cross_dc` | 0.930 | 0.694 | 0.447 | 0.504 | 0.670 | 0.653 | 0.200 | 58.5% |
| `cross_elo` | 0.937 | 0.691 | 0.444 | 0.500 | 0.670 | 0.653 | 0.202 | 56.9% |
| `form` | 1.000 | 0.700 | 0.446 | 0.523 | 0.684 | 0.659 | 0.221 | 55.4% |
| ensemble (no market) | 0.931 | 0.689 | 0.440 | 0.499 | 0.662 | 0.644 | 0.201 | 57.7% |
| base rates | 1.024 | 0.690 | 0.440 | 0.503 | 0.680 | 0.662 | 0.234 | 50.4% |

The ratings carry real 1X2 information: log loss 0.93 against 1.02 for base rates. On the
goals markets the models barely beat base rates (BTTS, GG2+ at base-rate level). The
tuned weights (0.12 / 0.12 / 0.03 beside a 73% market share) are what the defaults use.
Games involving a club from an unmodelled league come out *better* (1X2 log loss 0.84
vs 0.97), because those are mostly mismatches. On live fixtures with DraftKings odds,
the models alone sit within about 9 points of the market's 1X2 and pick the same
favourite in 82-86% of games.

The Conference League is in the data (it links the smaller leagues) but isn't predicted.
Adding it would be one `League(..., cup=True)` line in `config.py`, though Thursdays
would then cost about 18 more API-Football requests.

## Data sources (free, no API key)

* **football-data.co.uk**: league results for the last 3 seasons (10 for
  head-to-head), plus shots, xG (where published) and average bookmaker odds.
  Second-tier results are loaded too, so promoted teams arrive with a rating.
* **ESPN public API**: fixtures, bookmaker odds, and each team's
  **all-competition** schedule (cups, European games), used for form and
  head-to-head.

Responses are cached in `.cache/`. Past seasons are cached forever; current data refreshes every 0.5–6 hours.

## The models

| Model | Idea |
|---|---|
| `dixon_coles` | Attack/defence Poisson with the Dixon-Coles low-score correction (ρ), time-decayed MLE with analytic gradients |
| `poisson` | Maher's independent Poisson attack/defence model |
| `bivariate_poisson` | Karlis-Ntzoufras bivariate Poisson; fitted covariance term for correlated scoring |
| `negative_binomial` | Same structure with over-dispersed (NB2) goal counts; dispersion fitted by MLE |
| `xg_poisson` | Strength model fitted on 0.65·xG + 0.35·goals. Uses published xG where available, otherwise a shots-based xG proxy |
| `elo` | Margin-weighted Elo, with rating gaps mapped to goal rates by Poisson regression |
| `pi_rating` | Constantinou-Fenton pi-ratings (separate home/away ratings in goal units), mapped to goals |
| `form` | Recency-weighted, venue-adjusted goals for/against over the last 10 games in **all competitions** |
| `h2h` | Head-to-head meetings (league + cups), venue-adjusted and Bayesian-shrunk toward Dixon-Coles |
| `market_view` | Not a statistical model. A score matrix solved from the game's own 1X2 + O/U odds (see below). Used only when the game has odds |

All strength models use exponential time decay (half-life about a year), a ridge prior
on team ratings, and per-division intercepts. Teams new to a league with no
lower-tier history start below average.

The **ensemble** is a weighted mixture of the score matrices: the nine models plus the
market view when the game has odds. Without odds, the market view's weight drops out
and the models carry the prediction alone. One weight per component, not per market,
keeps every market consistent with the others, because they all come from one matrix.

**High-scoring draw correction.** The blended matrix gave high-scoring draws too little
weight: 40% of GG2+ games predicted to end level against 46% actual, and 2-2 at about 78%
of its real rate. After blending, the 2-2, 3-3, 4-4 … cells are multiplied by
`high_draw_boost` (1.23, in `config.py`) and the matrix renormalised. The factor was fitted
on 3,504 backtest games and checked on 1,557 live-predicted games, where it moved
"GG2+ and a draw" from 6.7% to 8.1% (actual 9.1%) and improved scoreline, GG2+, BTTS and
O/U log loss with 1X2 essentially unchanged. Set it to 1.0 to switch it off.

Weights come from `ensemble_weights.json`, written by `backtest --save-weights`. They
minimise combined log loss over 1X2, BTTS, GG2+ and O/U 1.5/2.5/3.5, blended 70/30 with
the defaults to limit overfitting. The backtest builds the market view from odds
available **before** kick-off, never closing odds. Tuned market-view share: EPL 56%,
Bundesliga 74%, Serie A 82%, La Liga and Ligue 1 86%. Leagues without tuned weights use
the defaults in `config.py` (55%).

## Markets without bookmaker odds (GG2+, BTTS, other O/U lines)

Bookmakers quote 1X2 and one Over/Under line for almost every game, but GG2+ rarely.
The tool fills the gap three ways:

1. **Market view.** It removes the margin from the quoted 1X2 + O/U odds, then solves
   for the home/away expected goals of a Dixon-Coles score matrix that reproduces them.
   That matrix gives the market's view of every other market. The reports show it as
   `mkt` next to each model probability, `evaluate` uses it as a benchmark, and the
   ensemble includes it as a component. The margin is removed with the **power method**,
   which takes more off long shots than proportional scaling. On the backfill,
   proportional scaling put long shots (odds of 5+) at 13.8% and the power method at
   12.7%; they actually won 12.1%.

   **Entered prices are matched too.** If you enter BTTS, GG2+ or extra O/U prices for a
   fixture (see [Entering odds](#entering-odds-gg2-btts-and-other-markets)), the market view
   is fitted to them as well as to 1X2 + O/U. That's the most direct market information on
   GG2+ available.
   * A two-sided pair (e.g. GG2+ Yes **and** No) has its margin removed on its own.
   * A single side has the margin removed with the exponent of the game's 1X2 book.
   * The reports list what was matched, e.g. "implied from 1X2 + O/U 2.5 + GG2+ odds".
2. **Entering odds by hand** for logged fixtures. Prices are stored in the log; the next
   `predict` shows the edge, and `evaluate` counts the bets. See
   [Entering odds](#entering-odds-gg2-btts-and-other-markets) below for the three ways to do it.
3. **Per-market thresholds** in `config.py`. A price counts as VALUE only if the model's edge
   clears the threshold for that market (`min_edge`: 1X2 3%, O/U 3%, BTTS 5%, GG2+ 10%)
   **and** the statistical models (without the market view) are within 10 points of the
   market view (`max_disagreement`). Bigger gaps are flagged *check*: they are usually
   information the models lack (injuries, line-ups), not value. Because the ensemble
   now leans on the market, edges are smaller and VALUE flags rarer.

Backfill findings (3,504 games):
* GG2+, models only vs the market view from prediction-time odds: level (no
  significant difference).
* Against the closing-odds market view, the market is better on every market.

## Entering odds (GG2+, BTTS and other markets)

ESPN supplies 1X2 and one Over/Under line. For anything else, e.g. GG2+ from your
bookmaker, enter the prices yourself in one of three ways. Prices only count for
fixtures the daily run has logged, and only if entered before kick-off.

### 1. The odds form on the Pages site (no terminal; works on a phone)

1. Open **Enter odds** (`odds.html`), linked in the header of every page and under the
   Leagues section. It lists upcoming fixtures by league, with boxes for GG2+ Yes/No and
   BTTS Yes/No.
2. Type decimal odds into any boxes. Each box shows the model's probability and fair odds,
   and as you type it shows the edge, green with **VALUE** if the price clears that market's
   threshold. You can also fill in the bookmaker name (optional).
3. Press **Open GitHub issue**. A pre-filled issue titled `Odds: …` opens in a new tab, with
   one line per price (`event id | market | odds | match`). Press **Create**. You must be
   signed in to GitHub as the repository owner.
4. The **Odds entry** workflow (`.github/workflows/odds-entry.yml`) then:
   * saves the prices to the database,
   * replies on the issue with each price's model probability, fair odds, edge and verdict,
     and lists any lines it skipped (unknown fixture, already kicked off, bad odds),
   * closes the issue,
   * re-runs **Predict**, so the pages show the new edges a few minutes later.

Things to know:
* **The issue title must contain `Odds:`** (you can add text around it, e.g. `EPL Odds: …`).
  To import an issue again, or one the workflow skipped, close and reopen it.
* **Only issues opened by the repository owner are processed.** The repo is public, so
  anyone can open an issue; the workflow ignores everyone else's.
* **The prices you enter are public**, in the issue and its reply.
* **Each submission uses about a minute of Actions time.** That's free on a public repository.
* **If the page doesn't know its GitHub repository** (e.g. a copy opened from disk without a
  git remote), use **Show as CSV** and option 3 instead.

### 2. One price at a time (terminal)

```bash
python -m mbtgrandaudit odds add Arsenal Leeds gg2 7.50 --bookmaker Bet365
```

Team names only need to contain part of the real name. If a name matches more than one
upcoming fixture, the command lists them so you can be more specific.

### 3. Many prices from a CSV file (terminal)

```bash
python -m mbtgrandaudit odds import my_prices.csv
```

`my_prices.csv` needs the columns `home, away, market, odds`, and optionally `bookmaker`.
There is one line per price; the form's **Show as CSV** button produces exactly this
format:

```
home,away,market,odds,bookmaker
Everton,Chelsea,gg2,6.50,Bet365
Brentford,Liverpool,ng2,1.12,Bet365
```

### Asian handicaps

Every prediction includes Asian handicap probabilities for lines from -3 to +3 in
half-goal steps, worked out from the same scoreline matrix as the other markets
(`ah_home_-1.5`, `ah_away_+2.5`, ... in the JSON and CSV). Whole-goal lines can land
level, which refunds the stake: `ah_home_-1_push` holds that chance, and edges count
the refund (`p × odds + push − 1`). Enter handicap prices as `ah1-1.5` (home −1.5) or
`ah2+2.5` (away +2.5):

```bash
python -m mbtgrandaudit odds add Liverpool Sunderland ah2+2.5 1.34
```

### 4. From bookmaker screenshots (terminal)

```bash
export ANTHROPIC_API_KEY=...        # a Claude API key
python -m mbtgrandaudit odds from-image shot1.png shot2.png --lines prices.txt
python -m mbtgrandaudit odds from-issue prices.txt
```

Take screenshots of a market tab on the bookmaker's site (built for SportyBet's list view,
e.g. the GG/NG 2+ tab) and pass them in. A vision model reads each image. The tool then:

* takes the market from the **selected tab** only, never from the column headers (a GG/NG 2+
  tab and a GG/NG tab both show GG and NG columns). An unclear tab, a tab whose columns don't
  fit, an Over/Under screen with no line, or an unsupported market (half-time, double chance …)
  gives no prices for that screenshot;
* dates rows from the date separators. Rows above the first separator take the previous
  screenshot's date, or are matched on teams alone;
* matches each row to a logged upcoming fixture, and skips prices at or below 1.00, two-sided
  pairs with an implausible margin (likely misreads), and games that have kicked off.

It prints a review table with the model's edge and **saves nothing**. `--lines` writes the
proposed prices in the odds-form issue format (bookmaker SportyBet unless the screenshot or
`--bookmaker` says otherwise), so check them, fix any line, then import with `odds from-issue`.
Set `MBT_VISION_MODEL` to use a different Claude model.

### 5. Screenshots through GitHub Actions

* **From a PC:** upload SportyBet GG/NG 2+ screenshots to `odds/inbox/` (Add file > Upload
  files). The slips come back in a new `Slips:` issue, and the images move to `odds/processed/`.
* **From a phone:** open an issue with "Screenshots:" in its title and attach the images (the
  GitHub app can attach photos to an issue; it can't upload files to the repo). The slips come
  back as a reply on that issue, which is renamed `Slips: <stamp>` so the results land there too.
  Reopen the issue to read it again.

Either way the **Slips** workflow reads the prices with the vision model, saves them and builds
the GG2+ Flexibet slips (below). Needs the `ANTHROPIC_API_KEY` repository secret.

## GG2+ Flexibet slips

```bash
python -m mbtgrandaudit slips build --start 2026-11-21 --days 2 --md slips/wk.md --json slips/wk.json
python -m mbtgrandaudit slips settle slips/wk.json
```

Built from fixtures that have a live prediction and entered GG2+ prices on both sides (and,
for the No side, also fixtures with BTTS, Draw or Over 2.5 prices; see below):

* **aggressive**: 50 legs, 11 GG2+ Yes + 39 GG2+ No, Flexibet 2 cuts, the cut price aimed at the
  GHS 1.5m cap on a GHS 10 stake;
* **middle**: 7-9 Yes legs, 1-2 cuts, the cut price 15,000+ (`--min-cut`), the shape chosen to
  maximise chance x capped payout.

No legs are the model's most confident No-side picks. The Flexibet price is estimated as
`c(n) * F / sum_{j<=k} e_j(odds - 1)`, with `c(n)` interpolated from real SportyBet slips
(`C_POINTS` in `slips.py`; add a point when you have a new real slip). The **Settle results**
workflow settles every saved `slips/*.json` once its games have results, writes
`slips/*.results.md` and closes its `Slips:` issue with the outcome.

### BTTS, Draw and Over 2.5 in place of GG2+ No

Most books don't offer GG2+, and same-game combos (Draw + BTTS and so on) are rare, so a
game on the No side can carry **BTTS Yes, BTTS No, Draw or Over 2.5** instead of GG2+ No.
This is on by default:

```bash
python -m mbtgrandaudit slips build --days 2 --md slips/wk.md          # swap on (default)
python -m mbtgrandaudit slips build --days 2 --floor 0.35 --min-gain 0.08
python -m mbtgrandaudit slips build --days 2 --draws 5                 # more draws, high-risk slips
python -m mbtgrandaudit slips build --days 2 --draws 0                 # no draw swaps
python -m mbtgrandaudit slips build --days 2 --no-swap                 # GG2+ No legs only
```

For BTTS and Over 2.5 the builder compares the options by **value**, the model's chance times
the price (above 1.00 means the price pays more than the model thinks it should):

* GG2+ No stays unless BTTS Yes, BTTS No or Over 2.5 beats its value by at least `--min-gain`
  (default 5%) and the model gives that option at least `--floor` (default 30%);
* draws are picked by the model's **draw chance**, not by value: on each kick-off day the
  `--draws` (default 3) games still on GG2+ No with the highest draw chance switch to the
  Draw, if that chance is at least `--draw-floor` (default 26%). On 1,582 settled live games
  with a draw price, draws the model rated 26% or more ended level 30.6% of the time, and
  the day's three strongest 31.7%. The model almost never rates a draw at 30% (15 games of
  1,628), so the old 30% floor kept draws out, and the value test picked the draws the model
  overrated, which landed only 13-22% of the time. A draw leg still lands only about 1 time
  in 3, so it suits the high-risk, max-payout slips; the builders fill the No side with the
  most likely picks first, so draws mostly appear on long slips;
* a game with no GG2+ price takes its best-value option, so it can still fill the No side;
* the slip page lists every No-side leg's **other options** (model chance @ price) beside
  it, so you can swap by hand, for example when your book doesn't offer the chosen market.

Swapping trades chance for price. GG2+ No is usually about 84% likely at around 1.17, while
BTTS No is about 43% likely at around 2.2. On the logged prices their value is almost the
same (about 0.97 and 0.96), so a BTTS No leg roughly halves that leg's chance of winning for
about twice the odds. The `--min-gain` margin keeps a swap from happening on a tiny edge.
Enter BTTS, Draw and O/U 2.5 prices the same way as GG2+ prices (codes below); settling
handles every pick.

Check what's stored with `python -m mbtgrandaudit odds list`.

**Market codes:**
* `1`, `X`, `2`: match result
* `gg` / `ng`: BTTS yes / no
* `gg2` / `ng2`: GG2+ yes / no
* `o2.5` / `u3.5` etc.: over / under, half-goal lines only

The full key names (`gg2_yes`, `btts_no`, `over_2.5` …) work too.

Commands 2 and 3 write to whichever database is configured. With `DATABASE_URL` in your
`.env`, that's Supabase.

**Entered prices also move the prediction.** A BTTS, GG2+ or O/U price you enter is
treated as market information: it feeds the market view, and so the ensemble. As a
result, the edge shown against that same price is smaller and more cautious than the
statistical models alone would give.

For example, Tottenham v Coventry: GG2+ was 15.9% before a GG2+ Yes price of 3.20 was
entered, and 18.6% after. A price far from the models still shows up through the
**check** flag, which compares the models alone with the market view.

## Reading the output

* **Fair odds** = 1 / probability. A bet has value only if the bookmaker pays more than this.
* **Edge** = ensemble probability × bookmaker odds − 1, wherever there is a price
  (ESPN, or odds you entered).
* **mkt** = the market's view of that market, solved from the game's 1X2 + O/U odds.
* **Confidence** depends on the probability and on how much the nine models agree.
  If they disagree a lot (std > 8 pts), the confidence drops a tier.

## Backtest (walk-forward, weekly refit)

Out-of-sample test: weights tuned on 2024-25 only, then scored on 2025-26. The figures
are log loss averaged over the big five leagues; lower is better.

| Blend | 1X2 | BTTS | GG2+ | O/U 1.5 | O/U 2.5 | O/U 3.5 |
|---|---|---|---|---|---|---|
| Statistical models only | 0.995 | 0.689 | 0.426 | 0.539 | 0.682 | 0.599 |
| Models + market view (tuned) | 0.980 | 0.684 | 0.425 | 0.533 | 0.676 | 0.595 |
| Market view only | 0.978 | 0.683 | 0.426 | 0.531 | 0.675 | 0.595 |

Adding the market view is a clear improvement. But the statistical models add almost
nothing on top of it: the market view alone is about as good. The closing price is
better still. No public-data model reliably beats the closing market, and this one
doesn't either.

What the models do give you:
* probabilities for games without odds
* the market's view priced into markets nobody quotes (GG2+)
* a second opinion. Where the models and the market disagree, the backtest says the
  market is usually right, unless you know something it doesn't.

In backtests, the `form` model only sees league games; live, it uses all competitions.

## Prediction log and track record

Predictions can be stored in a log that builds a training and evaluation dataset
over time. If `DATABASE_URL` is set (in the environment or a git-ignored `.env`
file), the log is a Postgres database such as **Supabase**. Otherwise it is a local
SQLite file (`data/predictions.db`). To move an existing SQLite log over, run
`python -m mbtgrandaudit db --migrate-from data/predictions.db`.

To run everything on a schedule without this PC (GitHub Actions + Supabase), see
**[DEPLOY.md](DEPLOY.md)**.

```bash
python -m mbtgrandaudit predict -l all --log    # store predictions (repeat daily; latest pre-kick-off one counts)
python -m mbtgrandaudit snapshot-odds           # run ~hourly on match days: closing odds for games in the next 3h
python -m mbtgrandaudit settle                  # fill in final scores for finished games
python -m mbtgrandaudit backfill --seasons 2    # add walk-forward predictions for completed seasons
python -m mbtgrandaudit evaluate --source live --html reports/track_record.html --bets-csv reports/bets.csv
python -m mbtgrandaudit db                      # what the log holds
```

| Table | Contents |
|---|---|
| `predictions` | one row per fixture × prediction time. Ensemble scoreline probabilities (compressed), market probabilities, weights, **features frozen at prediction time** (ratings, form, rest days, head-to-head), model version, `source` = `live` or `backtest` |
| `model_outputs` | each model's scoreline probabilities for that prediction |
| `odds` | bookmaker odds at prediction time and closing snapshots |
| `results` | final scores |

Storing whole score matrices means any market, including ones added later, can be
recomputed exactly. `model_version` is a hash of the model code and settings, so
predictions from different versions never get mixed up. Filter on it with
`evaluate --version`.

`evaluate` reports for each market and model:
* log loss, Brier score, RPS and accuracy, against the bookmaker baseline
* calibration (predicted vs. actual by probability bin)
* betting value: flat-stake ROI on picks with an edge of 3% or more, and **closing line
  value** (CLV, whether you beat the closing price), the earliest reliable sign of real edge
* **GG2+ by bookmaker O/U line**: GG2+ accuracy split by the main Over/Under line quoted
  before kick-off. Bookmakers move it to 3.5 for games they expect to be open. For each
  line it compares a market view fitted to that line, one built from 1X2 odds alone, and
  the ensemble.

  On the first 87 live O/U 3.5 games, the market view beat the ensemble: log loss 0.536 vs
  0.543. If that holds over a few hundred games, the ensemble should lean more on the
  market view when the line is 3.5.

  In a backtest across 17 leagues, league corrections, score spread, team GG2+ rates and
  shots data didn't improve GG2+ (11,063 games); this odds signal is the one lead.

When you pass `--html`, `predict` adds a track-record card to the report: live results
once any are settled, the backtest until then.

Notes:
* Backfilled rows use league-only form, and the ensemble weights were tuned on those
  same seasons. Treat `backtest` numbers as optimistic and `live` as the truth.
* `snapshot-odds` and `settle` need to run on a schedule, e.g. Windows Task Scheduler.

## Fixing team names

ESPN and football-data name teams differently ("Nottingham Forest" vs "Nott'm Forest").
Matching uses an alias table plus fuzzy matching. If a prediction warns
`No history found for 'X'`, add the mapping to `team_aliases.json`:

```json
{ "ESPN Name": "football-data name" }
```

## Tests

```bash
python -m pytest tests
```

*For research and entertainment. Bet responsibly.*

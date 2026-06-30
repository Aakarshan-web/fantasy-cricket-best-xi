# 🏏 Fantasy Cricket — Best XI Predictor

An end-to-end machine-learning system that recommends an optimal Dream11-style
fantasy cricket XI for any fixture. Pick two teams and the app predicts each
player's fantasy points, optimizes the best 11 under real fantasy constraints
(budget, roles, team limits), names a captain and vice-captain, and **explains
why every player was chosen** — with a confidence score and a risk rating.

> **Live demo:** _add your Streamlit Cloud link here_
> **Screenshot:** _add `docs/screenshot.png` here_

---

## Why this project (V1 → V2)

This started from an open-source fantasy-prediction repository that had gone
stale: it was built for an outdated CricSheet data schema, retrained a model on
every request, had a methodologically weak feature setup, and shipped an
optimizer that was no longer wired into anything.

Rather than start from zero, I **re-engineered it into a clean, modular V2**:

- Rebuilt the ETL for the **current CricSheet JSON schema** (the old parser
  assumed the legacy YAML layout and silently produced an empty dataset).
- Replaced the per-request retraining with a **train-once / predict-many**
  pipeline and a persisted model.
- Added a **leakage-free feature pipeline**, an **honest temporal evaluation**
  against baselines, and a **rule-based explainability layer**.
- Wired the **linear-programming optimizer** back in behind a single service
  function and a **Streamlit dashboard**.

The emphasis is on solid software architecture, a trustworthy ML pipeline, and
explainability — not on chasing a marginally lower error on an intrinsically
noisy prediction task.

---

## Features

- **Best XI generator** under Dream11 constraints (11 players, 100 credits,
  role min/max, max 7 from one team) via integer linear programming.
- **Captain (2×) and Vice-Captain (1.5×)** recommendations.
- **Per-player fantasy-points prediction** from a gradient-boosted model.
- **Context-aware features:** recent form, career averages, venue history, and
  record against the specific opponent.
- **Explainability:** plain-English reasons, a confidence score, and a
  Safe / Balanced / Differential risk tag for every pick.
- **Full ranked player pool** for both squads.
- **Interactive dashboard** built with Streamlit.

---

## Architecture

```
 CricSheet JSON  ->  ETL / parser  ->  player_match_stats
                                          |
                              fantasy scoring engine
                                          |
        +---------------------------------+---------------------------------+
   roles & squads              leakage-free features               (target: points)
        |                                 |
        |                          prediction model  ->  expected points
        |                                 |
        +----------------+----------------+
                         v
                credit synthesis + ILP optimizer  ->  Best XI + C / VC
                         |
                explainability (confidence . risk . reasons)
                         |
                recommend(team_a, team_b)  ->  Streamlit dashboard
```

Each stage is an independent, tested module — the UI contains no business logic.

---

## Tech stack

- **Python**, **pandas**, **NumPy**
- **scikit-learn** — `HistGradientBoostingRegressor` (handles missing values and
  categoricals natively)
- **PuLP** — integer linear programming for team selection
- **Streamlit** — dashboard
- **pytest** — unit tests (parser, scoring, roles, features incl. a leakage
  guard, model, optimizer, explainability, service)
- Data: [CricSheet](https://cricsheet.org) ball-by-ball JSON

---

## Project structure

```
fc-v2/
├── src/
│   ├── config.py                 # paths and shared constants
│   ├── etl/                      # parse CricSheet -> per-player-per-match stats
│   ├── fantasy/                  # editable scoring rules + scoring engine
│   ├── features/                 # roles, squads, leakage-free feature builder
│   ├── models/                   # train (temporal split) + predict
│   ├── optimizer/                # credit synthesis + ILP XI selection
│   ├── recommend/                # explainability + the recommend() service
│   └── app/dashboard.py          # Streamlit UI
├── scripts/                      # one CLI per pipeline stage + run_pipeline
├── tests/                        # pytest suite
├── data/                         # raw/ (gitignored) and processed/
├── models/                       # persisted model + metrics
└── requirements.txt
```

---

## Setup & run (local)

```bash
# 1. create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. add data: download IPL JSON from cricsheet.org and unzip into data/raw/

# 4. build everything (ETL -> features -> model dataset -> train)
python -m scripts.run_pipeline

# 5. launch the dashboard
streamlit run src/app/dashboard.py
```

Try a single recommendation from the command line:

```bash
python -m scripts.recommend_match "Mumbai Indians" "Royal Challengers Bengaluru"
```

Run the tests:

```bash
python -m pytest -q
```

---

## How the pipeline works

1. **ETL** parses each CricSheet match into one row per player per match
   (runs, balls, wickets, economy inputs, catches, etc.), normalizing both the
   current JSON and legacy YAML schemas.
2. **Scoring engine** converts those raw stats into Dream11 T20 fantasy points.
   All point values live in one editable config.
3. **Roles & squads** infer each player's role (Batter / Bowler / All-rounder /
   Wicketkeeper) from career involvement and build per-team, per-season squads.
4. **Feature engineering** builds, for each player-match, a strictly *prior*
   view of form, career averages, venue and opposition history — with a unit
   test that guards against data leakage.
5. **Model** trains once on a **temporal** train/test split and is persisted.
6. **Optimizer** synthesizes credits and solves an ILP for the best XI.
7. **Explainability** adds confidence, risk, and reasons.
8. **Service + dashboard** expose it all behind one function and a UI.

---

## Model performance (honest)

Single-match T20 fantasy scoring is genuinely high-variance — the same player
can score 5 or 95 on a given day — so "predict the player's recent average" is a
strong baseline that is hard to beat. The model is evaluated on a temporal
hold-out against two baselines:

| Metric                     | Model  | Prior-avg baseline | Global-mean baseline |
|----------------------------|-------:|-------------------:|---------------------:|
| MAE (lower is better)      | ~25.9  |              ~26.2 |                ~26.6 |
| Per-match rank correlation | small positive |          — |                    — |

The model adds a modest but real edge, and the more meaningful signal for team
selection is **ranking** players within a fixture rather than predicting exact
points. Reporting baselines and rank quality — rather than a single flattering
number — is a deliberate choice.

_Numbers vary with the dataset; the table above reflects an IPL run._

---

## Explainability approach

Reasons are **rule-based**, not generated by a language model. Every statement
("in form — 48 avg last 3", "good record vs CSK — 61 avg") traces directly to a
computed value, so the explanations are deterministic, free, and verifiable. The
confidence score is derived from each player's historical consistency and sample
size (clamped to a sane range), and the risk tag comes from their scoring
variability.

---

## Limitations & future work

- Roles are **inferred heuristically** from involvement, not labeled; a manual
  override map would refine edge cases.
- Credits are **synthesized** from scoring level, not real Dream11 prices.
- Venue and toss/pitch/weather context are not yet used (the architecture leaves
  room for them).
- Future: per-role models, alternative boosters (XGBoost / LightGBM) benchmarked
  against the current model, and multi-format support (ODI / Test).

---

## Credits

- Ball-by-ball data from **[CricSheet](https://cricsheet.org)** (ODC-BY).
- Built as a portfolio project, re-engineered from an open-source base.

_Not affiliated with Dream11. Scoring rules approximate the standard public T20
system and are configurable._

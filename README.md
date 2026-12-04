# Hedgehog

**Find where your next ad dollar works hardest.**

Hedgehog reads your Meta, Google Ads and TikTok exports, fits a diminishing-returns
curve to every campaign, and tells you how to re-split your daily budget so the same
spend brings in more revenue (or more conversions).

Most budget decisions get made on *average* ROAS: "Brand Search is at 8×, give it more."
But average ROAS says nothing about what the *next* dollar will do. Brand Search at 8×
is often fully saturated, so the next $100 there buys almost nothing, while a 1.6×
TikTok campaign may still be climbing its curve. Hedgehog estimates **marginal** return
per campaign and moves money until the next dollar earns about the same everywhere.

```
Campaign                          Now/day   Plan/day   Change      mROAS now→plan
Meta | Prospecting - Broad            408        815    +100%     2.44 → 1.85
TikTok | Spark Ads - UGC              265        531    +100%     2.01 → 2.49  ⚠
Google | Search - Brand               269        422     +57%     2.77 → 1.81  ⚠
Meta | Retargeting - 7d               438        339     -23%     1.45 → 1.81  ⚠
Google | Search - Generic             609        449     -26%     1.52 → 1.81
Google | Performance Max            1,895      1,328     -30%     1.17 → 1.81

Predicted revenue/day: 10,478 → 11,034 (+5.3%)
```
<sub>Output of `hedgehog plan` on the built-in synthetic demo account.</sub>

## Quick start

```bash
git clone https://github.com/Altorbido/hedgehog.git && cd hedgehog
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

hedgehog serve            # dashboard at http://127.0.0.1:8000 with a demo account loaded
```

The demo and "try your CSV" pages work without an account. Sign up to keep data:

- **Agency** workspaces manage many clients. Each client has its own dashboards, and
  you can send a client an invite link so they log in and see their results (read-only:
  they see the plan you saved, they can't change settings or upload).
- **Business** workspaces are for one company planning its own budget, with no client list.
- Teammates join a workspace through an invite link from the owner.

Data lives in SQLite at `./hedgehog.db` by default. Configure with environment variables:

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./hedgehog.db` | Any SQLAlchemy URL; Postgres works too |
| `HEDGEHOG_SECRET_KEY` | random per process | Signs session cookies. **Set it** or everyone is logged out on restart |
| `HEDGEHOG_SECURE_COOKIES` | `0` | Set to `1` behind HTTPS |
| `HEDGEHOG_DEMO` | `1` | Load the synthetic demo account |

Migrations run on startup; `hedgehog db upgrade` runs them on their own.

Or from the terminal:

```bash
hedgehog demo --out demo.csv                     # write the synthetic demo data
hedgehog plan demo.csv --objective revenue       # recommend a split of the current budget
hedgehog plan meta.csv google.csv tiktok.csv --budget 5000 --objective conversions
hedgehog plan demo.csv --json                    # machine-readable output
```

## Getting your data out

Hedgehog needs **one row per campaign per day** with spend, conversions and (optionally)
conversion value. At least 14 days, ideally 60-120.

| Platform | Export | Columns it looks for |
|---|---|---|
| Meta Ads Manager | Reports → Breakdown → By time → **Day** | `Day`/`Reporting starts`, `Campaign name`, `Amount spent (…)`, `Purchases`/`Results`, `Purchases conversion value` |
| Google Ads | Campaigns report, segment by **Day** | `Day`, `Campaign`, `Cost`, `Conversions`, `Conv. value` |
| TikTok Ads Manager | Custom report, dimension **By Day** | `By Day`, `Campaign name`, `Cost`, `Conversions`, `Total Complete Payment Value` |
| Anything else | Generic CSV | `date`, `campaign`, `spend`, `conversions`, `revenue`, optional `platform` |

Report titles above the header, totals rows, currency symbols, thousands separators,
`--` placeholders, UTF-16 "Excel" exports and ad-set-level rows are all handled. Upload
several files at once to optimise across platforms.

## How it works

**1. Adstock.** Ads keep working after the day they run. Each campaign's spend is
transformed with normalised geometric adstock, `a[t] = (1-d)·x[t] + d·a[t-1]`, where the
decay `d` is picked from a grid per campaign. Normalising keeps a steady spend of `s`
at exactly `s`, so curves read directly in "daily spend" units.

**2. Response curves (pluggable).** Every registered model is fitted to adstocked spend
vs. daily response, and the lowest AIC wins. Both scores are shown in the UI.

| Model | Formula | Character |
|---|---|---|
| `hill` | `β · xᵅ / (xᵅ + kᵅ)` | Saturates at a ceiling `β`; S-shaped when `α > 1` |
| `log`  | `a · ln(1 + x/b)` | Diminishing returns, no ceiling. A simple baseline |

Adding a model means subclassing `ResponseCurve` and calling `register()`. See
[`src/hedgehog/models`](src/hedgehog/models).

**3. Allocation.** A greedy pass hands out budget in small increments to whichever
campaign gains the most from the next one. S-shaped curves can fool a greedy pass, so
SLSQP then refines both the greedy result and the current split, and the best wins.
Tests check the result against a brute-force grid search.

**4. Guardrails.** Media buyers don't 10× a campaign overnight, and a curve is only
trustworthy where there's data. By default each campaign stays within **50%-200%** of
its current spend and never goes more than **25% past the highest daily spend** it has
actually run at. The UI flags weak fits, flat spend histories and extrapolated plans.

## Project layout

```
src/hedgehog/
  ingest.py       platform CSV parsing → one normalised table
  adstock.py      carry-over transform
  models/         response-curve interface + Hill and log models
  fit.py          per-campaign model/decay selection
  allocate.py     budget optimiser + guardrails
  synthetic.py    demo data with known ground truth
  cli.py          `hedgehog demo | plan | serve | db upgrade`
  config.py, db.py  settings from the environment; SQLAlchemy engine + migrations
  accounts/       users, workspaces, clients, invites, dashboards; access rules
  migrations/     Alembic
  web/            FastAPI + HTMX + Plotly app: public demo, signed-in pages, JSON API (/docs)
tests/            pytest suite, including real-format export fixtures
```

## Development

```bash
pytest            # tests
ruff check .      # lint
hedgehog serve --reload
```

See [ROADMAP.md](ROADMAP.md) for what's next.

## Caveats

Hedgehog finds patterns in your own history. It can't tell correlation from causation:
if you only raise budgets when demand is already high, the curves will look rosier
than reality. Treat recommendations as a hypothesis, move budget in steps, and
validate with a holdout or lift test.

## License

MIT

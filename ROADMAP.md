# Roadmap

Rough priority order. Anything marked **(good first issue)** is self-contained.

## Platform: workspaces and connected accounts

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

- [x] **v0.2** Database (SQLAlchemy + Alembic), signup as an agency or a business, login,
      invites, client switcher, view-only client logins, custom CSV dashboards per client.
- [ ] **v0.2.x** Password reset by email, removing teammates and client logins,
      renaming/deleting dashboards, an audit log of plan changes.
- [ ] **v0.3** Meta Marketing API connector: OAuth, ad-account picker, daily sync.
- [ ] **v0.4** Google Ads API connector.
- [ ] **v0.5** TikTok Marketing API connector.

## Next up

- [ ] **Uncertainty bands.** Bootstrap the curve fits (resample days, refit) and show a
      shaded band on each response curve plus a range on the predicted lift. Campaigns
      with wide bands should get smaller budget moves.
- [ ] **Day-of-week and seasonality controls.** Today a strong Saturday reads as
      "spend worked". Add day-of-week dummies and an optional account-level trend term.
- [ ] **Plan history.** Dashboards now persist their data and settings; next, keep each
      saved plan so it can be compared with what actually happened.
- [ ] **Column-mapping UI** for exports that don't auto-detect. Let the user pick
      the date / campaign / spend / conversions / revenue columns. **(good first issue)**
- [ ] **Currency detection and formatting** from headers like `Amount spent (EUR)`.
      **(good first issue)**

## Modelling

- [ ] Bayesian Hill fit (PyMC or NumPyro) with informative priors on `alpha` and decay,
      as an optional `hedgehog[bayes]` extra.
- [ ] Weibull and delayed adstock variants as additional pluggable transforms.
- [ ] Global optimiser for the allocator (multi-start or a convex relaxation). The
      current greedy + SLSQP polish is a local method.
- [ ] Hold-out validation: fit on the first 80% of days, score on the last 20%, and
      report that alongside AIC.
- [ ] Campaign grouping: optimise at campaign, platform or custom-label level.

## Data sources

- [ ] Shopify / GA4 revenue join, to optimise on first-party revenue instead of
      platform-attributed revenue.

## Product

- [ ] Weekly "budget memo" export (PDF/Markdown) with the plan and its reasoning.
- [ ] Gradual rollout planner: split a big reallocation into weekly steps.
- [ ] Docker image and a one-click deploy.
- [ ] European number formats (`1.234,56`) in ingest. **(good first issue)**

## Done

- [x] v0.1: CSV ingest for Meta / Google / TikTok / generic, adstock, Hill + log
      models with AIC selection, greedy + SLSQP allocator with guardrails, synthetic
      demo data, FastAPI + HTMX dashboard, JSON API, CLI.
- [x] Dashboard redesign: sidebar controls, campaign detail drawer, light/dark toggle,
      dedicated upload screen with per-platform export instructions.

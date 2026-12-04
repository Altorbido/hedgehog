# Architecture: workspaces, clients and connected ad accounts

Status: **planned** (v0.2-v0.4). v0.1 is a single-user local tool with in-memory data.

## Goals

1. Two kinds of workspace:
   - **Agency**: an agency owner (and team) manages many **clients**. Each client
     gets a login that shows only their own results.
   - **Business**: someone running their own company uses Hedgehog for themselves.
     There are no clients and no client switcher; they land straight on their own dashboards.
2. **Connected dashboards** built from live Meta / Google / TikTok data, synced daily.
3. **Custom dashboards**: you create one and upload CSV results into it. They are
   deliberately independent of connected accounts and are never merged with API data.
4. Everything stays private to its workspace, and client logins stay inside their own client.

## Data model

```
Workspace (kind: agency | business, name)
├── Membership (user, role: owner | member)            agency staff / business owner
├── Client (name)                                      a business workspace has exactly one,
│   │                                                  created automatically and never shown
│   ├── ClientAccess (user)                            client logins: view only
│   ├── AdConnection (platform, external_account_id,   one per linked ad account
│   │                 encrypted token, status, last_synced_at)
│   │   └── DailyMetric (date, campaign, spend, conversions, revenue)
│   └── Dashboard (kind: connected | custom, name, settings: objective, budget, limits)
│       └── for custom: Upload (filename, platform, rows) → DailyMetric rows owned by the dashboard
User (email, password_hash, name)
Invite (workspace, client?, role, token, expires_at)
```

Modelling a business as a workspace with a single hidden client means every query,
permission check and page has **one** code path. The UI just hides the client layer
when `workspace.kind == "business"`.

`DailyMetric` has the same columns as `hedgehog.ingest.COLUMNS`, so fitting and
allocation (`fit.py`, `allocate.py`) work unchanged on connected and custom data.

## Roles

| Role | Sees | Can do |
|---|---|---|
| Agency owner | All clients | Everything, including inviting staff and clients and billing (later) |
| Agency member | All clients | Connect accounts, upload CSVs, run plans |
| Client user | Their client only | View dashboards and plans (read-only) |
| Business owner | Their business | Everything for their own business |

Authorization is enforced in one dependency (`require_client_access(user, client_id,
write=...)`) used by every route. It's never left to templates.

## Accounts and signup

- `/signup`: choose **"I run an agency"** or **"It's my own business"**, which creates
  the workspace and its owner.
- Agency owners invite teammates and clients by single-use, expiring invite links.
- Passwords hashed with Argon2. Session cookie is HttpOnly, Secure and SameSite=Lax,
  with CSRF tokens on forms and a rate limit on login.

## Connectors

```python
class Connector(Protocol):
    platform: str
    def authorize_url(self, state: str) -> str: ...
    def exchange_code(self, code: str) -> Credentials: ...
    def list_ad_accounts(self, creds: Credentials) -> list[AdAccount]: ...
    def fetch_daily(self, creds, account_id: str, start: date, end: date) -> pd.DataFrame: ...
```

`fetch_daily` returns the normalised ingest schema. Order of delivery:

1. **Meta Marketing API**: OAuth through Facebook Login, `ads_read`, Insights API
   with `level=campaign, time_increment=1`. Accounts in the app owner's Business
   Manager work under standard access. Other businesses' accounts need Meta app review.
2. **Google Ads API**: OAuth plus a developer token (applied for separately), GAQL
   `segments.date` campaign report.
3. **TikTok Marketing API**: OAuth through TikTok for Business, integrated report by day.

Tokens are encrypted at rest (Fernet, key from `HEDGEHOG_SECRET_KEY`). App IDs and
secrets come from environment variables and are never committed.

## Sync

A background job pulls yesterday's numbers (plus a 7-day look-back, because
platforms restate conversions) for every active connection and upserts by
`(connection, date, campaign)`. The first sync after connecting backfills 180 days.
v0.3 uses an in-process scheduler; a proper worker queue comes once Hedgehog is hosted.

## Storage

SQLAlchemy 2.0 + Alembic migrations. SQLite by default (`sqlite:///hedgehog.db`);
`DATABASE_URL=postgresql://…` switches to Postgres with no code changes.

## Delivery plan

| Version | Scope |
|---|---|
| v0.2 | Database, signup (agency / business), login, invites, client switcher, client view-only logins, custom CSV dashboards per client |
| v0.3 | Meta connector: OAuth, account picker, daily sync, connected dashboards |
| v0.4 | Google Ads connector |
| v0.5 | TikTok connector |

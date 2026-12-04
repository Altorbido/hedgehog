"""Workspaces, logins, invites and who can see what."""

import re

import pytest
from sqlalchemy import inspect

from hedgehog.db import Database
from hedgehog.synthetic import generate
from hedgehog.web import routes_auth
from tests.conftest import Browser, csv_bytes

PASSWORD = "correct horse battery"
_INVITE = re.compile(r'value="(http://testserver/invite/[^"]+)"')


def signup(b: Browser, kind="agency", email="owner@agency.test", name="Ada",
           workspace="Northwind Media"):
    r = b.submit("/signup", {"kind": kind, "workspace_name": workspace, "name": name,
                             "email": email, "password": PASSWORD})
    assert r.status_code == 303, r.text
    return r


def add_client(b: Browser, name="Acme Shoes") -> int:
    r = b.submit("/clients", {"name": name})
    assert r.status_code == 303
    return int(r.headers["location"].rsplit("/", 1)[-1])


def add_dashboard(b: Browser, client_id: int, df=None, name="Paid social") -> int:
    r = b.submit(f"/c/{client_id}/dashboards", {"name": name})
    assert r.status_code == 303
    dash_id = int(r.headers["location"].split("/")[2])
    df = generate(n_days=90) if df is None else df
    files = [("files", ("export.csv", csv_bytes(df), "text/csv"))]
    r = b.post(f"/dash/{dash_id}/upload", files=files,
               data={"platform": "generic", "csrf_token": b.csrf()}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return dash_id


def invite_link(b: Browser, url: str, page: str) -> str:
    assert b.submit(url).status_code == 303
    m = _INVITE.search(b.get(page).text)
    assert m, "invite link should be shown once after creating it"
    return m.group(1).replace("http://testserver", "")


def accept(b: Browser, link: str, email: str, name="Bea"):
    r = b.submit(link, {"name": name, "email": email, "password": PASSWORD})
    assert r.status_code == 303, r.text
    return r


# ---------------------------------------------------------------- signup & login

def test_theme_switch_only_when_signed_in(browser):
    for path in ("/", "/d/demo", "/login"):
        page = browser.get(path).text
        assert "data-theme-toggle" not in page
        assert 'dataset.theme = "light"' in page  # public pages are always light
    signup(browser)
    assert "data-theme-toggle" in browser.get("/clients").text


def test_agency_signup_lands_on_clients(browser):
    signup(browser)
    assert browser.get("/", follow_redirects=False).headers["location"] == "/app"
    r = browser.get("/app", follow_redirects=False)
    assert r.headers["location"] == "/clients"
    page = browser.get("/clients").text
    assert "Northwind Media" in page and "Add your first client" in page


def test_business_signup_skips_the_client_list(browser):
    signup(browser, kind="business", workspace="Bloom Bakery", email="me@bloom.test")
    r = browser.get("/app", follow_redirects=False)
    assert re.fullmatch(r"/c/\d+", r.headers["location"])
    page = browser.get(r.headers["location"]).text
    assert "Dashboards" in page
    assert "Client logins" not in page  # nobody to invite
    assert browser.submit("/clients", {"name": "x"}).status_code == 403


def test_signup_validation(browser):
    r = browser.submit("/signup", {"kind": "agency", "workspace_name": "X", "name": "A",
                                   "email": "a@x.test", "password": "short"})
    assert r.status_code == 400 and "at least 10" in r.text
    signup(browser, email="taken@x.test")
    other = Browser(browser.app)
    r = other.submit("/signup", {"kind": "agency", "workspace_name": "Y", "name": "B",
                                 "email": "TAKEN@x.test", "password": PASSWORD})
    assert r.status_code == 400 and "already exists" in r.text


def test_login_logout(browser, app):
    signup(browser, email="lo@x.test")
    assert browser.submit("/logout").status_code == 303
    assert browser.get("/clients", follow_redirects=False).headers["location"] == "/login"

    r = browser.submit("/login", {"email": "lo@x.test", "password": "wrong password!"})
    assert r.status_code == 400 and "don&#39;t match" in r.text
    r = browser.submit("/login", {"email": " LO@x.test ", "password": PASSWORD})
    assert r.status_code == 303
    assert browser.get("/clients").status_code == 200


def test_logout_needs_csrf(browser):
    signup(browser, email="csrf@x.test")
    assert browser.post("/logout").status_code == 403
    assert browser.get("/clients").status_code == 200


def test_login_rate_limit(browser, monkeypatch):
    monkeypatch.setattr(routes_auth, "limiter", routes_auth.LoginLimiter(attempts=3))
    signup(browser, email="rl@x.test")
    browser.submit("/logout")
    for _ in range(3):
        browser.submit("/login", {"email": "rl@x.test", "password": "nope nope nope"})
    r = browser.submit("/login", {"email": "rl@x.test", "password": PASSWORD})
    assert r.status_code == 429


def test_htmx_requests_get_hx_redirect(browser):
    r = browser.post("/dash/1/plan", headers={"HX-Request": "true",
                                              "X-CSRF-Token": browser.csrf()})
    assert r.status_code == 401
    assert r.headers["HX-Redirect"] == "/login"


# ---------------------------------------------------------------- dashboards

def test_custom_dashboard_upload_and_plan(browser):
    signup(browser)
    client_id = add_client(browser)
    dash_id = add_dashboard(browser, client_id)

    page = browser.get(f"/dash/{dash_id}").text
    assert "Paid social" in page and "Acme Shoes" in page
    r = browser.submit(f"/dash/{dash_id}/plan", {"objective": "conversions",
                                                 "budget": "2,500", "min_pct": "60",
                                                 "max_pct": "180"})
    assert r.status_code == 200 and "Where the budget goes" in r.text
    assert f'hx-get="/dash/{dash_id}/campaign"' in r.text

    # Settings are saved with the dashboard.
    page = browser.get(f"/dash/{dash_id}").text
    assert 'value="2500"' in page and 'value="60"' in page
    assert 'value="conversions" checked' in page


def test_reupload_replaces_overlapping_days(browser, app):
    signup(browser)
    client_id = add_client(browser)
    dash_id = add_dashboard(browser, client_id, generate(n_days=60))
    files = [("files", ("again.csv", csv_bytes(generate(n_days=90)), "text/csv"))]
    browser.post(f"/dash/{dash_id}/upload", files=files,
                 data={"platform": "generic", "csrf_token": browser.csrf()})
    page = browser.get(f"/c/{client_id}").text
    assert f"{90 * 6:,} rows" in page  # 6 campaigns x 90 days, no duplicates


def test_empty_dashboard_prompts_for_upload(browser):
    signup(browser)
    client_id = add_client(browser)
    r = browser.submit(f"/c/{client_id}/dashboards", {"name": "Empty"})
    dash_id = int(r.headers["location"].split("/")[2])
    page = browser.get(f"/dash/{dash_id}").text
    assert "No results yet" in page and 'id="controls"' not in page


# ---------------------------------------------------------------- client logins

def test_client_login_is_read_only(browser, app):
    signup(browser)
    client_id = add_client(browser)
    dash_id = add_dashboard(browser, client_id)
    browser.submit(f"/dash/{dash_id}/plan", {"objective": "conversions", "budget": "2000"})
    link = invite_link(browser, f"/c/{client_id}/invites", f"/c/{client_id}")

    viewer = Browser(app)
    accept(viewer, link, "cmo@acme.test")
    assert viewer.get("/app", follow_redirects=False).headers["location"] == f"/c/{client_id}"
    page = viewer.get(f"/dash/{dash_id}").text
    assert "<fieldset disabled>" in page and "Your agency sets these" in page

    # Viewers always get the saved plan, whatever they send.
    r = viewer.submit(f"/dash/{dash_id}/plan", {"objective": "revenue", "budget": "9999"})
    assert "Next conversion costs" in r.text and "2,000" in r.text

    assert viewer.submit(f"/c/{client_id}/dashboards", {"name": "x"}).status_code == 403
    assert viewer.submit(f"/c/{client_id}/invites").status_code == 403
    assert viewer.get(f"/dash/{dash_id}/upload").status_code == 403
    assert viewer.get("/team").status_code == 404

    # The agency sees the new login on the client page.
    assert "cmo@acme.test" in browser.get(f"/c/{client_id}").text


def test_viewer_of_conversions_only_dashboard(browser, app):
    signup(browser)
    client_id = add_client(browser)
    dash_id = add_dashboard(browser, client_id, generate(n_days=90).assign(revenue=0.0))
    link = invite_link(browser, f"/c/{client_id}/invites", f"/c/{client_id}")
    viewer = Browser(app)
    accept(viewer, link, "lead@acme.test")
    r = viewer.submit(f"/dash/{dash_id}/plan", {})
    assert r.status_code == 200 and "Next conversion costs" in r.text


def test_viewer_sees_only_their_client(browser, app):
    signup(browser)
    acme = add_client(browser, "Acme Shoes")
    other = add_client(browser, "Globex")
    other_dash = add_dashboard(browser, other)
    link = invite_link(browser, f"/c/{acme}/invites", f"/c/{acme}")
    viewer = Browser(app)
    accept(viewer, link, "v@acme.test")
    assert viewer.get(f"/c/{other}").status_code == 404
    assert viewer.get(f"/dash/{other_dash}").status_code == 404
    assert "Globex" not in viewer.get("/clients").text


def test_invites_work_once(browser, app):
    signup(browser)
    client_id = add_client(browser)
    link = invite_link(browser, f"/c/{client_id}/invites", f"/c/{client_id}")
    accept(Browser(app), link, "first@acme.test")
    again = Browser(app)
    assert again.get(link).status_code == 404
    r = again.submit(link, {"name": "x", "email": "second@acme.test", "password": PASSWORD})
    assert r.status_code == 404
    assert again.get("/invite/not-a-token").status_code == 404


# ---------------------------------------------------------------- team & isolation

def test_teammate_can_work_on_clients(browser, app):
    signup(browser)
    client_id = add_client(browser)
    link = invite_link(browser, "/team/invites", "/team")
    mate = Browser(app)
    accept(mate, link, "mate@agency.test", name="Cy")
    assert "Acme Shoes" in mate.get("/clients").text
    assert add_dashboard(mate, client_id)
    assert mate.submit("/team/invites").status_code == 403  # only the owner invites
    assert "mate@agency.test" in browser.get("/team").text


def test_workspaces_are_isolated(browser, app):
    signup(browser)
    client_id = add_client(browser)
    dash_id = add_dashboard(browser, client_id)

    rival = Browser(app)
    signup(rival, email="boss@rival.test", workspace="Rival")
    assert rival.get(f"/c/{client_id}").status_code == 404
    assert rival.get(f"/dash/{dash_id}").status_code == 404
    assert rival.submit(f"/dash/{dash_id}/plan", {}).status_code == 404
    assert rival.get(f"/dash/{dash_id}/export.csv").status_code == 404
    assert rival.submit(f"/c/{client_id}/invites").status_code == 404
    assert "Acme Shoes" not in rival.get("/clients").text


@pytest.mark.parametrize("path", ["/clients", "/team", "/c/1", "/dash/1"])
def test_pages_need_login(browser, path):
    r = browser.get(path, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"


# ---------------------------------------------------------------- database

def test_migrations_build_the_schema(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'h.db'}")
    db.migrate()
    db.migrate()  # idempotent
    tables = set(inspect(db.engine).get_table_names())
    assert {"users", "workspaces", "memberships", "clients", "client_access", "invites",
            "dashboards", "uploads", "daily_metrics", "alembic_version"} <= tables

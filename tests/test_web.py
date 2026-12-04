import io

import pytest
from fastapi.testclient import TestClient

from hedgehog.synthetic import generate
from hedgehog.web.app import create_app
from tests.conftest import FIXTURES


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def demo_csv_bytes(**kwargs) -> bytes:
    df = generate(**kwargs)
    buf = io.StringIO()
    df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_csv(buf, index=False)
    return buf.getvalue().encode()


def test_root_redirects_to_demo(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/d/demo"


def test_demo_page_renders(client):
    r = client.get("/d/demo")
    assert r.status_code == 200
    assert "Demo account" in r.text
    assert 'hx-post="/d/demo/plan"' in r.text


def test_plan_partial(client):
    r = client.post("/d/demo/plan", data={"objective": "revenue", "budget": "",
                                          "min_pct": "50", "max_pct": "200"})
    assert r.status_code == 200
    assert "Where the budget goes" in r.text
    assert "Next $1 returns" in r.text
    assert 'id="chart-data"' in r.text


def test_plan_partial_shows_validation_errors(client):
    r = client.post("/d/demo/plan", data={"objective": "revenue", "budget": "-5",
                                          "min_pct": "50", "max_pct": "200"})
    assert r.status_code == 200
    assert "negative" in r.text


def test_upload_then_api_plan(client):
    files = [("files", ("demo.csv", demo_csv_bytes(seed=3), "text/csv"))]
    r = client.post("/upload", files=files, data={"platform": "generic"},
                    follow_redirects=False)
    assert r.status_code == 303
    ds_id = r.headers["location"].rsplit("/", 1)[-1]

    r = client.get(f"/api/datasets/{ds_id}/plan", params={"objective": "conversions",
                                                         "budget": 3000})
    assert r.status_code == 200
    body = r.json()
    assert body["objective"] == "conversions"
    assert sum(c["recommended_spend"] for c in body["campaigns"]) == pytest.approx(3000, rel=1e-3)


def test_bad_upload_shows_error(client):
    files = [("files", ("junk.csv", b"hello,world\n1,2\n", "text/csv"))]
    r = client.post("/upload", files=files)
    assert r.status_code == 400
    assert "header row" in r.text


def test_api_upload_multiple_platforms(client):
    files = [("files", (name, (FIXTURES / name).read_bytes(), "text/csv"))
             for name in ("google_ads.csv", "meta_ads.csv")]
    r = client.post("/api/datasets", files=files)
    assert r.status_code == 200
    assert {s["platform"] for s in r.json()["sources"]} == {"Google", "Meta"}


def test_export_csv(client):
    r = client.get("/d/demo/export.csv", params={"objective": "revenue"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert r.text.splitlines()[0].startswith("platform,campaign,model")


def test_upload_screen_has_platform_instructions(client):
    r = client.get("/upload")
    assert r.status_code == 200
    for name in ("Meta Ads Manager", "Google Ads", "TikTok Ads Manager", "Any other source"):
        assert name in r.text


def test_campaign_drawer(client):
    r = client.get("/d/demo/campaign", params={
        "platform": "TikTok", "campaign": "Spark Ads - UGC", "objective": "revenue"})
    assert r.status_code == 200
    assert 'id="drawer-title"' in r.text
    assert "Spark Ads - UGC" in r.text
    assert 'id="drawer-data"' in r.text


def test_campaign_drawer_escapes_names(client):
    r = client.get("/d/demo/campaign", params={"platform": "Meta", "campaign": "<script>"})
    assert r.status_code == 404


def test_plan_rows_open_the_drawer(client):
    r = client.post("/d/demo/plan", data={"objective": "conversions"})
    assert 'hx-get="/d/demo/campaign"' in r.text
    assert "Next conversion costs" in r.text


def test_missing_dataset_404(client):
    assert client.get("/d/nope").status_code == 404
    assert client.get("/api/datasets/nope/plan").status_code == 404

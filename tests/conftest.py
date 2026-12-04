import io
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hedgehog.config import Settings
from hedgehog.fit import fit_dataset
from hedgehog.synthetic import generate
from hedgehog.web.app import create_app

FIXTURES = Path(__file__).parent / "fixtures"
_CSRF = re.compile(r'"X-CSRF-Token": "([^"]+)"')


@pytest.fixture(scope="session")
def demo_df():
    return generate()


@pytest.fixture(scope="session")
def demo_report(demo_df):
    return fit_dataset(demo_df, "revenue")


def make_app():
    """A fresh app on its own in-memory database."""
    return create_app(Settings(database_url="sqlite://", secret_key="test-secret", demo=True))


class Browser(TestClient):
    """A test client that reads and sends the CSRF token like the real pages do."""

    def csrf(self) -> str:
        m = _CSRF.search(self.get("/d/demo").text)
        assert m, "page should carry a CSRF token"
        return m.group(1)

    def submit(self, url: str, data: dict | None = None, **kwargs):
        data = {**(data or {}), "csrf_token": self.csrf()}
        kwargs.setdefault("follow_redirects", False)
        return self.post(url, data=data, **kwargs)


@pytest.fixture
def app():
    return make_app()


@pytest.fixture
def browser(app):
    return Browser(app)


def new_browser(app) -> Browser:
    return Browser(app)


def csv_bytes(df) -> bytes:
    buf = io.StringIO()
    df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_csv(buf, index=False)
    return buf.getvalue().encode()

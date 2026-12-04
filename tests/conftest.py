from pathlib import Path

import pytest

from hedgehog.fit import fit_dataset
from hedgehog.synthetic import generate

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def demo_df():
    return generate()


@pytest.fixture(scope="session")
def demo_report(demo_df):
    return fit_dataset(demo_df, "revenue")

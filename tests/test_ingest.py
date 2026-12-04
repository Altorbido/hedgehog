import pandas as pd
import pytest

from hedgehog.ingest import IngestError, combine, load_csv, to_number
from tests.conftest import FIXTURES


def test_google_export_skips_title_rows_and_totals():
    res = load_csv(FIXTURES / "google_ads.csv")
    df = res.df
    assert res.sources[0].platform == "Google"
    assert set(df["campaign"]) == {"Search - Brand", "Search - Generic"}
    assert len(df) == 4  # totals row dropped
    brand = df[(df["campaign"] == "Search - Brand") & (df["date"] == "2026-07-01")].iloc[0]
    assert brand["spend"] == pytest.approx(312.40)
    assert brand["revenue"] == pytest.approx(2170.0)
    generic_day2 = df[(df["campaign"] == "Search - Generic") & (df["date"] == "2026-07-02")]
    assert generic_day2["conversions"].iloc[0] == 0  # "--" means none


def test_meta_export_sums_ad_sets_and_parses_currency():
    res = load_csv(FIXTURES / "meta_ads.csv")
    df = res.df
    assert res.sources[0].platform == "Meta"
    assert res.sources[0].columns_used["spend"] == "Amount spent (USD)"
    day1 = df[(df["campaign"] == "Prospecting - Broad") & (df["date"] == "2026-07-01")].iloc[0]
    assert day1["spend"] == pytest.approx(1180.55)
    assert day1["conversions"] == 38
    retarget = df[df["campaign"] == "Retargeting - 7d"].iloc[0]
    assert retarget["spend"] == pytest.approx(401.10)
    assert retarget["revenue"] == pytest.approx(1258.0)


def test_tiktok_export_is_detected():
    res = load_csv(FIXTURES / "tiktok_ads.csv")
    assert res.sources[0].platform == "TikTok"
    assert res.df["revenue"].sum() == pytest.approx(1221.30)


def test_generic_csv_keeps_its_platform_column_and_blank_revenue_is_zero():
    df = load_csv(FIXTURES / "generic.csv").df
    assert set(df["platform"]) == {"Pinterest", "Snapchat"}
    assert df.loc[df["platform"] == "Snapchat", "revenue"].iloc[0] == 0


def test_utf16_tab_separated_export():
    text = "Day\tCampaign\tCost\tConversions\tConv. value\n2026-07-01\tBrand\t10.5\t2\t40\n"
    res = load_csv(text.encode("utf-16"), filename="excel.csv")
    assert res.df["spend"].iloc[0] == pytest.approx(10.5)


def test_combine_merges_platforms():
    merged = combine(load_csv(FIXTURES / f) for f in
                     ("google_ads.csv", "meta_ads.csv", "tiktok_ads.csv"))
    assert set(merged.df["platform"]) == {"Google", "Meta", "TikTok"}
    assert merged.has_revenue
    assert len(merged.sources) == 3


def test_missing_header_gives_a_useful_error():
    with pytest.raises(IngestError, match="header row"):
        load_csv(b"foo,bar\n1,2\n")


def test_missing_conversions_column_names_what_was_found():
    with pytest.raises(IngestError, match="conversions") as exc:
        load_csv(b"date,campaign,spend\n2026-07-01,A,10\n")
    assert "Found: date, campaign, spend" in str(exc.value)


def test_unknown_platform():
    with pytest.raises(IngestError, match="Unknown platform"):
        load_csv(FIXTURES / "generic.csv", platform="myspace")


def test_to_number_handles_export_formats():
    s = pd.Series(["$1,204.50", "12%", "--", "", "-3.5", "n/a"])
    assert to_number(s).tolist() == [1204.5, 12.0, 0.0, 0.0, -3.5, 0.0]

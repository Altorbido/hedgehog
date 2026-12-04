"""Read ad-platform CSV exports into one normalised table.

Every source ends up with the same columns:

    date (datetime64) | platform | campaign | spend | conversions | revenue

Platform exports are messy: Google Ads puts report titles above the header and
a totals row at the bottom, Meta suffixes the spend column with a currency,
"Excel" downloads are UTF-16 and tab-separated, and numbers arrive as
``"1,204.50"`` or ``"--"``. This module handles those cases and fails with a
message that says which column it couldn't find.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUMNS = ("date", "platform", "campaign", "spend", "conversions", "revenue")
HEADER_SCAN_LINES = 30


class IngestError(ValueError):
    """The file couldn't be understood as an ad-platform export."""


@dataclass(frozen=True)
class PlatformSpec:
    """Column aliases for one export format. A trailing ``*`` matches as a prefix."""

    key: str
    label: str
    date: tuple[str, ...]
    campaign: tuple[str, ...]
    spend: tuple[str, ...]
    conversions: tuple[str, ...]
    revenue: tuple[str, ...]
    signature: tuple[str, ...]  # columns that point to this platform during auto-detection


META = PlatformSpec(
    key="meta",
    label="Meta",
    date=("day", "reporting starts", "date"),
    campaign=("campaign name", "campaign"),
    spend=("amount spent*",),
    conversions=("purchases", "website purchases", "leads", "results", "conversions"),
    revenue=(
        "purchases conversion value",
        "website purchases conversion value",
        "purchase conversion value",
        "conversion value",
    ),
    signature=("amount spent*", "reporting starts", "reporting ends", "results", "reach",
               "frequency", "result type"),
)

GOOGLE = PlatformSpec(
    key="google",
    label="Google",
    date=("day", "date"),
    campaign=("campaign",),
    spend=("cost",),
    conversions=("conversions", "all conv."),
    revenue=("conv. value", "conversion value", "total conv. value", "all conv. value"),
    signature=("conv. value", "cost / conv.", "impr.", "interactions", "avg. cpc",
               "campaign status", "conv. rate"),
)

TIKTOK = PlatformSpec(
    key="tiktok",
    label="TikTok",
    date=("by day", "stat time day", "date"),
    campaign=("campaign name", "campaign"),
    spend=("cost", "total cost"),
    conversions=("conversions", "complete payment", "purchases", "total purchase"),
    revenue=("total complete payment value", "complete payment value",
             "total purchase value", "purchase value"),
    signature=("by day", "stat time day", "complete payment", "total complete payment value",
               "cost per conversion", "conversion rate (cvr)"),
)

GENERIC = PlatformSpec(
    key="generic",
    label="Other",
    date=("date", "day"),
    campaign=("campaign", "campaign name", "campaign_name"),
    spend=("spend", "cost", "amount spent*", "amount_spent"),
    conversions=("conversions", "purchases", "results", "leads", "orders"),
    revenue=("revenue", "conversion value", "conv. value", "value", "sales"),
    signature=(),
)

SPECS: dict[str, PlatformSpec] = {s.key: s for s in (META, GOOGLE, TIKTOK, GENERIC)}
_PLATFORM_COLUMN = ("platform", "channel", "source")


@dataclass(frozen=True)
class SourceInfo:
    filename: str
    platform: str
    rows: int
    campaigns: int
    columns_used: dict[str, str]


@dataclass(frozen=True)
class IngestResult:
    df: pd.DataFrame
    sources: tuple[SourceInfo, ...]

    @property
    def has_revenue(self) -> bool:
        return bool(self.df["revenue"].sum() > 0)


def _norm(header: str) -> str:
    return re.sub(r"\s+", " ", header.replace("﻿", "")).strip().lower()


def _matches(norm_header: str, alias: str) -> bool:
    if alias.endswith("*"):
        return norm_header.startswith(alias[:-1])
    return norm_header == alias


def _find(headers: list[str], aliases: Iterable[str]) -> str | None:
    """First header matching the highest-priority alias."""
    normed = [(_norm(h), h) for h in headers]
    for alias in aliases:
        for n, original in normed:
            if _matches(n, alias):
                return original
    return None


_ANY_DATE = {a for s in SPECS.values() for a in s.date}
_ANY_SPEND = {a for s in SPECS.values() for a in s.spend}


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _split(line: str) -> tuple[list[str], str]:
    delim = "\t" if line.count("\t") > line.count(",") else ","
    return next(csv.reader([line], delimiter=delim), []), delim


def read_table(text: str) -> pd.DataFrame:
    """Find the real header row (skipping report titles) and parse the table as strings."""
    lines = text.splitlines()
    for i, line in enumerate(lines[:HEADER_SCAN_LINES]):
        if not line.strip():
            continue
        cells, delim = _split(line)
        normed = [_norm(c) for c in cells]
        has_date = any(_matches(c, a) for c in normed for a in _ANY_DATE)
        has_spend = any(_matches(c, a) for c in normed for a in _ANY_SPEND)
        if has_date and has_spend:
            return pd.read_csv(
                io.StringIO("\n".join(lines[i:])),
                sep=delim,
                dtype=str,
                keep_default_na=False,
                skip_blank_lines=True,
            )
    raise IngestError(
        "Couldn't find a header row with a date column and a spend/cost column. "
        "Export with a daily breakdown (e.g. 'Day' in Meta/Google, 'By Day' in TikTok)."
    )


def detect_platform(headers: list[str]) -> PlatformSpec:
    """Pick the export format whose signature columns best match the headers."""
    normed = [_norm(h) for h in headers]
    best, best_score = GENERIC, 0
    for spec in (META, GOOGLE, TIKTOK):
        score = sum(any(_matches(h, a) for h in normed) for a in spec.signature)
        if score > best_score:
            best, best_score = spec, score
    return best


def to_number(values: pd.Series) -> pd.Series:
    """Parse ``"$1,204.50"``, ``"12%"``, ``"--"`` and blanks into floats (blanks → 0)."""
    cleaned = (
        values.astype(str)
        .str.strip()
        .str.replace(r"^(--|-|n/a|none|null)$", "0", regex=True, case=False)
        .str.replace(r"[^\d.\-eE]", "", regex=True)
        .replace("", "0")
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)


def normalise(raw: pd.DataFrame, spec: PlatformSpec) -> tuple[pd.DataFrame, dict[str, str]]:
    headers = list(raw.columns)
    used: dict[str, str] = {}
    for field in ("date", "campaign", "spend", "conversions"):
        col = _find(headers, getattr(spec, field))
        if col is None:
            raise IngestError(
                f"Couldn't find a {field} column for a {spec.label} export. "
                f"Looked for: {', '.join(getattr(spec, field))}. Found: {', '.join(headers)}."
            )
        used[field] = col
    revenue_col = _find(headers, spec.revenue)
    if revenue_col:
        used["revenue"] = revenue_col

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[used["date"]].str.strip(), errors="coerce", format="mixed"),
            "campaign": raw[used["campaign"]].astype(str).str.strip(),
            "spend": to_number(raw[used["spend"]]),
            "conversions": to_number(raw[used["conversions"]]),
            "revenue": to_number(raw[revenue_col]) if revenue_col else 0.0,
        }
    )
    platform_col = _find(headers, _PLATFORM_COLUMN) if spec is GENERIC else None
    if platform_col:
        used["platform"] = platform_col
        out["platform"] = raw[platform_col].astype(str).str.strip().replace("", spec.label)
    else:
        out["platform"] = spec.label

    # Drops totals/summary rows (no parseable date) and blank campaign names.
    out = out.loc[out["date"].notna() & (out["campaign"] != "")].copy()
    if out.empty:
        raise IngestError("No rows with a valid date and campaign name.")
    out["date"] = out["date"].dt.normalize()
    # Exports at ad-set or ad level have many rows per campaign per day.
    out = out.groupby(["date", "platform", "campaign"], as_index=False)[
        ["spend", "conversions", "revenue"]
    ].sum()
    return out[list(COLUMNS)], used


def load_csv(
    source: bytes | str | Path, *, platform: str = "auto", filename: str | None = None
) -> IngestResult:
    """Load one export. ``platform`` is ``"auto"`` or a key of :data:`SPECS`."""
    if isinstance(source, Path):
        filename = filename or source.name
        data = source.read_bytes()
    elif isinstance(source, str):
        data = source.encode("utf-8")
    else:
        data = source
    filename = filename or "upload.csv"

    raw = read_table(_decode(data))
    if platform == "auto":
        spec = detect_platform(list(raw.columns))
    elif platform in SPECS:
        spec = SPECS[platform]
    else:
        raise IngestError(f"Unknown platform {platform!r}; use one of auto, {', '.join(SPECS)}.")
    try:
        df, used = normalise(raw, spec)
    except IngestError as exc:
        raise IngestError(f"{filename}: {exc}") from exc
    info = SourceInfo(filename, spec.label, len(df), df["campaign"].nunique(), used)
    return IngestResult(df=df, sources=(info,))


def combine(results: Iterable[IngestResult]) -> IngestResult:
    """Merge several exports (e.g. Meta + Google + TikTok) into one dataset."""
    results = list(results)
    if not results:
        raise IngestError("No files to combine.")
    df = pd.concat([r.df for r in results], ignore_index=True)
    df = df.groupby(["date", "platform", "campaign"], as_index=False)[
        ["spend", "conversions", "revenue"]
    ].sum()
    sources = tuple(s for r in results for s in r.sources)
    return IngestResult(df=df[list(COLUMNS)].sort_values(["platform", "campaign", "date"]),
                        sources=sources)

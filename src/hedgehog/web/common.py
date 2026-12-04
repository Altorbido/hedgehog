"""Shared web helpers: rendering, CSRF, sessions, plan building and view models."""

from __future__ import annotations

import hashlib
import io
import math
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from sqlalchemy.orm import Session

from hedgehog import __version__
from hedgehog.accounts.service import Context, load_context
from hedgehog.allocate import Allocation, Plan, allocate, efficiency, marginal_efficiency
from hedgehog.fit import OBJECTIVES, FitReport, Objective, fit_dataset
from hedgehog.ingest import IngestError, IngestResult, combine, load_csv

HERE = Path(__file__).parent
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
CURVE_POINTS = 60

templates = Jinja2Templates(directory=HERE / "templates")
templates.env.globals["version"] = __version__


def _asset_version() -> str:
    """Short content hash of the static files, appended to their URLs so browsers
    fetch the new CSS/JS after an update instead of using a cached copy."""
    digest = hashlib.sha256()
    for name in ("app.css", "app.js"):
        digest.update((HERE / "static" / name).read_bytes())
    return digest.hexdigest()[:10]


templates.env.globals["asset_version"] = _asset_version()


# ---------------------------------------------------------------- sessions & CSRF

def csrf_token(request: Request) -> str:
    token = request.session.get("csrf")
    if not token:
        token = request.session["csrf"] = secrets.token_urlsafe(32)
    return token


async def verify_csrf(request: Request) -> None:
    """Dependency for every state-changing form/HTMX POST."""
    expected = request.session.get("csrf")
    sent = request.headers.get("x-csrf-token")
    if sent is None:
        form = await request.form()  # Starlette caches this, so routes can read it again
        sent = form.get("csrf_token")
    if not expected or not isinstance(sent, str) or not secrets.compare_digest(expected, sent):
        raise HTTPException(403, "Your session expired. Reload the page and try again.")


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.db.session() as db:
        yield db


def current_context(request: Request, db: Session) -> Context | None:
    uid = request.session.get("uid")
    return load_context(db, uid) if isinstance(uid, int) else None


def login_session(request: Request, user_id: int) -> None:
    request.session.clear()  # new session id contents on login: no fixation
    request.session["uid"] = user_id
    csrf_token(request)


def render(request: Request, name: str, ctx: dict[str, Any] | None = None, *,
           status: int = 200, user: Context | None = None) -> Response:
    data = {"csrf_token": csrf_token(request), "me": user, **(ctx or {})}
    return templates.TemplateResponse(request, name, data, status_code=status)


# ---------------------------------------------------------------- uploads

async def read_uploads(files: list[UploadFile], platform: str) -> IngestResult:
    results = []
    for upload in files:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise IngestError(f"{upload.filename}: file is larger than 20 MB.")
        if not data.strip():
            raise IngestError(f"{upload.filename}: file is empty.")
        results.append(load_csv(data, platform=platform, filename=upload.filename))
    return combine(results)


# ---------------------------------------------------------------- fitting cache

class FitCache:
    """LRU of fitted reports, keyed by (source, data version, objective)."""

    def __init__(self, capacity: int = 64) -> None:
        self._items: OrderedDict[tuple, FitReport] = OrderedDict()
        self._capacity = capacity
        self._lock = threading.Lock()

    def get(self, key: tuple, df_fn: Callable[[], pd.DataFrame]) -> FitReport:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        report = fit_dataset(df_fn(), key[-1])
        with self._lock:
            self._items[key] = report
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)
        return report


fit_cache = FitCache()


# ---------------------------------------------------------------- plan building

def parse_plan_params(objective: str, budget: str | float | None, min_pct: float,
                      max_pct: float) -> tuple[Objective, float | None, float, float]:
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")
    if isinstance(budget, str):
        cleaned = budget.strip().replace(",", "").replace("$", "")
        try:
            budget = float(cleaned) if cleaned else None
        except ValueError:
            raise ValueError("Daily budget must be a number.") from None
    if budget is not None and (budget < 0 or not math.isfinite(budget)):
        raise ValueError("Daily budget must be zero or more.")
    if not 0 <= min_pct <= 100:
        raise ValueError("The minimum must be between 0% and 100%.")
    if max_pct < 100:
        raise ValueError("The maximum must be at least 100%.")
    return objective, budget, min_pct / 100, max_pct / 100  # type: ignore[return-value]


def build_plan(fits_for: Callable[[Objective], FitReport], objective: str,
               budget: str | float | None, min_pct: float, max_pct: float
               ) -> tuple[FitReport, Plan]:
    objective, budget_value, lo, hi = parse_plan_params(objective, budget, min_pct, max_pct)
    report = fits_for(objective)
    plan = allocate(report.fits, budget_value, min_share=lo, max_share=hi)
    return report, plan


def plan_csv(plan: Plan) -> Response:
    buf = io.StringIO()
    pd.DataFrame(plan.to_records()).to_csv(buf, index=False)
    return Response(
        buf.getvalue(), media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="hedgehog-plan-{plan.objective}.csv"'},
    )


# ---------------------------------------------------------------- view models

def money(v: float | None) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:,.0f}"


def num(v: float | None, digits: int = 2) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:,.{digits}f}"


def pct(v: float | None) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:+.0%}"


MODEL_NAMES = {"hill": "Hill saturation curve", "log": "Logarithmic curve"}
EXTRAPOLATION_NOTE = (
    "The plan is above the highest daily spend in your data, so this part of the curve is "
    "a projection. Scale up in steps and watch results."
)


def labels(objective: Objective) -> dict[str, Any]:
    revenue = objective == "revenue"
    return {
        "eff_label": "ROAS" if revenue else "CPA",
        "marginal_title": "Next $1 returns" if revenue else "Next conversion costs",
        "response_unit": "revenue" if revenue else "conversions",
        "response_title": "Revenue" if revenue else "Conversions",
        "lower_is_better": not revenue,
    }


def _direction(change: float) -> str:
    return "up" if change > 0.5 else ("down" if change < -0.5 else "flat")


def plan_context(report: FitReport, plan: Plan, *, drawer_url: str, export_url: str,
                 query: dict[str, Any]) -> dict[str, Any]:
    obj = plan.objective
    lab = labels(obj)
    rows = []
    for a in sorted(plan.allocations, key=lambda a: -a.change):
        rows.append({
            "ref": {"platform": a.fit.platform, "campaign": a.fit.campaign},
            "platform": a.fit.platform,
            "campaign": a.fit.campaign,
            "current": money(a.current_spend),
            "recommended": money(a.recommended_spend),
            "change": pct(a.change_pct),
            "direction": _direction(a.change),
            "marg_now": num(marginal_efficiency(obj, a.current_marginal)),
            "flags": len(a.fit.warnings) + int(a.extrapolated),
        })
    by_spend = sorted(plan.allocations, key=lambda a: a.recommended_spend)
    return {
        "plan": plan,
        "rows": rows,
        **lab,
        "skipped": report.skipped,
        "drawer_url": drawer_url,
        "stats": {
            "spend": money(plan.recommended_spend),
            "current_response": money(plan.current_response),
            "recommended_response": money(plan.recommended_response),
            "lift": money(plan.lift),
            "lift_pct": pct(plan.lift_pct),
            "eff_now": num(plan.current_efficiency),
            "eff_after": num(plan.recommended_efficiency),
            "unallocated": money(plan.unallocated) if plan.unallocated > 0.5 else None,
            "response_unit": lab["response_unit"],
            "response_title": lab["response_title"],
        },
        "chart": {
            "campaigns": [a.fit.campaign for a in by_spend],
            "platforms": [a.fit.platform for a in by_spend],
            "current": [round(a.current_spend, 2) for a in by_spend],
            "recommended": [round(a.recommended_spend, 2) for a in by_spend],
        },
        "export_url": f"{export_url}?{urlencode(query)}",
    }


def find_allocation(plan: Plan, platform: str, campaign: str) -> Allocation:
    for a in plan.allocations:
        if a.fit.platform == platform and a.fit.campaign == campaign:
            return a
    raise HTTPException(404, "Campaign not found in this plan.")


def drawer_context(a: Allocation, objective: Objective) -> dict[str, Any]:
    f = a.fit
    lab = labels(objective)
    if a.change > 0.5:
        verdict = Markup("Raise to <strong>{}</strong>/day ({}).").format(
            money(a.recommended_spend), pct(a.change_pct))
    elif a.change < -0.5:
        verdict = Markup("Lower to <strong>{}</strong>/day ({}).").format(
            money(a.recommended_spend), pct(a.change_pct))
    else:
        verdict = Markup("Keep at <strong>{}</strong>/day.").format(money(a.current_spend))
    m_now = marginal_efficiency(objective, a.current_marginal)
    m_after = marginal_efficiency(objective, a.recommended_marginal)
    why = (
        f" At today's spend the next dollar {'returns' if objective == 'revenue' else 'costs'} "
        f"{num(m_now)}; at the plan it's {num(m_after)}."
    )
    top = max(f.max_observed_spend * 1.4, a.recommended_spend * 1.15, a.current_spend * 1.15)
    xs = np.linspace(0, top, CURVE_POINTS)
    warnings = list(f.warnings) + ([EXTRAPOLATION_NOTE] if a.extrapolated else [])
    return {
        **lab,
        "platform": f.platform,
        "campaign": f.campaign,
        "verdict": verdict + why,
        "current": money(a.current_spend),
        "recommended": money(a.recommended_spend),
        "resp_now": money(a.current_response),
        "resp_after": money(a.recommended_response),
        "marg_now": num(m_now),
        "marg_after": num(m_after),
        "eff_now": num(efficiency(objective, a.current_response, a.current_spend)),
        "eff_after": num(efficiency(objective, a.recommended_response, a.recommended_spend)),
        "model": MODEL_NAMES.get(f.model, f.model),
        "carryover": (f"{f.decay:.0%} of each day's effect carries into the next"
                      if f.decay else "None. Results land the same day"),
        "r2": num(f.r2),
        "n_days": f.n_days,
        "max_observed": money(f.max_observed_spend),
        "alternatives": ", ".join(f"{s.model} (AIC {s.aic:,.0f})" for s in f.scores),
        "warnings": warnings,
        "chart": {
            "response_label": f"{lab['response_title']} / day",
            "x": xs.round(2).tolist(),
            "y": f.predict(xs).round(3).tolist(),
            "observed_max": round(f.max_observed_spend, 2),
            "current": [round(a.current_spend, 2), round(a.current_response, 3)],
            "recommended": [round(a.recommended_spend, 2), round(a.recommended_response, 3)],
        },
    }


def frame_summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "No data yet"
    n = df.groupby(["platform", "campaign"]).ngroups
    platforms = ", ".join(sorted(df["platform"].unique()))
    start, end = df["date"].min(), df["date"].max()
    # Built by hand: "%-d" (no zero padding) isn't portable to Windows.
    first = f"{start:%b} {start.day}" + ("" if start.year == end.year else f", {start.year}")
    return f"{n} campaigns · {platforms} · {first} – {end:%b} {end.day}, {end.year}"

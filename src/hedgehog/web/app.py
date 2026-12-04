"""FastAPI application: HTML dashboard plus a small JSON API."""

from __future__ import annotations

import inspect
import io
import math
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from hedgehog import __version__
from hedgehog.allocate import Allocation, Plan, allocate, efficiency, marginal_efficiency
from hedgehog.fit import OBJECTIVES, FitReport, Objective
from hedgehog.ingest import SPECS, IngestError, combine, load_csv
from hedgehog.synthetic import generate
from hedgehog.web.store import Dataset, DatasetStore

HERE = Path(__file__).parent
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
CURVE_POINTS = 60


# ---------------------------------------------------------------- formatting

def _money(v: float) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:,.0f}"


def _num(v: float, digits: int = 2) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:,.{digits}f}"


def _pct(v: float, signed: bool = True) -> str:
    if v is None or not math.isfinite(v):
        return "–"
    return f"{v:+.0%}" if signed else f"{v:.0%}"


# ---------------------------------------------------------------- plan request

def _plan_params(objective: str, budget: str | float | None, min_pct: float, max_pct: float
                 ) -> tuple[Objective, float | None, float, float]:
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")
    if isinstance(budget, str):
        budget = budget.strip().replace(",", "")
        budget = float(budget) if budget else None
    if budget is not None and budget < 0:
        raise ValueError("Budget can't be negative.")
    if not 0 <= min_pct <= 100:
        raise ValueError("Min per campaign must be between 0% and 100%.")
    if max_pct < 100:
        raise ValueError("Max per campaign must be at least 100%.")
    return objective, budget, min_pct / 100, max_pct / 100  # type: ignore[return-value]


def build_plan(ds: Dataset, objective: str, budget: str | float | None,
               min_pct: float, max_pct: float) -> tuple[FitReport, Plan]:
    objective, budget_value, lo, hi = _plan_params(objective, budget, min_pct, max_pct)
    report = ds.fits(objective)
    plan = allocate(report.fits, budget_value, min_share=lo, max_share=hi)
    return report, plan


MODEL_NAMES = {"hill": "Hill saturation curve", "log": "Logarithmic curve"}
EXTRAPOLATION_NOTE = (
    "The plan is above the highest daily spend in your data, so this part of the curve is "
    "a projection. Scale up in steps and watch results."
)


def _labels(objective: Objective) -> dict[str, Any]:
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


def _spend_chart(plan: Plan) -> dict[str, Any]:
    rows = sorted(plan.allocations, key=lambda a: a.recommended_spend)
    return {
        "campaigns": [a.fit.campaign for a in rows],
        "platforms": [a.fit.platform for a in rows],
        "current": [round(a.current_spend, 2) for a in rows],
        "recommended": [round(a.recommended_spend, 2) for a in rows],
    }


def _plan_context(ds: Dataset, report: FitReport, plan: Plan, query: dict[str, Any]
                  ) -> dict[str, Any]:
    obj = plan.objective
    labels = _labels(obj)
    rows = []
    for a in sorted(plan.allocations, key=lambda a: -a.change):
        rows.append({
            "ref": {"platform": a.fit.platform, "campaign": a.fit.campaign},
            "platform": a.fit.platform,
            "campaign": a.fit.campaign,
            "current": _money(a.current_spend),
            "recommended": _money(a.recommended_spend),
            "change": _pct(a.change_pct),
            "direction": _direction(a.change),
            "marg_now": _num(marginal_efficiency(obj, a.current_marginal)),
            "flags": len(a.fit.warnings) + int(a.extrapolated),
        })
    return {
        "ds": ds,
        "plan": plan,
        "rows": rows,
        **labels,
        "skipped": report.skipped,
        "stats": {
            "spend": _money(plan.recommended_spend),
            "current_response": _money(plan.current_response),
            "recommended_response": _money(plan.recommended_response),
            "lift": _money(plan.lift),
            "lift_pct": _pct(plan.lift_pct),
            "eff_now": _num(plan.current_efficiency),
            "eff_after": _num(plan.recommended_efficiency),
            "unallocated": _money(plan.unallocated) if plan.unallocated > 0.5 else None,
            "response_unit": labels["response_unit"],
            "response_title": labels["response_title"],
        },
        "chart": _spend_chart(plan),
        "export_url": f"/d/{ds.id}/export.csv?{urlencode(query)}",
    }


def _drawer_context(a: Allocation, objective: Objective) -> dict[str, Any]:
    f = a.fit
    labels = _labels(objective)
    if a.change > 0.5:
        verdict = Markup("Raise to <strong>{}</strong>/day ({}).").format(
            _money(a.recommended_spend), _pct(a.change_pct))
    elif a.change < -0.5:
        verdict = Markup("Lower to <strong>{}</strong>/day ({}).").format(
            _money(a.recommended_spend), _pct(a.change_pct))
    else:
        verdict = Markup("Keep at <strong>{}</strong>/day.").format(_money(a.current_spend))
    m_now = marginal_efficiency(objective, a.current_marginal)
    m_after = marginal_efficiency(objective, a.recommended_marginal)
    why = (
        f" At today's spend the next dollar {'returns' if objective == 'revenue' else 'costs'} "
        f"{_num(m_now)}; at the plan it's {_num(m_after)}."
    )
    top = max(f.max_observed_spend * 1.4, a.recommended_spend * 1.15, a.current_spend * 1.15)
    xs = np.linspace(0, top, CURVE_POINTS)
    warnings = list(f.warnings) + ([EXTRAPOLATION_NOTE] if a.extrapolated else [])
    return {
        **labels,
        "platform": f.platform,
        "campaign": f.campaign,
        "verdict": verdict + why,
        "current": _money(a.current_spend),
        "recommended": _money(a.recommended_spend),
        "resp_now": _money(a.current_response),
        "resp_after": _money(a.recommended_response),
        "marg_now": _num(m_now),
        "marg_after": _num(m_after),
        "eff_now": _num(efficiency(objective, a.current_response, a.current_spend)),
        "eff_after": _num(efficiency(objective, a.recommended_response, a.recommended_spend)),
        "model": MODEL_NAMES.get(f.model, f.model),
        "carryover": (f"{f.decay:.0%} of each day's effect carries into the next"
                      if f.decay else "None. Results land the same day"),
        "r2": _num(f.r2),
        "n_days": f.n_days,
        "max_observed": _money(f.max_observed_spend),
        "alternatives": ", ".join(f"{s.model} (AIC {s.aic:,.0f})" for s in f.scores),
        "warnings": warnings,
        "chart": {
            "response_label": f"{labels['response_title']} / day",
            "x": xs.round(2).tolist(),
            "y": f.predict(xs).round(3).tolist(),
            "observed_max": round(f.max_observed_spend, 2),
            "current": [round(a.current_spend, 2), round(a.current_response, 3)],
            "recommended": [round(a.recommended_spend, 2), round(a.recommended_response, 3)],
        },
    }


# ---------------------------------------------------------------- app

def create_app(*, demo: bool = True) -> FastAPI:
    extra: dict[str, Any] = {}
    if "telemetry" in inspect.signature(FastAPI).parameters:
        # FastAPI 0.165's native telemetry calls opentelemetry's get_logger() with a
        # signature the current opentelemetry-api rejects, failing every request
        # whenever a global logger provider is configured. Tracing/metrics still work.
        extra["telemetry"] = {"logs": False}
    app = FastAPI(
        title="Hedgehog",
        version=__version__,
        description="Response curves and budget reallocation for paid media.",
        **extra,
    )
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals["version"] = __version__
    store = DatasetStore()
    app.state.store = store
    if demo:
        store.add("Demo account (synthetic data)", generate(), dataset_id="demo")

    def get_ds(dataset_id: str) -> Dataset:
        ds = store.get(dataset_id)
        if ds is None:
            raise HTTPException(404, "Dataset not found. It may have expired; upload it again.")
        return ds

    def upload_page(request: Request, error: str | None = None, status: int = 200):
        return templates.TemplateResponse(
            request, "upload.html",
            {"error": error, "platforms": SPECS.values(), "active": "upload"},
            status_code=status,
        )

    @app.get("/", include_in_schema=False)
    def index() -> RedirectResponse:
        return RedirectResponse("/d/demo", status_code=307)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/d/{dataset_id}", response_class=HTMLResponse, include_in_schema=False)
    def dataset_page(request: Request, dataset_id: str):
        ds = get_ds(dataset_id)
        return templates.TemplateResponse(
            request, "dataset.html",
            {"ds": ds, "active": "dashboard", "dashboard_url": f"/d/{ds.id}"},
        )

    @app.get("/upload", response_class=HTMLResponse, include_in_schema=False)
    def upload_form(request: Request):
        return upload_page(request)

    async def _ingest(files: list[UploadFile], platform: str) -> Dataset:
        results = []
        for upload in files:
            data = await upload.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise IngestError(f"{upload.filename}: file is larger than 20 MB.")
            if not data.strip():
                raise IngestError(f"{upload.filename}: file is empty.")
            results.append(load_csv(data, platform=platform, filename=upload.filename))
        merged = combine(results)
        name = ", ".join(s.filename for s in merged.sources)
        return store.add(name, merged.df, merged.sources)

    @app.post("/upload", include_in_schema=False)
    async def upload(
        request: Request,
        files: Annotated[list[UploadFile], File()],
        platform: Annotated[str, Form()] = "auto",
    ):
        try:
            ds = await _ingest(files, platform)
        except IngestError as exc:
            return upload_page(request, error=str(exc), status=400)
        return RedirectResponse(f"/d/{ds.id}", status_code=303)

    @app.get("/d/{dataset_id}/campaign", response_class=HTMLResponse, include_in_schema=False)
    def campaign_drawer(
        request: Request,
        dataset_id: str,
        platform: str,
        campaign: str,
        objective: str = "revenue",
        budget: str = "",
        min_pct: float = 50,
        max_pct: float = 200,
    ):
        try:
            _, plan = build_plan(get_ds(dataset_id), objective, budget, min_pct, max_pct)
        except ValueError as exc:
            return templates.TemplateResponse(request, "_error.html", {"error": str(exc)})
        match = next((a for a in plan.allocations
                      if a.fit.platform == platform and a.fit.campaign == campaign), None)
        if match is None:
            raise HTTPException(404, "Campaign not found in this plan.")
        return templates.TemplateResponse(
            request, "_drawer.html", {"d": _drawer_context(match, plan.objective)}
        )

    @app.post("/d/{dataset_id}/plan", response_class=HTMLResponse, include_in_schema=False)
    def plan_partial(
        request: Request,
        dataset_id: str,
        objective: Annotated[str, Form()] = "revenue",
        budget: Annotated[str, Form()] = "",
        min_pct: Annotated[float, Form()] = 50,
        max_pct: Annotated[float, Form()] = 200,
    ):
        ds = get_ds(dataset_id)
        query = {"objective": objective, "budget": budget, "min_pct": min_pct, "max_pct": max_pct}
        try:
            report, plan = build_plan(ds, objective, budget, min_pct, max_pct)
        except ValueError as exc:
            return templates.TemplateResponse(request, "_error.html", {"error": str(exc)})
        return templates.TemplateResponse(
            request, "_plan.html", _plan_context(ds, report, plan, query)
        )

    @app.get("/d/{dataset_id}/export.csv", include_in_schema=False)
    def export_csv(dataset_id: str, objective: str = "revenue", budget: str = "",
                   min_pct: float = 50, max_pct: float = 200) -> Response:
        try:
            _, plan = build_plan(get_ds(dataset_id), objective, budget, min_pct, max_pct)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        buf = io.StringIO()
        pd.DataFrame(plan.to_records()).to_csv(buf, index=False)
        filename = f"hedgehog-plan-{plan.objective}.csv"
        return Response(
            buf.getvalue(), media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ------------------------------------------------------------ JSON API

    @app.post("/api/datasets", tags=["api"], summary="Upload one or more CSV exports")
    async def api_upload(
        files: Annotated[list[UploadFile], File()],
        platform: Annotated[str, Form()] = "auto",
    ) -> dict[str, Any]:
        try:
            ds = await _ingest(files, platform)
        except IngestError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "id": ds.id,
            "summary": ds.summary,
            "has_revenue": ds.has_revenue,
            "sources": [s.__dict__ for s in ds.sources],
        }

    @app.get("/api/datasets/{dataset_id}/plan", tags=["api"],
             summary="Fit curves and recommend a daily budget split")
    def api_plan(
        dataset_id: str,
        objective: Objective = "revenue",
        budget: Annotated[float | None, Query(ge=0, description="Daily budget; "
                                              "defaults to current total")] = None,
        min_pct: Annotated[float, Query(ge=0, le=100)] = 50,
        max_pct: Annotated[float, Query(ge=100)] = 200,
    ) -> dict[str, Any]:
        try:
            report, plan = build_plan(get_ds(dataset_id), objective, budget, min_pct, max_pct)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "objective": plan.objective,
            "budget": plan.budget,
            "unallocated": plan.unallocated,
            "current_response": plan.current_response,
            "recommended_response": plan.recommended_response,
            "lift_pct": plan.lift_pct,
            "notes": list(plan.notes),
            "campaigns": plan.to_records(),
            "skipped": [s.__dict__ for s in report.skipped],
        }

    return app


app = create_app()

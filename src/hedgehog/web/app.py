"""FastAPI application factory, the public demo, and the JSON API."""

from __future__ import annotations

import inspect
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from hedgehog import __version__
from hedgehog.config import Settings
from hedgehog.db import Database
from hedgehog.fit import Objective
from hedgehog.ingest import SPECS, IngestError
from hedgehog.synthetic import generate
from hedgehog.web import routes_app, routes_auth
from hedgehog.web.common import (
    HERE,
    build_plan,
    current_context,
    drawer_context,
    find_allocation,
    frame_summary,
    get_db,
    plan_context,
    plan_csv,
    read_uploads,
    render,
    templates,
    verify_csrf,
)
from hedgehog.web.routes_app import LoginRequired
from hedgehog.web.store import Dataset, DatasetStore

Db = Annotated[Session, Depends(get_db)]
Csrf = Depends(verify_csrf)


def create_app(settings: Settings | None = None, *, migrate: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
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
    app.add_middleware(
        SessionMiddleware, secret_key=settings.secret_key, session_cookie="hedgehog_session",
        same_site="lax", https_only=settings.secure_cookies, max_age=14 * 24 * 3600,
    )
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    db = Database(settings.database_url)
    if migrate:
        db.migrate()
    app.state.db = db
    store = DatasetStore()
    app.state.store = store
    if settings.demo:
        store.add("Demo account", generate(), dataset_id="demo")

    @app.exception_handler(LoginRequired)
    async def _login_required(request: Request, _exc: LoginRequired) -> Response:
        if request.headers.get("hx-request"):
            return Response(status_code=401, headers={"HX-Redirect": "/login"})
        return RedirectResponse("/login", status_code=303)

    app.include_router(routes_auth.router)
    app.include_router(routes_app.router)

    def get_ds(dataset_id: str) -> Dataset:
        ds = store.get(dataset_id)
        if ds is None:
            raise HTTPException(404, "Dataset not found. It may have expired; upload it again.")
        return ds

    # ------------------------------------------------------------ public pages

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index(request: Request, db: Db):
        # Signed-in users go to their work. Everyone else gets the landing page, which
        # deliberately shows no figures: numbers only appear once someone opens the demo.
        if current_context(request, db):
            return RedirectResponse("/app", status_code=303)
        return render(request, "landing.html", {"nav": "home"})

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/d/{dataset_id}", response_class=HTMLResponse, include_in_schema=False)
    def dataset_page(request: Request, dataset_id: str, db: Db):
        ds = get_ds(dataset_id)
        objective = "revenue" if ds.has_revenue else "conversions"
        return render(request, "planner.html", {
            "page": {
                "title": ds.name,
                "heading": ds.name,
                "eyebrow": "Synthetic data" if ds.id == "demo" else "Not saved",
                "meta": [frame_summary(ds.df)] + [f"{s.filename} · {s.platform}"
                                                  for s in ds.sources],
                "plan_url": f"/d/{ds.id}/plan",
                "upload_url": "/upload",
                "upload_label": "Try with your own CSV",
                "empty": False,
                "has_revenue": ds.has_revenue,
                "can_edit": True,
                "settings": {"objective": objective, "budget": "", "min_pct": 50,
                             "max_pct": 200},
                "cta": ds.id == "demo",
            },
            "nav": "demo",
        }, user=current_context(request, db))

    @app.get("/upload", response_class=HTMLResponse, include_in_schema=False)
    def upload_form(request: Request, db: Db):
        return render(request, "upload.html", _try_upload_ctx(), user=current_context(request, db))

    def _try_upload_ctx(error: str | None = None) -> dict[str, Any]:
        return {
            "platforms": SPECS.values(), "error": error, "form_action": "/upload",
            "heading": "Try it with your ad data",
            "intro": "Nothing is saved: the analysis lives in memory for this visit. "
                     "Create an account to keep dashboards per client.",
            "secondary": ("/d/demo", "Explore the demo"), "nav": "upload",
        }

    @app.post("/upload", include_in_schema=False, dependencies=[Csrf])
    async def upload(
        request: Request, db: Db,
        files: Annotated[list[UploadFile], File()],
        platform: Annotated[str, Form()] = "auto",
    ):
        try:
            merged = await read_uploads(files, platform)
        except IngestError as exc:
            return render(request, "upload.html", _try_upload_ctx(str(exc)),
                          user=current_context(request, db), status=400)
        ds = store.add(", ".join(s.filename for s in merged.sources), merged.df, merged.sources)
        return RedirectResponse(f"/d/{ds.id}", status_code=303)

    @app.post("/d/{dataset_id}/plan", response_class=HTMLResponse, include_in_schema=False,
              dependencies=[Csrf])
    def plan_partial(
        request: Request,
        dataset_id: str,
        objective: Annotated[str, Form()] = "revenue",
        budget: Annotated[str, Form()] = "",
        min_pct: Annotated[float, Form()] = 50,
        max_pct: Annotated[float, Form()] = 200,
    ):
        ds = get_ds(dataset_id)
        try:
            report, plan = build_plan(ds.fits, objective, budget, min_pct, max_pct)
        except ValueError as exc:
            return templates.TemplateResponse(request, "_error.html", {"error": str(exc)})
        query = {"objective": objective, "budget": budget, "min_pct": min_pct, "max_pct": max_pct}
        return templates.TemplateResponse(request, "_plan.html", plan_context(
            report, plan, drawer_url=f"/d/{ds.id}/campaign",
            export_url=f"/d/{ds.id}/export.csv", query=query,
        ))

    @app.get("/d/{dataset_id}/campaign", response_class=HTMLResponse, include_in_schema=False)
    def campaign_drawer(request: Request, dataset_id: str, platform: str, campaign: str,
                        objective: str = "revenue", budget: str = "", min_pct: float = 50,
                        max_pct: float = 200):
        try:
            _, plan = build_plan(get_ds(dataset_id).fits, objective, budget, min_pct, max_pct)
        except ValueError as exc:
            return templates.TemplateResponse(request, "_error.html", {"error": str(exc)})
        a = find_allocation(plan, platform, campaign)
        return templates.TemplateResponse(request, "_drawer.html",
                                          {"d": drawer_context(a, plan.objective)})

    @app.get("/d/{dataset_id}/export.csv", include_in_schema=False)
    def export_csv(dataset_id: str, objective: str = "revenue", budget: str = "",
                   min_pct: float = 50, max_pct: float = 200) -> Response:
        try:
            _, plan = build_plan(get_ds(dataset_id).fits, objective, budget, min_pct, max_pct)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return plan_csv(plan)

    # ------------------------------------------------------------ JSON API (stateless)

    @app.post("/api/datasets", tags=["api"], summary="Upload one or more CSV exports")
    async def api_upload(
        files: Annotated[list[UploadFile], File()],
        platform: Annotated[str, Form()] = "auto",
    ) -> dict[str, Any]:
        try:
            merged = await read_uploads(files, platform)
        except IngestError as exc:
            raise HTTPException(400, str(exc)) from exc
        ds = store.add(", ".join(s.filename for s in merged.sources), merged.df, merged.sources)
        return {
            "id": ds.id,
            "summary": frame_summary(ds.df),
            "has_revenue": ds.has_revenue,
            "sources": [s.__dict__ for s in ds.sources],
        }

    @app.get("/api/datasets/{dataset_id}/plan", tags=["api"],
             summary="Fit curves and recommend a daily budget split")
    def api_plan(
        dataset_id: str,
        objective: Objective = "revenue",
        budget: float | None = None,
        min_pct: float = 50,
        max_pct: float = 200,
    ) -> dict[str, Any]:
        try:
            report, plan = build_plan(get_ds(dataset_id).fits, objective, budget, min_pct,
                                      max_pct)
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


def __getattr__(name: str):
    # ``uvicorn hedgehog.web.app:app`` builds the app lazily, so importing this module
    # (e.g. in tests) never touches the default database.
    if name == "app":
        return create_app()
    raise AttributeError(name)

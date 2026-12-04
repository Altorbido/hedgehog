"""Signed-in pages: clients, team, and custom (CSV) dashboards.

Every route resolves the caller's :class:`Context` first and checks access to the
specific client before touching data. Anything a caller can't see is a 404, so
other workspaces' IDs leak nothing.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from hedgehog.accounts.models import CLIENT_ROLE, MEMBER, Client, Dashboard, Membership
from hedgehog.accounts.service import (
    AccountError,
    Context,
    add_upload,
    create_client,
    create_dashboard,
    create_invite,
    dashboard_frame,
    dashboard_has_revenue,
    dashboard_row_count,
)
from hedgehog.fit import Objective
from hedgehog.ingest import SPECS, IngestError
from hedgehog.web.common import (
    build_plan,
    current_context,
    drawer_context,
    find_allocation,
    fit_cache,
    frame_summary,
    get_db,
    plan_context,
    plan_csv,
    read_uploads,
    render,
    templates,
    verify_csrf,
)

router = APIRouter(include_in_schema=False)
Db = Annotated[Session, Depends(get_db)]
Csrf = Depends(verify_csrf)


class LoginRequired(Exception):
    pass


def auth(request: Request, db: Db) -> Context:
    ctx = current_context(request, db)
    if ctx is None:
        raise LoginRequired
    return ctx


Auth = Annotated[Context, Depends(auth)]


def _client(db: Session, ctx: Context, client_id: int, *, write: bool = False) -> Client:
    client = db.get(Client, client_id)
    if client is None or not ctx.can_view(client):
        raise HTTPException(404, "Not found.")
    if write and not ctx.can_edit(client):
        raise HTTPException(403, "You can view this client but not change it.")
    return client


def _dashboard(db: Session, ctx: Context, dashboard_id: int, *, write: bool = False
               ) -> Dashboard:
    dash = db.get(Dashboard, dashboard_id)
    if dash is None:
        raise HTTPException(404, "Not found.")
    _client(db, ctx, dash.client_id, write=write)
    return dash


def _flash(request: Request, key: str, value: str | None = None) -> str | None:
    if value is not None:
        request.session[key] = value
        return None
    return request.session.pop(key, None)


def _invite_url(request: Request, token: str) -> str:
    return str(request.url_for("invite_form", token=token))


# ---------------------------------------------------------------- home & clients

@router.get("/app")
def home(ctx: Auth):
    clients = ctx.visible_clients()
    if ctx.is_agency and ctx.is_staff:
        return RedirectResponse("/clients", status_code=303)
    if len(clients) == 1:
        return RedirectResponse(f"/c/{clients[0].id}", status_code=303)
    return RedirectResponse("/clients", status_code=303)


@router.get("/clients")
def clients_page(request: Request, ctx: Auth, db: Db):
    rows = [{"client": c, "dashboards": len(c.dashboards), "viewers": len(c.viewers)}
            for c in ctx.visible_clients()]
    return render(request, "clients.html", {"rows": rows, "nav": "clients"}, user=ctx)


@router.post("/clients", dependencies=[Csrf])
def add_client(request: Request, ctx: Auth, db: Db, name: Annotated[str, Form()] = ""):
    try:
        client = create_client(db, ctx, name)
    except PermissionError as exc:
        raise HTTPException(403, "Only agency staff can add clients.") from exc
    except AccountError as exc:
        rows = [{"client": c, "dashboards": len(c.dashboards), "viewers": len(c.viewers)}
                for c in ctx.visible_clients()]
        return render(request, "clients.html", {"rows": rows, "error": str(exc),
                                                "nav": "clients"}, user=ctx, status=400)
    db.commit()
    return RedirectResponse(f"/c/{client.id}", status_code=303)


@router.get("/c/{client_id}")
def client_page(request: Request, client_id: int, ctx: Auth, db: Db):
    client = _client(db, ctx, client_id)
    dashboards = [{"d": d, "rows": dashboard_row_count(db, d)} for d in client.dashboards]
    return render(request, "client.html", {
        "client": client,
        "dashboards": dashboards,
        "can_edit": ctx.can_edit(client),
        "invite_link": _flash(request, f"invite:{client.id}"),
        "error": _flash(request, f"error:{client.id}"),
        "nav": "client",
        "current_client": client,
    }, user=ctx)


@router.post("/c/{client_id}/dashboards", dependencies=[Csrf])
def add_dashboard(request: Request, client_id: int, ctx: Auth, db: Db,
                  name: Annotated[str, Form()] = ""):
    client = _client(db, ctx, client_id, write=True)
    try:
        dash = create_dashboard(db, ctx, client, name)
    except AccountError as exc:
        _flash(request, f"error:{client.id}", str(exc))
        return RedirectResponse(f"/c/{client.id}", status_code=303)
    db.commit()
    return RedirectResponse(f"/dash/{dash.id}/upload", status_code=303)


@router.post("/c/{client_id}/invites", dependencies=[Csrf])
def invite_client_viewer(request: Request, client_id: int, ctx: Auth, db: Db):
    client = _client(db, ctx, client_id, write=True)
    try:
        token = create_invite(db, ctx, role=CLIENT_ROLE, client=client)
    except PermissionError as exc:
        raise HTTPException(403, "Client logins are for agency workspaces.") from exc
    db.commit()
    _flash(request, f"invite:{client.id}", _invite_url(request, token))
    return RedirectResponse(f"/c/{client.id}#access", status_code=303)


# ---------------------------------------------------------------- team

@router.get("/team")
def team_page(request: Request, ctx: Auth, db: Db):
    if not ctx.is_staff:
        raise HTTPException(404, "Not found.")
    members = db.scalars(
        select(Membership).where(Membership.workspace_id == ctx.workspace.id)
    ).all()
    return render(request, "team.html", {
        "members": members, "invite_link": _flash(request, "invite:team"), "nav": "team",
    }, user=ctx)


@router.post("/team/invites", dependencies=[Csrf])
def invite_teammate(request: Request, ctx: Auth, db: Db):
    try:
        token = create_invite(db, ctx, role=MEMBER)
    except PermissionError as exc:
        raise HTTPException(403, "Only the workspace owner can invite teammates.") from exc
    db.commit()
    _flash(request, "invite:team", _invite_url(request, token))
    return RedirectResponse("/team", status_code=303)


# ---------------------------------------------------------------- dashboards

def _fits_for(db: Session, dash: Dashboard):
    def fits(objective: Objective):
        return fit_cache.get(("dashboard", dash.id, dash.data_version, objective),
                             lambda: dashboard_frame(db, dash))
    return fits


def _settings(dash: Dashboard, has_revenue: bool) -> dict[str, Any]:
    objective = dash.objective or ("revenue" if has_revenue else "conversions")
    if objective == "revenue" and not has_revenue:
        objective = "conversions"
    return {"objective": objective, "budget": "" if dash.budget is None else f"{dash.budget:g}",
            "min_pct": dash.min_pct, "max_pct": dash.max_pct}


@router.get("/dash/{dashboard_id}")
def dashboard_page(request: Request, dashboard_id: int, ctx: Auth, db: Db):
    dash = _dashboard(db, ctx, dashboard_id)
    df = dashboard_frame(db, dash)
    has_revenue = bool(not df.empty and df["revenue"].sum() > 0)
    can_edit = ctx.can_edit(dash.client)
    return render(request, "planner.html", {
        "page": {
            "title": dash.name,
            "heading": dash.name,
            "eyebrow": dash.client.name if ctx.is_agency else None,
            "meta": [frame_summary(df)],
            "back": (f"/c/{dash.client_id}", dash.client.name if ctx.is_agency else "Dashboards"),
            "plan_url": f"/dash/{dash.id}/plan",
            "upload_url": f"/dash/{dash.id}/upload" if can_edit else None,
            "uploads": dash.uploads[:5],
            "empty": df.empty,
            "has_revenue": has_revenue,
            "can_edit": can_edit,
            "settings": _settings(dash, has_revenue),
        },
        "current_client": dash.client,
        "nav": "client",
    }, user=ctx)


@router.get("/dash/{dashboard_id}/upload")
def dashboard_upload_form(request: Request, dashboard_id: int, ctx: Auth, db: Db):
    dash = _dashboard(db, ctx, dashboard_id, write=True)
    return render(request, "upload.html", _upload_ctx(dash), user=ctx)


def _upload_ctx(dash: Dashboard, error: str | None = None) -> dict[str, Any]:
    return {
        "platforms": SPECS.values(), "error": error,
        "form_action": f"/dash/{dash.id}/upload",
        "heading": f"Add results to {dash.name}",
        "intro": "Upload exports from any platform. New days are added; a campaign-day you "
                 "upload again replaces the old numbers.",
        "secondary": (f"/dash/{dash.id}", "Back to dashboard"),
        "current_client": dash.client, "nav": "client",
    }


@router.post("/dash/{dashboard_id}/upload", dependencies=[Csrf])
async def dashboard_upload(
    request: Request, dashboard_id: int, ctx: Auth, db: Db,
    files: Annotated[list[UploadFile], File()],
    platform: Annotated[str, Form()] = "auto",
):
    dash = _dashboard(db, ctx, dashboard_id, write=True)
    try:
        data = await read_uploads(files, platform)
        add_upload(db, ctx, dash, data)
    except IngestError as exc:
        db.rollback()
        return render(request, "upload.html", _upload_ctx(dash, str(exc)), user=ctx, status=400)
    db.commit()
    return RedirectResponse(f"/dash/{dash.id}", status_code=303)


@router.post("/dash/{dashboard_id}/plan", response_class=HTMLResponse,
             dependencies=[Csrf])
def dashboard_plan(
    request: Request, dashboard_id: int, ctx: Auth, db: Db,
    objective: Annotated[str, Form()] = "revenue",
    budget: Annotated[str, Form()] = "",
    min_pct: Annotated[float, Form()] = 50,
    max_pct: Annotated[float, Form()] = 200,
):
    dash = _dashboard(db, ctx, dashboard_id)
    try:
        report, plan = _saved_plan(db, dash, ctx, {"objective": objective, "budget": budget,
                                                   "min_pct": min_pct, "max_pct": max_pct})
    except ValueError as exc:
        return templates.TemplateResponse(request, "_error.html", {"error": str(exc)})
    if ctx.can_edit(dash.client):
        dash.objective, dash.min_pct, dash.max_pct = objective, min_pct, max_pct
        dash.budget = float(budget.replace(",", "").replace("$", "")) if budget.strip() else None
        db.commit()
    query = {"objective": objective, "budget": budget, "min_pct": min_pct, "max_pct": max_pct}
    return templates.TemplateResponse(request, "_plan.html", plan_context(
        report, plan, drawer_url=f"/dash/{dash.id}/campaign",
        export_url=f"/dash/{dash.id}/export.csv", query=query,
    ))


def _saved_plan(db: Session, dash: Dashboard, ctx: Context, params: dict[str, Any]):
    if not ctx.can_edit(dash.client):  # viewers always see the plan the agency saved
        s = _settings(dash, dashboard_has_revenue(db, dash))
        params = {k: s[k] for k in ("objective", "budget", "min_pct", "max_pct")}
    return build_plan(_fits_for(db, dash), params["objective"], params["budget"],
                      params["min_pct"], params["max_pct"])


@router.get("/dash/{dashboard_id}/campaign", response_class=HTMLResponse)
def dashboard_campaign(request: Request, dashboard_id: int, ctx: Auth, db: Db,
                       platform: str, campaign: str, objective: str = "revenue",
                       budget: str = "", min_pct: float = 50, max_pct: float = 200):
    dash = _dashboard(db, ctx, dashboard_id)
    try:
        _, plan = _saved_plan(db, dash, ctx, {"objective": objective, "budget": budget,
                                              "min_pct": min_pct, "max_pct": max_pct})
    except ValueError as exc:
        return templates.TemplateResponse(request, "_error.html", {"error": str(exc)})
    a = find_allocation(plan, platform, campaign)
    return templates.TemplateResponse(request, "_drawer.html",
                                      {"d": drawer_context(a, plan.objective)})


@router.get("/dash/{dashboard_id}/export.csv")
def dashboard_export(dashboard_id: int, ctx: Auth, db: Db, objective: str = "revenue",
                     budget: str = "", min_pct: float = 50, max_pct: float = 200):
    dash = _dashboard(db, ctx, dashboard_id)
    try:
        _, plan = _saved_plan(db, dash, ctx, {"objective": objective, "budget": budget,
                                              "min_pct": min_pct, "max_pct": max_pct})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return plan_csv(plan)

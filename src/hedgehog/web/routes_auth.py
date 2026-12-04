"""Signup (agency or business), login, logout and invite acceptance."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from hedgehog.accounts.models import AGENCY, BUSINESS, CLIENT_ROLE
from hedgehog.accounts.service import (
    AccountError,
    accept_invite,
    authenticate,
    find_invite,
    signup,
)
from hedgehog.web.common import current_context, get_db, login_session, render, verify_csrf

router = APIRouter(include_in_schema=False)
Db = Annotated[Session, Depends(get_db)]
Csrf = Depends(verify_csrf)


class LoginLimiter:
    """At most ``attempts`` failed logins per (ip, email) per ``window`` seconds."""

    def __init__(self, attempts: int = 8, window: float = 600) -> None:
        self.attempts, self.window = attempts, window
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._fails[key]
        while q and now - q[0] > self.window:
            q.popleft()
        return q

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._prune(key, time.monotonic())) >= self.attempts

    def fail(self, key: str) -> None:
        with self._lock:
            self._prune(key, time.monotonic()).append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


limiter = LoginLimiter()


@router.get("/login")
def login_form(request: Request, db: Db):
    if current_context(request, db):
        return RedirectResponse("/app", status_code=303)
    return render(request, "auth_login.html", {"email": ""})


@router.post("/login", dependencies=[Csrf])
def login(request: Request, db: Db, email: Annotated[str, Form()] = "",
          password: Annotated[str, Form()] = ""):
    key = f"{request.client.host if request.client else '?'}|{email.strip().lower()}"
    if limiter.blocked(key):
        return render(request, "auth_login.html", {
            "email": email, "error": "Too many attempts. Wait a few minutes and try again."
        }, status=429)
    user = authenticate(db, email, password)
    if user is None:
        limiter.fail(key)
        return render(request, "auth_login.html", {
            "email": email, "error": "That email and password don't match."
        }, status=400)
    limiter.reset(key)
    login_session(request, user.id)
    return RedirectResponse("/app", status_code=303)


@router.get("/signup")
def signup_form(request: Request, db: Db, kind: str = AGENCY):
    if current_context(request, db):
        return RedirectResponse("/app", status_code=303)
    return render(request, "auth_signup.html", {
        "form": {"kind": kind if kind in (AGENCY, BUSINESS) else AGENCY}
    })


@router.post("/signup", dependencies=[Csrf])
def do_signup(
    request: Request, db: Db,
    kind: Annotated[str, Form()] = "",
    workspace_name: Annotated[str, Form()] = "",
    name: Annotated[str, Form()] = "",
    email: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
):
    form = {"kind": kind, "workspace_name": workspace_name, "name": name, "email": email}
    try:
        user = signup(db, kind=kind, workspace_name=workspace_name, name=name, email=email,
                      password=password)
        db.commit()
    except AccountError as exc:
        db.rollback()
        return render(request, "auth_signup.html", {"form": form, "error": str(exc)}, status=400)
    login_session(request, user.id)
    return RedirectResponse("/app", status_code=303)


@router.post("/logout", dependencies=[Csrf])
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


def _invite_view(invite) -> dict:
    if invite.role == CLIENT_ROLE:
        what = f"see {invite.client.name}'s results"
    else:
        what = f"join the {invite.workspace.name} team"
    return {"workspace": invite.workspace.name, "what": what}


@router.get("/invite/{token}")
def invite_form(request: Request, token: str, db: Db):
    invite = find_invite(db, token)
    if invite is None:
        return render(request, "auth_invite.html", {"invalid": True}, status=404)
    return render(request, "auth_invite.html", {"invite": _invite_view(invite), "form": {}})


@router.post("/invite/{token}", dependencies=[Csrf])
def invite_accept(
    request: Request, token: str, db: Db,
    name: Annotated[str, Form()] = "",
    email: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
):
    invite = find_invite(db, token)
    if invite is None:
        return render(request, "auth_invite.html", {"invalid": True}, status=404)
    try:
        user = accept_invite(db, invite, name=name, email=email, password=password)
        db.commit()
    except AccountError as exc:
        db.rollback()
        return render(request, "auth_invite.html", {
            "invite": _invite_view(invite), "form": {"name": name, "email": email},
            "error": str(exc),
        }, status=400)
    login_session(request, user.id)
    return RedirectResponse("/app", status_code=303)

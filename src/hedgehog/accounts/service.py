"""Account operations: signup, login, invites, access rules and dashboard data.

Routes stay thin and call these. Every function takes an explicit SQLAlchemy
session and leaves committing to the caller unless its name says otherwise.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from hedgehog.accounts.models import (
    AGENCY,
    BUSINESS,
    CLIENT_ROLE,
    MEMBER,
    OWNER,
    Client,
    ClientAccess,
    DailyMetric,
    Dashboard,
    Invite,
    Membership,
    Upload,
    User,
    Workspace,
    utcnow,
)
from hedgehog.ingest import COLUMNS, IngestResult

MIN_PASSWORD = 10
INVITE_TTL = timedelta(days=7)
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_hasher = PasswordHasher()
# Verified against when the email is unknown, so a miss costs as much as a hit.
_DUMMY_HASH = _hasher.hash("not-a-real-password")


class AccountError(ValueError):
    """A user-facing problem with what was submitted (shown on the form)."""


# ------------------------------------------------------------------ passwords


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ------------------------------------------------------------------ signup / login


def _validate_user(db: Session, name: str, email: str, password: str) -> tuple[str, str]:
    name, email = name.strip(), email.strip().lower()
    if not name:
        raise AccountError("Please enter your name.")
    if not _EMAIL.match(email):
        raise AccountError("That email address doesn't look right.")
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
    if db.scalar(select(User.id).where(User.email == email)):
        raise AccountError("An account with that email already exists. Log in instead.")
    return name, email


def signup(db: Session, *, kind: str, workspace_name: str, name: str, email: str,
           password: str) -> User:
    """Create a workspace and its owner. A business also gets its single, hidden client."""
    if kind not in (AGENCY, BUSINESS):
        raise AccountError("Choose whether you run an agency or your own business.")
    workspace_name = workspace_name.strip()
    if not workspace_name:
        raise AccountError(
            "Please enter your agency's name." if kind == AGENCY
            else "Please enter your business's name."
        )
    name, email = _validate_user(db, name, email, password)
    user = User(email=email, name=name, password_hash=hash_password(password))
    ws = Workspace(kind=kind, name=workspace_name)
    db.add_all([user, ws])
    db.flush()
    db.add(Membership(user_id=user.id, workspace_id=ws.id, role=OWNER))
    if kind == BUSINESS:
        db.add(Client(workspace_id=ws.id, name=workspace_name))
    db.flush()
    return user


def authenticate(db: Session, email: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    if user is None:
        verify_password(_DUMMY_HASH, password)
        return None
    return user if verify_password(user.password_hash, password) else None


# ------------------------------------------------------------------ access context


@dataclass
class Context:
    """Who is logged in and what they may touch."""

    user: User
    workspace: Workspace
    role: str  # owner | member | client
    client_ids: set[int] = field(default_factory=set)  # only used for client logins

    @property
    def is_staff(self) -> bool:
        return self.role in (OWNER, MEMBER)

    @property
    def is_owner(self) -> bool:
        return self.role == OWNER

    @property
    def is_agency(self) -> bool:
        return self.workspace.is_agency

    def can_view(self, client: Client) -> bool:
        if client.workspace_id != self.workspace.id:
            return False
        return self.is_staff or client.id in self.client_ids

    def can_edit(self, client: Client) -> bool:
        return self.is_staff and client.workspace_id == self.workspace.id

    def visible_clients(self) -> list[Client]:
        return [c for c in self.workspace.clients if self.can_view(c)]


def load_context(db: Session, user_id: int) -> Context | None:
    user = db.get(User, user_id)
    if user is None:
        return None
    membership = db.scalar(select(Membership).where(Membership.user_id == user.id))
    if membership is not None:
        return Context(user=user, workspace=membership.workspace, role=membership.role)
    access = db.scalars(select(ClientAccess).where(ClientAccess.user_id == user.id)).all()
    if access:
        return Context(user=user, workspace=access[0].client.workspace, role=CLIENT_ROLE,
                       client_ids={a.client_id for a in access})
    return None


# ------------------------------------------------------------------ clients & invites


def create_client(db: Session, ctx: Context, name: str) -> Client:
    if not (ctx.is_staff and ctx.is_agency):
        raise PermissionError("only agency staff can add clients")
    name = name.strip()
    if not name:
        raise AccountError("Give the client a name.")
    client = Client(workspace_id=ctx.workspace.id, name=name)
    db.add(client)
    db.flush()
    return client


def create_invite(db: Session, ctx: Context, *, role: str, client: Client | None = None
                  ) -> str:
    """Return a one-time invite token (only its hash is stored)."""
    if role == MEMBER:
        if not ctx.is_owner:
            raise PermissionError("only the owner can invite teammates")
        client = None
    elif role == CLIENT_ROLE:
        if client is None or not ctx.can_edit(client) or not ctx.is_agency:
            raise PermissionError("can't invite a viewer to this client")
    else:
        raise ValueError(f"unknown role {role!r}")
    token = secrets.token_urlsafe(32)
    db.add(Invite(
        workspace_id=ctx.workspace.id, client_id=client.id if client else None, role=role,
        token_hash=_hash_token(token), created_by=ctx.user.id,
        expires_at=utcnow() + INVITE_TTL,
    ))
    db.flush()
    return token


def find_invite(db: Session, token: str) -> Invite | None:
    invite = db.scalar(select(Invite).where(Invite.token_hash == _hash_token(token)))
    if invite is None or invite.used_at is not None or invite.expires_at < utcnow():
        return None
    return invite


def accept_invite(db: Session, invite: Invite, *, name: str, email: str, password: str) -> User:
    name, email = _validate_user(db, name, email, password)
    user = User(email=email, name=name, password_hash=hash_password(password))
    db.add(user)
    db.flush()
    if invite.role == MEMBER:
        db.add(Membership(user_id=user.id, workspace_id=invite.workspace_id, role=MEMBER))
    else:
        db.add(ClientAccess(user_id=user.id, client_id=invite.client_id))
    invite.used_at = utcnow()
    db.flush()
    return user


# ------------------------------------------------------------------ dashboards


def create_dashboard(db: Session, ctx: Context, client: Client, name: str) -> Dashboard:
    if not ctx.can_edit(client):
        raise PermissionError("can't add dashboards to this client")
    name = name.strip()
    if not name:
        raise AccountError("Give the dashboard a name.")
    dash = Dashboard(client_id=client.id, kind="custom", name=name)
    db.add(dash)
    db.flush()
    return dash


def dashboard_frame(db: Session, dashboard: Dashboard) -> pd.DataFrame:
    rows = db.execute(
        select(DailyMetric.date, DailyMetric.platform, DailyMetric.campaign, DailyMetric.spend,
               DailyMetric.conversions, DailyMetric.revenue)
        .where(DailyMetric.dashboard_id == dashboard.id)
    ).all()
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    df["date"] = pd.to_datetime(df["date"])
    return df


def dashboard_row_count(db: Session, dashboard: Dashboard) -> int:
    return db.scalar(
        select(func.count()).select_from(DailyMetric)
        .where(DailyMetric.dashboard_id == dashboard.id)
    ) or 0


def dashboard_has_revenue(db: Session, dashboard: Dashboard) -> bool:
    total = db.scalar(select(func.sum(DailyMetric.revenue))
                      .where(DailyMetric.dashboard_id == dashboard.id))
    return bool(total and total > 0)


def add_upload(db: Session, ctx: Context, dashboard: Dashboard, data: IngestResult) -> int:
    """Merge uploaded rows into the dashboard. A re-uploaded campaign-day replaces the old one."""
    if not ctx.can_edit(dashboard.client):
        raise PermissionError("can't upload to this dashboard")
    merged = pd.concat([dashboard_frame(db, dashboard), data.df], ignore_index=True)
    merged = merged.drop_duplicates(["date", "platform", "campaign"], keep="last")
    db.execute(delete(DailyMetric).where(DailyMetric.dashboard_id == dashboard.id))
    db.add_all(
        DailyMetric(dashboard_id=dashboard.id, date=r.date.date(), platform=r.platform,
                    campaign=r.campaign, spend=float(r.spend),
                    conversions=float(r.conversions), revenue=float(r.revenue))
        for r in merged.itertuples(index=False)
    )
    for s in data.sources:
        db.add(Upload(dashboard_id=dashboard.id, filename=s.filename, platform=s.platform,
                      rows=s.rows, uploaded_by=ctx.user.id))
    dashboard.data_version += 1
    dashboard.updated_at = utcnow()
    db.flush()
    return len(data.df)

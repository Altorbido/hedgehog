"""ORM models. See docs/ARCHITECTURE.md for how they fit together."""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import Date, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from hedgehog.db import Base

AGENCY = "agency"
BUSINESS = "business"
OWNER = "owner"
MEMBER = "member"
CLIENT_ROLE = "client"


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Workspace(Base):
    __tablename__ = "workspaces"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))  # agency | business
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    clients: Mapped[list[Client]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan", order_by="Client.name"
    )
    memberships: Mapped[list[Membership]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan"
    )

    @property
    def is_agency(self) -> bool:
        return self.kind == AGENCY


class Membership(Base):
    """A user who works *in* a workspace: agency staff, or a business owner."""

    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("user_id", "workspace_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    workspace_id: Mapped[int] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))  # owner | member

    user: Mapped[User] = relationship()
    workspace: Mapped[Workspace] = relationship(back_populates="memberships")


class Client(Base):
    """A business whose ads are managed. A business workspace has exactly one."""

    __tablename__ = "clients"

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[int] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    workspace: Mapped[Workspace] = relationship(back_populates="clients")
    dashboards: Mapped[list[Dashboard]] = relationship(
        back_populates="client", cascade="all, delete-orphan", order_by="Dashboard.created_at"
    )
    viewers: Mapped[list[ClientAccess]] = relationship(
        back_populates="client", cascade="all, delete-orphan"
    )


class ClientAccess(Base):
    """A client's own login: read-only access to one client."""

    __tablename__ = "client_access"
    __table_args__ = (UniqueConstraint("user_id", "client_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id", ondelete="CASCADE"))

    user: Mapped[User] = relationship()
    client: Mapped[Client] = relationship(back_populates="viewers")


class Invite(Base):
    __tablename__ = "invites"

    id: Mapped[int] = mapped_column(primary_key=True)
    workspace_id: Mapped[int] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))  # member | client
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    expires_at: Mapped[datetime] = mapped_column()
    used_at: Mapped[datetime | None] = mapped_column(default=None)

    workspace: Mapped[Workspace] = relationship()
    client: Mapped[Client | None] = relationship()


class Dashboard(Base):
    """A planning view for one client. ``custom`` dashboards are filled by CSV uploads."""

    __tablename__ = "dashboards"

    id: Mapped[int] = mapped_column(primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16), default="custom")  # custom | connected
    name: Mapped[str] = mapped_column(String(200))
    objective: Mapped[str | None] = mapped_column(String(16), default=None)
    budget: Mapped[float | None] = mapped_column(Float, default=None)
    min_pct: Mapped[float] = mapped_column(Float, default=50.0)
    max_pct: Mapped[float] = mapped_column(Float, default=200.0)
    data_version: Mapped[int] = mapped_column(Integer, default=0)  # bumps on every upload
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)

    client: Mapped[Client] = relationship(back_populates="dashboards")
    uploads: Mapped[list[Upload]] = relationship(
        back_populates="dashboard", cascade="all, delete-orphan",
        order_by="Upload.uploaded_at.desc()",
    )


class Upload(Base):
    __tablename__ = "uploads"

    id: Mapped[int] = mapped_column(primary_key=True)
    dashboard_id: Mapped[int] = mapped_column(
        ForeignKey("dashboards.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(255))
    platform: Mapped[str] = mapped_column(String(32))
    rows: Mapped[int] = mapped_column(Integer)
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    uploaded_at: Mapped[datetime] = mapped_column(default=utcnow)

    dashboard: Mapped[Dashboard] = relationship(back_populates="uploads")


class DailyMetric(Base):
    """One campaign-day, in the same shape as ``hedgehog.ingest.COLUMNS``."""

    __tablename__ = "daily_metrics"
    __table_args__ = (UniqueConstraint("dashboard_id", "date", "platform", "campaign"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dashboard_id: Mapped[int] = mapped_column(
        ForeignKey("dashboards.id", ondelete="CASCADE"), index=True
    )
    date: Mapped[date] = mapped_column(Date)
    platform: Mapped[str] = mapped_column(String(32))
    campaign: Mapped[str] = mapped_column(String(300))
    spend: Mapped[float] = mapped_column(Float)
    conversions: Mapped[float] = mapped_column(Float)
    revenue: Mapped[float] = mapped_column(Float)

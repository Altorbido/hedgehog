"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
import secrets
import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///./hedgehog.db"
    secret_key: str = ""
    secure_cookies: bool = False
    demo: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        secret = os.getenv("HEDGEHOG_SECRET_KEY", "")
        if not secret:
            warnings.warn(
                "HEDGEHOG_SECRET_KEY is not set; using a random key, so sessions end on restart. "
                "Set it in production.",
                stacklevel=2,
            )
            secret = secrets.token_urlsafe(32)
        return cls(
            database_url=os.getenv("DATABASE_URL", cls.database_url),
            secret_key=secret,
            secure_cookies=os.getenv("HEDGEHOG_SECURE_COOKIES", "").lower() in ("1", "true"),
            demo=os.getenv("HEDGEHOG_DEMO", "1").lower() not in ("0", "false"),
        )

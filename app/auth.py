"""Who is calling: the verified Supabase identity every read is scoped to (ADR-0002).

`identity_from` backs `app.main.require_identity`, the gate on every route that
returns or creates a user's data. It fails closed: no verifier configured, no token, a bad token, or a
`sub` that is not a canonical UUID are all a 401. Unlike the older
"SUPABASE_URL unset means skip" convention, there is no unauthenticated path,
because these routes return someone's memories.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from fastapi import HTTPException

from app.supabase_jwt import SupabaseIdentity  # pyright: ignore[reportMissingImports]
from app.user_index import require_uuid  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

# Responses carrying a user's data must not be stored by any cache: a shared
# proxy or the browser's back/forward cache would otherwise hand them on.
NO_STORE_HEADERS = {"Cache-Control": "private, no-store"}


@dataclass(frozen=True)
class Identity:
    user_id: str  # the verified JWT `sub`, a canonical UUID


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="unauthorized",
        headers={"WWW-Authenticate": "Bearer", **NO_STORE_HEADERS},
    )


def identity_from(verified: SupabaseIdentity | None) -> Identity:
    """Turn the verifier's result into an Identity, or raise 401."""
    if verified is None:
        # SUPABASE_URL is unset: nothing can be verified, so nothing is served.
        logger.warning("refusing a user-data request: SUPABASE_URL is not set")
        raise _unauthorized()
    try:
        return Identity(user_id=require_uuid(verified.user_id))
    except ValueError as exc:
        logger.warning("rejected a token whose sub is not a canonical UUID")
        raise _unauthorized() from exc


__all__ = ["NO_STORE_HEADERS", "Identity", "identity_from"]

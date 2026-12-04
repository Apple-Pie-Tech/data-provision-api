"""Who may spend podcast budget: the gate behind POST /podcasts (PLAN area F, decision 11).

A caller passes when their verified Supabase user id is on the server-side
allow-list (web and dev users, until subscriptions launch), or when RevenueCat
reports the `podcast_generation` entitlement active for that id. The id is the
JWT subject from `require_identity`; nothing the client sends is consulted.

RevenueCat is asked through REST API v1, `GET /v1/subscribers/{app_user_id}`
with the project's secret key. v1 is used rather than v2 because v1 addresses
entitlements by their identifier (`podcast_generation`); v2's
`active_entitlements` returns internal `entl...` ids and needs a project id
besides. Two v1 behaviours matter here:

- the response lists expired entitlements too, so an entitlement is active only
  while `expires_date` is null (lifetime) or in the future, or while
  `grace_period_expires_date` is in the future (billing grace period);
- the call creates the customer in RevenueCat when it does not exist yet. That
  is harmless, and the allow-list is checked first so allow-listed users never
  reach RevenueCat at all.

Fail closed: an error, a timeout, an unexpected status or an unreadable body is
`EntitlementUnavailableError`, which the route turns into a 503. It is never
read as "entitled".
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Protocol
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

DEFAULT_REVENUECAT_API_BASE_URL = "https://api.revenuecat.com/v1"
DEFAULT_PODCAST_ENTITLEMENT_ID = "podcast_generation"


class EntitlementUnavailableError(Exception):
    """RevenueCat could not give a verdict. Never treated as entitled."""


class SupportsEntitlementCheck(Protocol):
    async def is_entitled(self, user_id: str) -> bool: ...


def parse_allowed_user_ids(raw: str | None) -> frozenset[str]:
    """Parse a comma-separated list of Supabase user ids into canonical UUIDs.

    A malformed entry raises ValueError rather than being skipped: a typo in
    the allow-list should fail loudly at configuration time.
    """
    allowed: set[str] = set()
    for item in (raw or "").split(","):
        candidate = item.strip()
        if not candidate:
            continue
        try:
            allowed.add(str(uuid.UUID(candidate)))
        except ValueError as exc:
            raise ValueError("PODCAST_ALLOWED_USER_IDS holds an entry that is not a UUID") from exc
    return frozenset(allowed)


def _parse_instant(value: Any) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise EntitlementUnavailableError("RevenueCat returned a non-string date")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EntitlementUnavailableError("RevenueCat returned an unreadable date") from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class RevenueCatEntitlementChecker:
    """Asks RevenueCat whether one entitlement is active for one app user id."""

    def __init__(
        self,
        *,
        secret_api_key: str,
        entitlement_id: str = DEFAULT_PODCAST_ENTITLEMENT_ID,
        base_url: str = DEFAULT_REVENUECAT_API_BASE_URL,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._secret_api_key = secret_api_key
        self._entitlement_id = entitlement_id
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._clock = clock

    async def is_entitled(self, user_id: str) -> bool:
        url = f"{self._base_url}/subscribers/{quote(user_id, safe='')}"
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds, transport=self._transport
            ) as client:
                response = await client.get(
                    url,
                    headers={
                        "Authorization": f"Bearer {self._secret_api_key}",
                        "Accept": "application/json",
                    },
                )
        except httpx.HTTPError as exc:
            raise EntitlementUnavailableError(f"RevenueCat is unreachable: {exc}") from exc

        if response.status_code not in (200, 201):
            # 201 is "customer created", which v1 does for an unknown id.
            raise EntitlementUnavailableError(
                f"RevenueCat answered {response.status_code}"
            )

        try:
            payload = response.json()
            entitlements = payload["subscriber"]["entitlements"]
        except (ValueError, KeyError, TypeError) as exc:
            raise EntitlementUnavailableError("RevenueCat returned an unexpected body") from exc
        if not isinstance(entitlements, dict):
            raise EntitlementUnavailableError("RevenueCat returned an unexpected body")

        entitlement = entitlements.get(self._entitlement_id)
        if entitlement is None:
            return False
        if not isinstance(entitlement, dict):
            raise EntitlementUnavailableError("RevenueCat returned an unexpected entitlement")
        return self._is_active(entitlement)

    def _is_active(self, entitlement: dict[str, Any]) -> bool:
        now = self._clock()
        if "expires_date" not in entitlement:
            raise EntitlementUnavailableError("RevenueCat entitlement has no expires_date")
        expires = _parse_instant(entitlement.get("expires_date"))
        grace = _parse_instant(entitlement.get("grace_period_expires_date"))
        if expires is None or expires > now:
            return True
        return grace is not None and grace > now


class CachingEntitlementChecker:
    """Remembers each user's verdict for `ttl_seconds`; errors are never cached.

    In-process and per execution environment. Under the Lambda Web Adapter the
    uvicorn process outlives one invocation, so the cache survives between
    requests to a warm environment; each concurrent environment has its own,
    and a cold start begins empty. That only costs extra RevenueCat calls,
    never a wrong verdict beyond the TTL. A user who has just subscribed waits
    at most one TTL for a cached "no" to expire.
    """

    def __init__(
        self,
        inner: SupportsEntitlementCheck,
        *,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: dict[str, tuple[float, bool]] = {}

    async def is_entitled(self, user_id: str) -> bool:
        now = self._clock()
        cached = self._entries.get(user_id)
        if cached is not None and cached[0] > now:
            return cached[1]

        verdict = await self._inner.is_entitled(user_id)
        if self._ttl_seconds > 0:
            self._entries = {
                **{key: entry for key, entry in self._entries.items() if entry[0] > now},
                user_id: (now + self._ttl_seconds, verdict),
            }
        return verdict


class SecretKeyEntitlementChecker:
    """A RevenueCat key configured by Secrets Manager ARN that may not have resolved.

    `get_settings()` resolves secrets once, at cold start, and treats a failure
    as unset. For the RevenueCat key that would mean "no RevenueCat", so every
    user off the allow-list would get a 403 for the life of the environment.
    Instead, each check retries `resolve_key` until it returns a key, and is
    `EntitlementUnavailableError` (a 503) until then. Once resolved, the checker
    from `build(key)` answers every later check and the key is not fetched again.
    """

    def __init__(
        self,
        *,
        resolve_key: Callable[[], str | None],
        build: Callable[[str], SupportsEntitlementCheck],
    ) -> None:
        self._resolve_key = resolve_key
        self._build = build
        self._checker: SupportsEntitlementCheck | None = None

    async def is_entitled(self, user_id: str) -> bool:
        if self._checker is None:
            # Off the event loop: resolving is a blocking Secrets Manager call.
            key = await asyncio.to_thread(self._resolve_key)
            if not key:
                raise EntitlementUnavailableError("the RevenueCat secret key is not resolved")
            self._checker = self._build(key)
        return await self._checker.is_entitled(user_id)


class PodcastAccessGate:
    """Allow-list first, then RevenueCat. No RevenueCat key: allow-list only."""

    def __init__(
        self,
        *,
        allowed_user_ids: frozenset[str],
        checker: SupportsEntitlementCheck | None,
    ) -> None:
        self._allowed_user_ids = allowed_user_ids
        self._checker = checker

    @property
    def checks_revenuecat(self) -> bool:
        return self._checker is not None

    async def allows(self, user_id: str) -> bool:
        if user_id in self._allowed_user_ids:
            return True
        if self._checker is None:
            return False
        return await self._checker.is_entitled(user_id)


__all__ = [
    "CachingEntitlementChecker",
    "DEFAULT_PODCAST_ENTITLEMENT_ID",
    "DEFAULT_REVENUECAT_API_BASE_URL",
    "EntitlementUnavailableError",
    "PodcastAccessGate",
    "RevenueCatEntitlementChecker",
    "SecretKeyEntitlementChecker",
    "SupportsEntitlementCheck",
    "parse_allowed_user_ids",
]

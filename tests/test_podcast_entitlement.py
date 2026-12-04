"""The podcast_generation entitlement gate on POST /podcasts (PLAN area F, decision 11).

POST /podcasts spends Bedrock, Polly and fal.ai budget. The public `x-api-key`
ships in the UI bundle, so it cannot be what decides who may spend it. The
caller passes when their verified Supabase user id is on the server-side
allow-list, or when RevenueCat reports the `podcast_generation` entitlement
active for that id. Everything else is a 403, and a RevenueCat outage is a 503:
the gate never fails open.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import SECRET_FIELD_ARNS, Settings
from app.entitlements import (
    CachingEntitlementChecker,
    EntitlementUnavailableError,
    PodcastAccessGate,
    RevenueCatEntitlementChecker,
    SecretKeyEntitlementChecker,
    parse_allowed_user_ids,
)
from app.main import (
    app,
    get_podcast_access_gate,
    get_podcast_generation_dependencies,
    get_podcast_repository,
    get_point_reader,
    get_settings,
    require_podcast_entitlement,
)
from app.podcast_schemas import PodcastDetail
from tests.conftest import OTHER_USER, OWNER

SECRET_KEY = "sk_test_revenuecat_secret"
API_KEY = "test-provision-key"
ENTITLEMENT = "podcast_generation"
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _subscriber(entitlements: dict[str, dict[str, object]]) -> dict[str, object]:
    return {
        "request_date": _iso(NOW),
        "request_date_ms": int(NOW.timestamp() * 1000),
        "subscriber": {"original_app_user_id": OWNER, "entitlements": entitlements},
    }


def _entitlement(expires: datetime | None, grace: datetime | None = None) -> dict[str, object]:
    return {
        "expires_date": _iso(expires) if expires else None,
        "grace_period_expires_date": _iso(grace) if grace else None,
        "product_identifier": "podcast_monthly",
        "purchase_date": _iso(NOW - timedelta(days=3)),
    }


class FakeRevenueCat:
    """A MockTransport standing in for api.revenuecat.com, recording each call."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler

    def transport(self) -> httpx.MockTransport:
        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return self._handler(request)

        return httpx.MockTransport(handle)


def _responding(status: int, body: object) -> FakeRevenueCat:
    return FakeRevenueCat(lambda request: httpx.Response(status, json=body))


def _checker(fake: FakeRevenueCat) -> RevenueCatEntitlementChecker:
    return RevenueCatEntitlementChecker(
        secret_api_key=SECRET_KEY,
        entitlement_id=ENTITLEMENT,
        transport=fake.transport(),
        clock=lambda: NOW,
    )


# --- RevenueCatEntitlementChecker ---------------------------------------------


def test_an_unexpired_entitlement_is_active() -> None:
    fake = _responding(200, _subscriber({ENTITLEMENT: _entitlement(NOW + timedelta(days=1))}))

    assert asyncio.run(_checker(fake).is_entitled(OWNER)) is True


def test_the_request_names_the_user_and_carries_the_secret_key() -> None:
    fake = _responding(200, _subscriber({}))

    asyncio.run(_checker(fake).is_entitled(OWNER))

    (request,) = fake.requests
    assert request.method == "GET"
    assert request.url == httpx.URL(f"https://api.revenuecat.com/v1/subscribers/{OWNER}")
    assert request.headers["Authorization"] == f"Bearer {SECRET_KEY}"


def test_a_lifetime_entitlement_with_no_expiry_is_active() -> None:
    fake = _responding(200, _subscriber({ENTITLEMENT: _entitlement(None)}))

    assert asyncio.run(_checker(fake).is_entitled(OWNER)) is True


def test_an_expired_entitlement_is_not_active() -> None:
    """v1 lists expired entitlements too, so presence alone proves nothing."""
    fake = _responding(200, _subscriber({ENTITLEMENT: _entitlement(NOW - timedelta(minutes=1))}))

    assert asyncio.run(_checker(fake).is_entitled(OWNER)) is False


def test_an_expired_entitlement_in_its_billing_grace_period_is_active() -> None:
    fake = _responding(
        200,
        _subscriber(
            {ENTITLEMENT: _entitlement(NOW - timedelta(hours=1), grace=NOW + timedelta(days=2))}
        ),
    )

    assert asyncio.run(_checker(fake).is_entitled(OWNER)) is True


def test_another_entitlement_does_not_count() -> None:
    fake = _responding(200, _subscriber({"pro": _entitlement(NOW + timedelta(days=1))}))

    assert asyncio.run(_checker(fake).is_entitled(OWNER)) is False


@pytest.mark.parametrize("status", [401, 404, 429, 500, 503])
def test_a_revenuecat_error_status_is_unavailable_not_a_verdict(status: int) -> None:
    fake = _responding(status, {"message": "nope"})

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(_checker(fake).is_entitled(OWNER))


def test_an_unreachable_revenuecat_is_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(_checker(FakeRevenueCat(refuse)).is_entitled(OWNER))


def test_a_malformed_body_is_unavailable() -> None:
    fake = FakeRevenueCat(lambda request: httpx.Response(200, text="<html>"))

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(_checker(fake).is_entitled(OWNER))


def test_an_unparseable_expiry_is_unavailable() -> None:
    fake = _responding(
        200,
        _subscriber({ENTITLEMENT: {"expires_date": "soon", "grace_period_expires_date": None}}),
    )

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(_checker(fake).is_entitled(OWNER))


# --- CachingEntitlementChecker ------------------------------------------------


class CountingChecker:
    def __init__(self, results: list[bool | Exception]) -> None:
        self.calls: list[str] = []
        self._results = results

    async def is_entitled(self, user_id: str) -> bool:
        self.calls.append(user_id)
        result = self._results[min(len(self.calls), len(self._results)) - 1]
        if isinstance(result, Exception):
            raise result
        return result


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_a_cached_result_avoids_a_second_call() -> None:
    inner = CountingChecker([True])
    cache = CachingEntitlementChecker(inner, ttl_seconds=300, clock=FakeClock())

    assert asyncio.run(cache.is_entitled(OWNER)) is True
    assert asyncio.run(cache.is_entitled(OWNER)) is True
    assert inner.calls == [OWNER]


def test_the_cache_is_per_user() -> None:
    inner = CountingChecker([True, False])
    cache = CachingEntitlementChecker(inner, ttl_seconds=300, clock=FakeClock())

    assert asyncio.run(cache.is_entitled(OWNER)) is True
    assert asyncio.run(cache.is_entitled(OTHER_USER)) is False
    assert inner.calls == [OWNER, OTHER_USER]


def test_a_cached_result_expires_after_the_ttl() -> None:
    inner = CountingChecker([False, True])
    clock = FakeClock()
    cache = CachingEntitlementChecker(inner, ttl_seconds=300, clock=clock)

    assert asyncio.run(cache.is_entitled(OWNER)) is False
    clock.now += 301
    assert asyncio.run(cache.is_entitled(OWNER)) is True
    assert inner.calls == [OWNER, OWNER]


def test_an_error_is_not_cached() -> None:
    inner = CountingChecker([EntitlementUnavailableError("down"), True])
    cache = CachingEntitlementChecker(inner, ttl_seconds=300, clock=FakeClock())

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(cache.is_entitled(OWNER))
    assert asyncio.run(cache.is_entitled(OWNER)) is True
    assert inner.calls == [OWNER, OWNER]


# --- PodcastAccessGate and the allow-list -------------------------------------


def test_the_allow_list_parses_comma_separated_canonical_ids() -> None:
    raw = f" {OWNER.upper()} , ,{OTHER_USER}\n"

    assert parse_allowed_user_ids(raw) == frozenset({OWNER, OTHER_USER})


def test_a_malformed_allow_list_entry_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_allowed_user_ids(f"{OWNER},not-a-uuid")


def test_an_allow_listed_user_passes_without_asking_revenuecat() -> None:
    inner = CountingChecker([False])
    gate = PodcastAccessGate(allowed_user_ids=frozenset({OWNER}), checker=inner)

    assert asyncio.run(gate.allows(OWNER)) is True
    assert inner.calls == []


def test_with_no_revenuecat_key_only_the_allow_list_passes() -> None:
    gate = PodcastAccessGate(allowed_user_ids=frozenset({OWNER}), checker=None)

    assert asyncio.run(gate.allows(OWNER)) is True
    assert asyncio.run(gate.allows(OTHER_USER)) is False


def test_the_revenuecat_key_is_resolved_from_secrets_manager() -> None:
    assert SECRET_FIELD_ARNS["revenuecat_secret_api_key"] == "revenuecat_secret_api_key_secret_arn"


# --- POST /podcasts -----------------------------------------------------------


class FakeRepository:
    def __init__(self) -> None:
        self.created: list[str] = []

    def init_db(self) -> None:
        return None

    def close(self) -> None:
        return None

    def create(self, label: str, *, user_id: str) -> PodcastDetail:
        self.created.append(user_id)
        return PodcastDetail(id="podcast-1", label=label, status="pending")


@pytest.fixture
def repository(monkeypatch: pytest.MonkeyPatch):
    # conftest lets every other route test through this gate; these tests are
    # about the gate, so they put the real dependency back.
    app.dependency_overrides.pop(require_podcast_entitlement, None)
    fake = FakeRepository()
    app.dependency_overrides[get_podcast_repository] = lambda: fake
    app.dependency_overrides[get_point_reader] = lambda: object()
    app.dependency_overrides[get_podcast_generation_dependencies] = lambda: None
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, provision_api_key=API_KEY
    )

    async def no_generation(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.main.run_podcast_generation_from_settings", no_generation)
    yield fake
    app.dependency_overrides.clear()


def _use_gate(*, allowed: frozenset[str], fake: FakeRevenueCat | None) -> None:
    checker = None
    if fake is not None:
        checker = CachingEntitlementChecker(_checker(fake), ttl_seconds=300)
    gate = PodcastAccessGate(allowed_user_ids=allowed, checker=checker)
    app.dependency_overrides[get_podcast_access_gate] = lambda: gate


def _post(client: TestClient, **body: object) -> httpx.Response:
    return client.post(
        "/podcasts",
        json={"label": "Mom", **body},
        headers={"x-api-key": API_KEY},
    )


def test_an_allow_listed_user_gets_a_podcast(repository: FakeRepository) -> None:
    fake = _responding(200, _subscriber({}))
    _use_gate(allowed=frozenset({OWNER}), fake=fake)

    response = _post(TestClient(app))

    assert response.status_code == 202
    assert repository.created == [OWNER]
    assert fake.requests == []


def test_an_entitled_user_gets_a_podcast(repository: FakeRepository) -> None:
    fake = _responding(200, _subscriber({ENTITLEMENT: _entitlement(NOW + timedelta(days=30))}))
    _use_gate(allowed=frozenset(), fake=fake)

    response = _post(TestClient(app))

    assert response.status_code == 202
    assert repository.created == [OWNER]
    # The verified JWT subject, never anything the client sent.
    assert fake.requests[0].url.path == f"/v1/subscribers/{OWNER}"


def test_a_user_without_the_entitlement_is_refused_even_with_the_api_key(
    repository: FakeRepository,
) -> None:
    fake = _responding(200, _subscriber({}))
    _use_gate(allowed=frozenset({OTHER_USER}), fake=fake)

    response = _post(TestClient(app))

    assert response.status_code == 403
    assert response.json() == {"detail": "podcast_entitlement_required"}
    assert response.headers["cache-control"] == "private, no-store"
    assert repository.created == [], "nothing billable may start"


def test_with_no_revenuecat_key_a_user_off_the_allow_list_is_refused(
    repository: FakeRepository,
) -> None:
    _use_gate(allowed=frozenset(), fake=None)

    response = _post(TestClient(app))

    assert response.status_code == 403
    assert response.json() == {"detail": "podcast_entitlement_required"}
    assert repository.created == []


def test_a_revenuecat_outage_fails_closed(repository: FakeRepository) -> None:
    fake = _responding(500, {"message": "internal error"})
    _use_gate(allowed=frozenset(), fake=fake)

    response = _post(TestClient(app))

    assert response.status_code == 503
    assert response.json() == {"detail": "entitlement_unavailable"}
    assert response.headers["cache-control"] == "private, no-store"
    assert repository.created == []


def test_a_cached_entitlement_avoids_a_second_revenuecat_call(
    repository: FakeRepository,
) -> None:
    fake = _responding(200, _subscriber({ENTITLEMENT: _entitlement(NOW + timedelta(days=30))}))
    _use_gate(allowed=frozenset(), fake=fake)
    client = TestClient(app)

    assert _post(client).status_code == 202
    assert _post(client).status_code == 202
    assert len(fake.requests) == 1
    assert repository.created == [OWNER, OWNER]


def test_the_api_key_is_still_checked_before_the_entitlement(
    repository: FakeRepository,
) -> None:
    fake = _responding(200, _subscriber({ENTITLEMENT: _entitlement(None)}))
    _use_gate(allowed=frozenset({OWNER}), fake=fake)

    response = TestClient(app).post("/podcasts", json={"label": "Mom"})

    assert response.status_code == 401
    assert fake.requests == []
    assert repository.created == []


def test_the_read_routes_are_not_gated(repository: FakeRepository) -> None:
    """Listing your own podcasts costs nothing; only creating one is gated."""
    _use_gate(allowed=frozenset(), fake=None)

    class Lister:
        def init_db(self) -> None:
            return None

        def close(self) -> None:
            return None

        def list_for_user(self, user_id: str) -> list[PodcastDetail]:
            return []

    app.dependency_overrides[get_podcast_repository] = lambda: Lister()

    response = TestClient(app).get("/podcasts")

    assert response.status_code == 200
    assert json.loads(response.text) == []


# --- Configuration ------------------------------------------------------------


def test_a_malformed_allow_list_fails_settings_validation() -> None:
    """A typo fails startup instead of turning every request into a 500."""
    with pytest.raises(ValidationError, match="PODCAST_ALLOWED_USER_IDS"):
        Settings(_env_file=None, podcast_allowed_user_ids=f"{OWNER},not-a-uuid")


def test_a_malformed_allow_list_in_the_environment_fails_get_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PODCAST_ALLOWED_USER_IDS", "not-a-uuid")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_a_well_formed_allow_list_is_accepted() -> None:
    settings = Settings(_env_file=None, podcast_allowed_user_ids=f"{OWNER}, {OTHER_USER}")

    assert settings.podcast_allowed_user_ids == f"{OWNER}, {OTHER_USER}"


# --- A RevenueCat key configured by ARN that did not resolve at startup -------

SECRET_ARN = "arn:aws:secretsmanager:us-east-1:123456789012:secret:revenuecat"


def test_an_unresolved_key_is_unavailable_not_a_denial() -> None:
    built: list[str] = []
    checker = SecretKeyEntitlementChecker(
        resolve_key=lambda: None,
        build=lambda key: built.append(key) or CountingChecker([True]),
    )

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(checker.is_entitled(OWNER))
    assert built == []


def test_the_key_is_resolved_again_on_a_later_check_and_then_kept() -> None:
    keys: list[str | None] = [None, SECRET_KEY]
    resolves: list[int] = []
    built: list[str] = []
    inner = CountingChecker([True])

    def resolve_key() -> str | None:
        resolves.append(1)
        return keys[min(len(resolves), len(keys)) - 1]

    def build(key: str) -> CountingChecker:
        built.append(key)
        return inner

    checker = SecretKeyEntitlementChecker(resolve_key=resolve_key, build=build)

    with pytest.raises(EntitlementUnavailableError):
        asyncio.run(checker.is_entitled(OWNER))
    assert asyncio.run(checker.is_entitled(OWNER)) is True
    assert asyncio.run(checker.is_entitled(OWNER)) is True

    assert len(resolves) == 2, "a resolved key is not fetched again"
    assert built == [SECRET_KEY]
    assert inner.calls == [OWNER, OWNER]


def test_an_unresolved_revenuecat_secret_answers_503_not_403(
    repository: FakeRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    arns: list[str] = []

    def unresolved(arn: str, *, region: str) -> None:
        arns.append(arn)
        return None

    monkeypatch.setattr("app.main.fetch_secret", unresolved)
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        provision_api_key=API_KEY,
        revenuecat_secret_api_key_secret_arn=SECRET_ARN,
    )

    response = _post(TestClient(app))

    assert response.status_code == 503
    assert response.json() == {"detail": "entitlement_unavailable"}
    assert response.headers["cache-control"] == "private, no-store"
    assert arns == [SECRET_ARN]
    assert repository.created == []


def test_an_allow_listed_user_passes_while_the_revenuecat_secret_is_unresolved(
    repository: FakeRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.main.fetch_secret", lambda arn, *, region: None)
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        provision_api_key=API_KEY,
        podcast_allowed_user_ids=OWNER,
        revenuecat_secret_api_key_secret_arn=SECRET_ARN,
    )

    assert _post(TestClient(app)).status_code == 202


# --- Logging a refusal --------------------------------------------------------


def test_a_refusal_is_logged_with_the_user_and_the_reason(
    repository: FakeRepository, caplog: pytest.LogCaptureFixture
) -> None:
    _use_gate(allowed=frozenset(), fake=_responding(200, _subscriber({})))

    with caplog.at_level("WARNING", logger="app.main"):
        assert _post(TestClient(app)).status_code == 403

    (record,) = [r for r in caplog.records if "refused POST /podcasts" in r.getMessage()]
    assert OWNER in record.getMessage()
    assert "no active podcast_generation entitlement" in record.getMessage()


def test_a_refusal_without_revenuecat_is_logged_as_not_allow_listed(
    repository: FakeRepository, caplog: pytest.LogCaptureFixture
) -> None:
    _use_gate(allowed=frozenset(), fake=None)

    with caplog.at_level("WARNING", logger="app.main"):
        assert _post(TestClient(app)).status_code == 403

    (record,) = [r for r in caplog.records if "refused POST /podcasts" in r.getMessage()]
    assert OWNER in record.getMessage()
    assert "not on PODCAST_ALLOWED_USER_IDS and RevenueCat is not configured" in record.getMessage()

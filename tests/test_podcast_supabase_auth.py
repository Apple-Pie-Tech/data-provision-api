"""Auth contract for POST /podcasts' Supabase bearer token.

Separate from test_podcast_auth.py, which pins the `x-api-key` deterrent; this
file pins real authentication. Both gates run during the transition and their
401s are deliberately identical from outside.

The assertions that matter most are not the status codes but
`repository.created == []` and `repository.scheduled == []`: POST /podcasts
spends a Bedrock call, several Polly calls and S3 writes, so a refused request
must not create a row or schedule generation. A gate that returns 401 *after*
starting the work would pass a status-code-only test.

Tokens are minted with an ephemeral keypair and the JWKS fetch is injected, so
nothing here needs the network or a live Supabase project.
"""

from __future__ import annotations

import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from app.main import (
    Settings,
    app,
    require_identity,
    get_podcast_generation_dependencies,
    get_podcast_repository,
    get_point_reader,
    get_settings,
    get_supabase_verifier,
)
from app.podcast_schemas import PodcastDetail
from app.supabase_jwt import SupabaseJwtVerifier
from app.vector_store import UniverseRead  # pyright: ignore[reportMissingImports]

SUPABASE_URL = "https://project.supabase.co"
ISSUER = f"{SUPABASE_URL}/auth/v1"
USER_ID = "11111111-2222-3333-4444-555555555555"
KID = "provision-test-kid"


class FakeRepository:
    def __init__(self) -> None:
        self.created: list[str] = []
        self.owners: list[str] = []

    def init_db(self) -> None:
        return None

    def close(self) -> None:
        return None

    def create(self, label: str, *, user_id: str) -> PodcastDetail:
        self.created.append(label)
        self.owners.append(user_id)
        return PodcastDetail(id="podcast-1", label=label, status="pending")

    def list_for_user(self, user_id: str) -> list[PodcastDetail]:
        return []

    def get_for_user(self, podcast_id: str, user_id: str) -> PodcastDetail | None:
        return None


class FakePointReader:
    async def read_universe(self) -> UniverseRead:
        return UniverseRead()


class _FakeResponse:
    def __init__(self, document) -> None:
        self._document = document

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._document


class _FakeJwksClient:
    def __init__(self, document, *, error: Exception | None = None) -> None:
        self._document = document
        self._error = error

    async def get(self, url: str):
        if self._error is not None:
            raise self._error
        return _FakeResponse(self._document)


_PRIVATE_KEY = ec.generate_private_key(ec.SECP256R1())
_JWK = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(_PRIVATE_KEY.public_key()))
_JWK |= {"kid": KID, "alg": "ES256", "use": "sig"}
_JWKS = {"keys": [_JWK]}


def _token(*, key=None, **overrides) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": "authenticated",
        "sub": USER_ID,
        "role": "authenticated",
        "iat": now - 10,
        "exp": now + 3600,
    }
    claims.update(overrides)
    return jwt.encode(claims, key or _PRIVATE_KEY, algorithm="ES256", headers={"kid": KID})


def _bearer(token: str | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token or _token()}"}


@pytest.fixture
def repository(monkeypatch: pytest.MonkeyPatch) -> FakeRepository:
    fake = FakeRepository()
    # This file is about real token verification, so the signed-in default
    # from tests/conftest.py is removed.
    app.dependency_overrides.pop(require_identity, None)
    app.dependency_overrides[get_podcast_repository] = lambda: fake
    app.dependency_overrides[get_point_reader] = lambda: FakePointReader()
    app.dependency_overrides[get_podcast_generation_dependencies] = lambda: None

    scheduled: list[str] = []

    async def fake_generation(podcast_id: str, settings: Settings, user_id: str) -> None:
        scheduled.append(podcast_id)

    monkeypatch.setattr("app.main.run_podcast_generation_from_settings", fake_generation)
    fake.scheduled = scheduled  # type: ignore[attr-defined]

    yield fake
    app.dependency_overrides.clear()


def _configured(*, error: Exception | None = None) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, supabase_url=SUPABASE_URL
    )
    app.dependency_overrides[get_supabase_verifier] = lambda: SupabaseJwtVerifier(
        supabase_url=SUPABASE_URL,
        audience="authenticated",
        http_client=_FakeJwksClient(_JWKS, error=error),
    )


def _unconfigured() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, supabase_url=None)


def test_everything_is_refused_when_supabase_url_is_unset(repository: FakeRepository) -> None:
    """Fail closed (ADR-0002): no verifier means no caller, so no user's data.

    Unlike PROVISION_API_KEY, an unset SUPABASE_URL does not skip the check:
    every route here returns or creates someone's data.
    """
    _unconfigured()
    client = TestClient(app)

    assert client.post("/podcasts", json={"label": "product-updates"}).status_code == 401
    assert client.get("/universe").status_code == 401
    assert client.get("/podcasts").status_code == 401
    assert client.get("/podcasts/podcast-1").status_code == 401
    assert repository.created == []


def test_a_valid_bearer_token_is_accepted(repository: FakeRepository) -> None:
    _configured()
    client = TestClient(app)

    response = client.post("/podcasts", json={"label": "product-updates"}, headers=_bearer())

    assert response.status_code == 202
    assert repository.created == ["product-updates"]
    assert repository.owners == [USER_ID]


def test_a_missing_authorization_header_spends_nothing(repository: FakeRepository) -> None:
    _configured()
    client = TestClient(app)

    response = client.post("/podcasts", json={"label": "product-updates"})

    assert response.status_code == 401
    assert response.json() == {"detail": "unauthorized"}
    assert repository.created == [], "the row must not be created"
    assert repository.scheduled == [], "generation must not be scheduled"


def test_a_token_signed_by_another_key_spends_nothing(repository: FakeRepository) -> None:
    _configured()
    impostor = ec.generate_private_key(ec.SECP256R1())
    client = TestClient(app)

    response = client.post(
        "/podcasts",
        json={"label": "product-updates"},
        headers=_bearer(_token(key=impostor)),
    )

    assert response.status_code == 401
    assert repository.created == []
    assert repository.scheduled == []


def test_an_expired_token_spends_nothing(repository: FakeRepository) -> None:
    _configured()
    now = int(time.time())
    client = TestClient(app)

    response = client.post(
        "/podcasts",
        json={"label": "product-updates"},
        headers=_bearer(_token(exp=now - 1, iat=now - 3600)),
    )

    assert response.status_code == 401
    assert repository.created == []
    assert repository.scheduled == []


def test_a_token_for_another_issuer_spends_nothing(repository: FakeRepository) -> None:
    _configured()
    client = TestClient(app)

    response = client.post(
        "/podcasts",
        json={"label": "product-updates"},
        headers=_bearer(_token(iss="https://evil.supabase.co/auth/v1")),
    )

    assert response.status_code == 401
    assert repository.created == []


def test_a_non_bearer_scheme_is_rejected(repository: FakeRepository) -> None:
    _configured()
    client = TestClient(app)

    response = client.post(
        "/podcasts",
        json={"label": "product-updates"},
        headers={"Authorization": "Basic dXNlcjpwYXNz"},
    )

    assert response.status_code == 401
    assert repository.created == []


def test_an_unreachable_jwks_is_a_503_not_a_401(repository: FakeRepository) -> None:
    """A Supabase outage is not the caller's session being invalid."""
    _configured(error=RuntimeError("connection refused"))
    client = TestClient(app)

    response = client.post("/podcasts", json={"label": "product-updates"}, headers=_bearer())

    assert response.status_code == 503
    assert repository.created == [], "nothing may be created when auth is undecidable"


def test_the_read_endpoints_require_a_valid_token(repository: FakeRepository) -> None:
    """ADR-0002: reads are scoped to the verified caller, so they need a token."""
    _configured()
    client = TestClient(app)

    for path in ("/universe", "/podcasts", "/podcasts/podcast-1"):
        assert client.get(path).status_code == 401, path
        assert client.get(path, headers=_bearer(_token(exp=1))).status_code == 401, path
        assert client.get(path, headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.get("/podcasts", headers=_bearer()).status_code == 200
    assert client.get("/universe", headers=_bearer()).status_code == 200
    assert client.get("/podcasts/podcast-1", headers=_bearer()).status_code == 404
    assert client.get("/health").status_code == 200


def test_a_token_whose_sub_is_not_a_uuid_is_refused(repository: FakeRepository) -> None:
    """The sub names the user's index, so only a canonical UUID is accepted."""
    _configured()
    client = TestClient(app)

    for sub in ("not-a-uuid", "3F1C2A9E-6B7D-4E1A-9C2F-0D5E8B7A6C41"):
        response = client.get("/universe", headers=_bearer(_token(sub=sub)))
        assert response.status_code == 401, sub
    response = client.post(
        "/podcasts", json={"label": "x"}, headers=_bearer(_token(sub="not-a-uuid"))
    )
    assert response.status_code == 401
    assert repository.created == []


def test_every_refusal_of_a_token_is_never_cached(repository: FakeRepository) -> None:
    """A 401 or 503 from token verification must not be stored by a cache either."""
    _configured()
    client = TestClient(app)

    refusals = [
        client.get("/universe"),
        client.get("/universe", headers={"Authorization": "Basic abc"}),
        client.get("/podcasts", headers=_bearer(_token(exp=1))),
        client.post("/podcasts", json={"label": "x"}, headers=_bearer(_token(exp=1))),
    ]
    _configured(error=RuntimeError("connection refused"))
    refusals.append(client.get("/podcasts", headers=_bearer()))

    for response in refusals:
        assert response.status_code in (401, 503), response.request.url
        assert response.headers.get("cache-control") == "private, no-store", (
            response.request.url
        )

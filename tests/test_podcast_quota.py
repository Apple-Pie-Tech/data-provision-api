"""POST /podcasts counts against the caller's quota before any paid work (ADR-0014)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import (
    app,
    get_podcast_generation_dependencies,
    get_podcast_repository,
    get_settings,
    get_usage_quota,
)
from app.podcast_schemas import PodcastDetail
from app.usage_quota import QuotaExceededError, QuotaUnavailableError
from tests.conftest import OWNER

client = TestClient(app)


class FakeRepository:
    def __init__(self) -> None:
        self.created: list[str] = []

    def create(self, label: str, *, user_id: str) -> PodcastDetail:
        self.created.append(label)
        return PodcastDetail(id="podcast-1", label=label, status="pending")


class FakeQuota:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.consumed: list[tuple[str, dict[str, int]]] = []

    def consume(self, user_id: str, amounts: dict[str, int]) -> None:
        if self.error:
            raise self.error
        self.consumed.append((user_id, dict(amounts)))


@pytest.fixture
def quota() -> FakeQuota:
    return FakeQuota()


@pytest.fixture
def scheduled() -> list[str]:
    return []


@pytest.fixture
def repository(
    quota: FakeQuota, scheduled: list[str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeRepository]:
    fake = FakeRepository()

    async def fake_generation(podcast_id: str, settings: Settings, user_id: str) -> None:
        scheduled.append(podcast_id)

    monkeypatch.setattr("app.main.run_podcast_generation_from_settings", fake_generation)
    overrides = {
        get_settings: lambda: Settings(_env_file=None),
        get_podcast_repository: lambda: fake,
        get_podcast_generation_dependencies: lambda: None,
        get_usage_quota: lambda: quota,
    }
    app.dependency_overrides.update(overrides)
    yield fake
    for dependency in overrides:
        app.dependency_overrides.pop(dependency, None)


def test_a_podcast_is_counted_for_the_verified_caller(
    repository: FakeRepository, quota: FakeQuota, scheduled: list[str]
) -> None:
    assert client.post("/podcasts", json={"label": "Garden"}).status_code == 202

    assert quota.consumed == [(OWNER, {"podcasts": 1})]
    assert (repository.created, scheduled) == (["Garden"], ["podcast-1"])


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (QuotaExceededError("podcasts", "quota_day"), 429, "podcasts_quota_day"),
        (QuotaExceededError("podcasts", "not_in_plan"), 429, "podcasts_not_in_plan"),
        (QuotaUnavailableError("down"), 503, "quota_unavailable"),
    ],
)
def test_a_refused_podcast_creates_no_row_and_no_job(
    repository: FakeRepository,
    quota: FakeQuota,
    scheduled: list[str],
    error: Exception,
    status: int,
    detail: str,
) -> None:
    quota.error = error

    response = client.post("/podcasts", json={"label": "Garden"})

    assert (response.status_code, response.json()) == (status, {"detail": detail})
    assert response.headers["cache-control"] == "private, no-store"
    assert (repository.created, scheduled) == ([], [])


@pytest.mark.parametrize("label", ["", "x" * 201])
def test_an_invalid_label_costs_no_quota(
    repository: FakeRepository, quota: FakeQuota, label: str
) -> None:
    assert client.post("/podcasts", json={"label": label}).status_code == 422

    assert quota.consumed == []


def test_a_usage_table_without_valid_tiers_stops_startup() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, usage_table="usage", usage_tiers="{}")

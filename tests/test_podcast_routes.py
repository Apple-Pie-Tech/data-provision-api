from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from app.main import (
    Settings,
    app,
    get_point_reader,
    get_podcast_generation_dependencies,
    get_podcast_repository,
    get_settings,
    get_url_signer,
)
from app.podcast_generation import (  # pyright: ignore[reportMissingImports]
    AudioMerger,
    FALLBACK_COVER_PNG,
)
from app.podcast_schemas import PodcastDetail, PodcastScript, PodcastScriptLine
from app.url_signing import S3PresignedUrlSigner  # pyright: ignore[reportMissingImports]
from app.universe import assemble_universe_graph  # pyright: ignore[reportMissingImports]
from app.vector_store import UniverseRead, VectorPoint  # pyright: ignore[reportMissingImports]
from tests.conftest import OTHER_USER, OWNER


class FakePointReader:
    def __init__(self, points_by_label: dict[str, list[VectorPoint]]) -> None:
        self.points_by_label = points_by_label
        self.calls: list[str] = []

    async def read_universe(self) -> UniverseRead:
        self.calls.append("__all__")
        points: list[VectorPoint] = []
        for label_points in self.points_by_label.values():
            points.extend(label_points)
        return UniverseRead(points=tuple(points))

    async def read_points_for_label(self, label: str | None) -> list[VectorPoint]:
        normalized_label = "" if label is None else label
        self.calls.append(normalized_label)
        return list(self.points_by_label.get(normalized_label, []))


class FakeScriptGenerator:
    def __init__(self, script: PodcastScript) -> None:
        self.script = script
        self.calls: list[dict[str, object]] = []

    def generate_script(self, *, label: str, chunks: list[str]) -> PodcastScript:
        self.calls.append({"label": label, "chunks": chunks})
        return self.script


class FakeTTSClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def synthesize(self, *, text: str, voice: str) -> bytes:
        self.calls.append((text, voice))
        return f"audio:{voice}:{text}".encode()


class FakeBlobStore:
    def __init__(self) -> None:
        self.uploaded_audio: list[tuple[str, bytes]] = []
        self.uploaded_covers: list[tuple[str, bytes]] = []

    def upload_audio(self, *, podcast_id: str, audio: bytes) -> str:
        self.uploaded_audio.append((podcast_id, audio))
        return f"https://blob.example.com/podcasts/{podcast_id}/podcast.wav"

    def upload_cover(self, *, podcast_id: str, cover: bytes) -> str:
        self.uploaded_covers.append((podcast_id, cover))
        return f"https://blob.example.com/podcasts/{podcast_id}/cover.png"


@dataclass(slots=True)
class FakeGenerationDependencies:
    point_reader: FakePointReader
    script_generator: FakeScriptGenerator
    tts_client: FakeTTSClient
    blob_store: FakeBlobStore
    audio_merger: AudioMerger | None
    cover_generator: None = None


class FakePodcastRepository:
    def __init__(self) -> None:
        self.rows: dict[str, PodcastDetail] = {}
        self.owners: dict[str, str] = {}
        self.created_order: list[str] = []
        self._next_id = 1

    def create(self, label: str, *, user_id: str) -> PodcastDetail:
        podcast_id = f"podcast-{self._next_id}"
        self._next_id += 1
        podcast = PodcastDetail(id=podcast_id, label=label, status="pending")
        self.rows[podcast_id] = podcast
        self.owners[podcast_id] = user_id
        self.created_order.append(podcast_id)
        return podcast

    def list_for_user(self, user_id: str) -> list[PodcastDetail]:
        return [
            self._as_list_item(self.rows[podcast_id])
            for podcast_id in reversed(self.created_order)
            if self.owners[podcast_id] == user_id
        ]

    def get_by_id(self, podcast_id: str) -> PodcastDetail | None:
        return self.rows.get(podcast_id)

    def get_for_user(self, podcast_id: str, user_id: str) -> PodcastDetail | None:
        if self.owners.get(podcast_id) != user_id:
            return None
        return self.rows.get(podcast_id)

    def mark_running(self, podcast_id: str) -> PodcastDetail:
        current = self.rows[podcast_id]
        assert current.status == "pending"
        updated = current.model_copy(update={"status": "running", "error": None})
        self.rows[podcast_id] = updated
        return updated

    def mark_completed(
        self,
        podcast_id: str,
        *,
        script: PodcastScript,
        audio_url: str | None,
        cover_url: str | None,
    ) -> PodcastDetail:
        current = self.rows[podcast_id]
        assert current.status == "running"
        updated = current.model_copy(
            update={
                "status": "completed",
                "script": script,
                "audio_url": audio_url,
                "cover_url": cover_url,
                "error": None,
            }
        )
        self.rows[podcast_id] = updated
        return updated

    def mark_failed(self, podcast_id: str, *, error: str) -> PodcastDetail:
        current = self.rows[podcast_id]
        assert current.status == "running"
        updated = current.model_copy(update={"status": "failed", "error": error})
        self.rows[podcast_id] = updated
        return updated

    @staticmethod
    def _as_list_item(podcast: PodcastDetail) -> PodcastDetail:
        return PodcastDetail(
            id=podcast.id,
            label=podcast.label,
            status=podcast.status,
            audio_url=podcast.audio_url,
            cover_url=podcast.cover_url,
            script=None,
            error=podcast.error,
        )


def _override_repository(repository: FakePodcastRepository) -> None:
    app.dependency_overrides[get_podcast_repository] = lambda: repository


def _override_generation_dependencies(dependencies: FakeGenerationDependencies) -> None:
    app.dependency_overrides[get_podcast_generation_dependencies] = lambda: dependencies


def _override_point_reader(reader: FakePointReader) -> None:
    app.dependency_overrides[get_point_reader] = lambda: reader


def _clear_overrides() -> None:
    app.dependency_overrides.clear()


def _build_fakes() -> tuple[FakePodcastRepository, FakeGenerationDependencies]:
    reader = FakePointReader(
        {
            "product-updates": [
                VectorPoint(id="1", user_id=OWNER, label="product-updates", text="first chunk"),
                VectorPoint(id="2", user_id=OWNER, label="product-updates", text="second chunk"),
            ],
            "ops": [VectorPoint(id="3", user_id=OWNER, label="ops", text="ops chunk")],
        }
    )
    generation = FakeGenerationDependencies(
        point_reader=reader,
        script_generator=FakeScriptGenerator(
            PodcastScript(
                parts=[
                    PodcastScriptLine(speaker="host_a", text="Intro"),
                    PodcastScriptLine(speaker="host_b", text="Discussion"),
                ]
            )
        ),
        tts_client=FakeTTSClient(),
        blob_store=FakeBlobStore(),
        audio_merger=lambda clips: b"merged:" + b"|".join(clips),
    )
    return FakePodcastRepository(), generation


def test_health_and_universe_endpoints_still_work() -> None:
    reader = FakePointReader(
        {
            "Alpha": [VectorPoint(id="alpha-central", user_id=OWNER, label="Alpha", is_central=True)],
            "Beta": [VectorPoint(id="beta-member", user_id=OWNER, label="Beta", is_central=False)],
        }
    )
    _override_point_reader(reader)
    client = TestClient(app)

    try:
        health_response = client.get("/health")
        universe_response = client.get("/universe")

        assert health_response.status_code == 200
        assert health_response.json() == {"status": "ok"}
        assert universe_response.status_code == 200
        assert universe_response.json() == assemble_universe_graph(reader.points_by_label["Alpha"] + reader.points_by_label["Beta"]).model_dump(mode="json")
    finally:
        _clear_overrides()


def test_create_list_and_detail_podcast_routes_use_background_generation() -> None:
    repository, generation = _build_fakes()
    _override_repository(repository)
    _override_generation_dependencies(generation)
    client = TestClient(app)

    try:
        first_response = client.post("/podcasts", json={"label": "product-updates"})
        second_response = client.post("/podcasts", json={"label": "ops"})
        list_response = client.get("/podcasts")

        first_id = first_response.json()["id"]
        second_id = second_response.json()["id"]

        assert first_response.status_code == 202
        assert first_response.json()["status"] == "pending"
        assert second_response.status_code == 202
        assert second_response.json()["status"] == "pending"

        first_detail = repository.get_by_id(first_id)
        second_detail = repository.get_by_id(second_id)

        assert first_detail is not None
        assert first_detail.status == "completed"
        assert first_detail.audio_url == f"https://blob.example.com/podcasts/{first_id}/podcast.wav"
        assert first_detail.cover_url == f"https://blob.example.com/podcasts/{first_id}/cover.png"

        assert second_detail is not None
        assert second_detail.status == "completed"

        assert list_response.status_code == 200
        assert [item["id"] for item in list_response.json()] == [second_id, first_id]
        assert list_response.json()[0]["status"] == "completed"
        assert list_response.json()[1]["status"] == "completed"

        detail_response = client.get(f"/podcasts/{first_id}")
        assert detail_response.status_code == 200
        assert detail_response.json()["id"] == first_id
        assert detail_response.json()["label"] == "product-updates"
        assert detail_response.json()["status"] == "completed"
        assert detail_response.json()["script"] == {
            "parts": [
                {"speaker": "host_a", "text": "Intro"},
                {"speaker": "host_b", "text": "Discussion"},
            ]
        }

        missing_response = client.get("/podcasts/missing")
        assert missing_response.status_code == 404
        assert missing_response.json() == {"detail": "podcast not found"}

        assert generation.point_reader.calls == ["product-updates", "ops"]
        assert generation.script_generator.calls == [
            {"label": "product-updates", "chunks": ["first chunk", "second chunk"]},
            {"label": "ops", "chunks": ["ops chunk"]},
        ]
        assert generation.tts_client.calls == [
            ("Intro", "host_a"),
            ("Discussion", "host_b"),
            ("Intro", "host_a"),
            ("Discussion", "host_b"),
        ]
        assert generation.blob_store.uploaded_audio == [
            (first_id, b"merged:audio:host_a:Intro|audio:host_b:Discussion"),
            (second_id, b"merged:audio:host_a:Intro|audio:host_b:Discussion"),
        ]
        assert generation.blob_store.uploaded_covers == [
            (first_id, FALLBACK_COVER_PNG),
            (second_id, FALLBACK_COVER_PNG),
        ]
    finally:
        _clear_overrides()


@pytest.mark.parametrize("label", ["", "   "])
def test_create_podcast_rejects_blank_label(label: str) -> None:
    repository, _ = _build_fakes()
    _override_repository(repository)
    app.dependency_overrides[get_settings] = lambda: Settings(
        qdrant_url="http://qdrant:6333",
        qdrant_api_key="",
    )
    client = TestClient(app)

    try:
        response = client.post("/podcasts", json={"label": label})

        assert response.status_code == 422
        assert repository.rows == {}
    finally:
        _clear_overrides()


def test_list_podcasts_closes_real_repository_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class TrackingRepository:
        def __init__(self) -> None:
            calls.append("repository.__init__")

        def init_db(self) -> None:
            calls.append("repository.init_db")

        def list_for_user(self, user_id: str) -> list[PodcastDetail]:
            calls.append(f"repository.list_for_user:{user_id}")
            return []

        def close(self) -> None:
            calls.append("repository.close")

    monkeypatch.setattr("app.main.PodcastRepository", TrackingRepository)
    client = TestClient(app)

    try:
        response = client.get("/podcasts")

        assert response.status_code == 200
        assert response.json() == []
        assert calls == [
            "repository.__init__",
            "repository.init_db",
            f"repository.list_for_user:{OWNER}",
            "repository.close",
        ]
    finally:
        _clear_overrides()


def test_create_podcast_bootstraps_and_closes_separate_request_and_background_repositories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    captured: dict[str, object] = {}
    repositories: list[TrackingRepository] = []

    class TrackingRepository:
        def __init__(self) -> None:
            self.name = f"repository-{len(repositories) + 1}"
            repositories.append(self)
            calls.append(f"{self.name}.__init__")

        def init_db(self) -> None:
            calls.append(f"{self.name}.init_db")

        def create(self, label: str, *, user_id: str) -> PodcastDetail:
            calls.append(f"{self.name}.create:{label}:{user_id}")
            podcast = PodcastDetail(id="podcast-real", label=label, status="pending")
            captured["podcast"] = podcast
            return podcast

        def close(self) -> None:
            calls.append(f"{self.name}.close")

    def fake_point_reader(settings: Settings, user_id: str) -> str:
        calls.append(f"point_reader:{settings.s3_vector_bucket}:{user_id}")
        return "point-reader"

    def fake_build_generation(*, settings: Settings, point_reader: str) -> str:
        calls.append(f"build_generation:{point_reader}:{settings.s3_vector_bucket}")
        return "generation-deps"

    async def fake_run_generation(
        podcast_id: str,
        repository: TrackingRepository,
        generation: str,
        settings: Settings,
    ) -> None:
        calls.append(f"run_generation:{podcast_id}")
        captured["repository"] = repository
        captured["generation"] = generation
        captured["settings"] = settings

    monkeypatch.setattr("app.main.PodcastRepository", TrackingRepository)
    monkeypatch.setattr("app.main.build_point_reader", fake_point_reader)
    monkeypatch.setattr("app.main.build_podcast_generation_dependencies", fake_build_generation)
    monkeypatch.setattr("app.main.run_podcast_generation", fake_run_generation)

    app.dependency_overrides[get_settings] = lambda: Settings(
        s3_vector_bucket="applepie-vectors",
    )
    client = TestClient(app)

    try:
        response = client.post("/podcasts", json={"label": "product-updates"})

        assert response.status_code == 202
        assert response.json() == {
            "id": "podcast-real",
            "label": "product-updates",
            "status": "pending",
            "audio_url": None,
            "cover_url": None,
            "script": None,
            "error": None,
        }
        assert len(repositories) == 2
        request_repository, background_repository = repositories
        assert request_repository is not background_repository
        assert captured["repository"] is background_repository
        assert captured["generation"] == "generation-deps"
        assert captured["podcast"] == PodcastDetail(
            id="podcast-real",
            label="product-updates",
            status="pending",
        )
        # The background task owns its own repository and closes it, and the
        # request's repository is closed last. There is no vector-client
        # teardown step any more: botocore holds a connection pool, not an
        # event-loop bound session like the async Qdrant client did.
        assert calls == [
            "repository-1.__init__",
            "repository-1.init_db",
            f"repository-1.create:product-updates:{OWNER}",
            "repository-2.__init__",
            "repository-2.init_db",
            # Generation reads the owner's index only.
            f"point_reader:applepie-vectors:{OWNER}",
            "build_generation:point-reader:applepie-vectors",
            "run_generation:podcast-real",
            "repository-2.close",
            "repository-1.close",
        ]
    finally:
        _clear_overrides()


@pytest.mark.asyncio
async def test_background_generation_records_a_dependency_construction_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E35: a crash while wiring dependencies must not strand the row at pending."""

    from app.main import run_podcast_generation_from_settings

    rows: dict[str, PodcastDetail] = {
        "podcast-1": PodcastDetail(id="podcast-1", label="product-updates", status="pending")
    }

    class TrackingRepository:
        def __init__(self) -> None:
            self.closed = False

        def init_db(self) -> None:
            return None

        def get_by_id(self, podcast_id: str) -> PodcastDetail | None:
            return rows.get(podcast_id)

        def mark_failed(self, podcast_id: str, *, error: str) -> PodcastDetail:
            rows[podcast_id] = rows[podcast_id].model_copy(
                update={"status": "failed", "error": error}
            )
            return rows[podcast_id]

        def close(self) -> None:
            self.closed = True

    def exploding_build(*, settings: Settings, point_reader: object) -> object:
        raise RuntimeError("Missing credentials")

    monkeypatch.setattr("app.main.PodcastRepository", TrackingRepository)
    monkeypatch.setattr("app.main.build_point_reader", lambda settings, user_id: "point-reader")
    monkeypatch.setattr("app.main.build_podcast_generation_dependencies", exploding_build)

    await run_podcast_generation_from_settings(
        "podcast-1",
        Settings(),
        OWNER,
    )

    assert rows["podcast-1"].status == "failed"
    assert rows["podcast-1"].error


STORED_AUDIO_URL = (
    "https://applepie-podcasts.s3.us-east-1.amazonaws.com/podcast-1/podcast.wav"
)
STORED_COVER_URL = (
    "https://applepie-podcasts.s3.us-east-1.amazonaws.com/podcast-1/cover.jpg"
)


class _FakeS3:
    """Presigns by appending a marker, so routes can be asserted without AWS."""

    def generate_presigned_url(self, **kwargs: object) -> str:
        params = kwargs["Params"]
        return (
            f"https://{params['Bucket']}.s3.us-east-1.amazonaws.com/{params['Key']}"
            f"?X-Amz-Signature=deadbeef&X-Amz-Expires={kwargs['ExpiresIn']}"
        )


def _override_signer() -> None:
    """Inject the signer rather than letting it resolve real AWS credentials.

    The route contract under test is "every stored URL in the response has been
    through the signer", which must hold on a machine with no AWS profile.
    """
    app.dependency_overrides[get_url_signer] = lambda: S3PresignedUrlSigner(
        client=_FakeS3()
    )


def test_podcast_read_routes_sign_stored_blob_urls() -> None:
    """E52: the row keeps the unsigned S3 URL; the response carries a presigned one."""

    repository = FakePodcastRepository()
    created = repository.create("product-updates", user_id=OWNER)
    repository.rows[created.id] = created.model_copy(
        update={
            "status": "completed",
            "audio_url": STORED_AUDIO_URL,
            "cover_url": STORED_COVER_URL,
        }
    )
    _override_repository(repository)
    _override_signer()
    client = TestClient(app)

    try:
        detail = client.get(f"/podcasts/{created.id}").json()
        listed = client.get("/podcasts").json()[0]

        for payload in (detail, listed):
            assert payload["audio_url"].startswith(f"{STORED_AUDIO_URL}?")
            assert payload["cover_url"].startswith(f"{STORED_COVER_URL}?")
            query = parse_qs(urlsplit(payload["audio_url"]).query)
            assert query["X-Amz-Signature"] == ["deadbeef"]
            assert query["X-Amz-Expires"] == ["3600"]

        # The stored row must never gain a token: it would expire in place.
        assert repository.rows[created.id].audio_url == STORED_AUDIO_URL
    finally:
        _clear_overrides()


def test_universe_route_signs_point_audio_urls() -> None:
    """E52: /universe surfaces S3 URLs written by data-ingestion; sign those too."""

    stored_audio = (
        "https://applepie-audio.s3.us-east-1.amazonaws.com/audio/in-1/source.wav"
    )
    reader = FakePointReader(
        {
            "Alpha": [
                VectorPoint(id="alpha-central", user_id=OWNER, label="Alpha", is_central=True, audio_url=stored_audio),
                VectorPoint(id="alpha-text", user_id=OWNER, label="Alpha"),
            ]
        }
    )
    _override_point_reader(reader)
    _override_signer()
    client = TestClient(app)

    try:
        points = {point["id"]: point for point in client.get("/universe").json()["points"]}

        assert points["alpha-central"]["audio_url"].startswith(f"{stored_audio}?")
        assert "X-Amz-Signature=deadbeef" in points["alpha-central"]["audio_url"]
        assert points["alpha-text"]["audio_url"] is None
    finally:
        _clear_overrides()


def test_another_users_podcast_looks_like_it_does_not_exist() -> None:
    """A non-owner gets the same 404 as a missing id, and nothing is signed."""
    repository = FakePodcastRepository()
    theirs = repository.create("theirs", user_id=OTHER_USER)
    repository.rows[theirs.id] = theirs.model_copy(
        update={"status": "completed", "audio_url": STORED_AUDIO_URL}
    )
    signed: list[str | None] = []

    class RecordingSigner:
        def sign(self, url: str | None) -> str | None:
            signed.append(url)
            return url

    _override_repository(repository)
    app.dependency_overrides[get_url_signer] = lambda: RecordingSigner()
    client = TestClient(app)

    try:
        theirs_response = client.get(f"/podcasts/{theirs.id}")
        missing_response = client.get("/podcasts/no-such-id")
        listed = client.get("/podcasts")

        assert theirs_response.status_code == 404
        assert theirs_response.json() == missing_response.json()
        assert theirs_response.headers["cache-control"] == "private, no-store"
        assert listed.json() == []
        assert signed == []
    finally:
        _clear_overrides()


def test_a_created_podcast_is_owned_by_the_caller() -> None:
    repository, generation = _build_fakes()
    _override_repository(repository)
    _override_generation_dependencies(generation)
    client = TestClient(app)

    try:
        response = client.post("/podcasts", json={"label": "ops"})

        assert response.status_code == 202
        assert repository.owners[response.json()["id"]] == OWNER
        assert response.headers["cache-control"] == "private, no-store"
    finally:
        _clear_overrides()


def test_podcast_reads_are_never_cached() -> None:
    repository = FakePodcastRepository()
    created = repository.create("mine", user_id=OWNER)
    _override_repository(repository)
    _override_signer()
    client = TestClient(app)

    try:
        for path in ("/podcasts", f"/podcasts/{created.id}"):
            assert client.get(path).headers["cache-control"] == "private, no-store"
    finally:
        _clear_overrides()

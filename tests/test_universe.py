from app.universe import assemble_universe_graph  # pyright: ignore[reportMissingImports]
from app.vector_store import StoredRecord, VectorPoint  # pyright: ignore[reportMissingImports]


def test_assemble_universe_graph_builds_member_edges_and_no_all_to_all_centre_edges() -> None:
    points = [
        VectorPoint(id="beta-member", label="Beta", is_central=False),
        VectorPoint(id="alpha-central", label="Alpha", is_central=True),
        VectorPoint(id="beta-central", label="Beta", is_central=True),
        VectorPoint(id="alpha-member", label="Alpha", is_central=False),
    ]

    response = assemble_universe_graph(points)

    assert response.model_dump() == {
        "points": [
            {
                "id": "beta-member",
                "label": "Beta",
                "audio_url": None,
                "is_synthetic": False,
                "is_central": False,
            },
            {
                "id": "alpha-central",
                "label": "Alpha",
                "audio_url": None,
                "is_synthetic": False,
                "is_central": True,
            },
            {
                "id": "beta-central",
                "label": "Beta",
                "audio_url": None,
                "is_synthetic": False,
                "is_central": True,
            },
            {
                "id": "alpha-member",
                "label": "Alpha",
                "audio_url": None,
                "is_synthetic": False,
                "is_central": False,
            },
        ],
        "edges": [
            {"source_id": "alpha-member", "target_id": "alpha-central"},
            {"source_id": "beta-member", "target_id": "beta-central"},
        ],
        "memory_count": 0,
        "topic_count": 0,
    }


def test_assemble_universe_graph_skips_member_edges_for_missing_central_label() -> None:
    points = [
        VectorPoint(id="orphan-member", label="Orphan", is_central=False),
        VectorPoint(id="kept-central", label="Kept", is_central=True),
        VectorPoint(id="kept-member", label="Kept", is_central=False),
    ]

    response = assemble_universe_graph(points)

    assert response.model_dump()["edges"] == [
        {"source_id": "kept-member", "target_id": "kept-central"}
    ]


def test_assemble_universe_graph_uses_stable_primary_central_for_duplicates() -> None:
    points = [
        VectorPoint(id="topic-member", label="Topic", is_central=False),
        VectorPoint(id="topic-z", label="Topic", is_central=True),
        VectorPoint(id="topic-a", label="Topic", is_central=True),
    ]

    response = assemble_universe_graph(points)

    assert response.model_dump()["edges"] == [
        {"source_id": "topic-member", "target_id": "topic-a"},
    ]


def topic_edges(points: list[VectorPoint]) -> list[tuple[str, str]]:
    central = {point.id for point in points if point.is_central}
    return [
        (edge.source_id, edge.target_id)
        for edge in assemble_universe_graph(points).edges
        if edge.source_id in central and edge.target_id in central
    ]


def test_each_topic_links_to_the_topic_its_centroid_names() -> None:
    points = [
        VectorPoint(id="c-a", label="A", is_central=True, related_keys=("c-b",)),
        VectorPoint(id="c-b", label="B", is_central=True, related_keys=("c-c",)),
        VectorPoint(id="c-c", label="C", is_central=True, related_keys=("c-b",)),
    ]

    # B and C name each other: one link, not two. No A-C link: nobody named it.
    assert topic_edges(points) == [("c-a", "c-b"), ("c-b", "c-c")]


def test_a_link_to_a_key_outside_the_response_is_dropped() -> None:
    # A stale centroid, or one the owner check removed, is not in the response.
    points = [
        VectorPoint(id="c-a", label="A", is_central=True, related_keys=("gone", "c-a")),
        VectorPoint(id="c-b", label="B", is_central=True, related_keys=("c-a",)),
    ]

    assert topic_edges(points) == [("c-a", "c-b")]


def test_a_link_must_join_two_topic_centres() -> None:
    points = [
        VectorPoint(id="member", label="A", is_central=False),
        VectorPoint(id="c-a", label="A", is_central=True, related_keys=("member",)),
    ]

    assert assemble_universe_graph(points).model_dump()["edges"] == [
        {"source_id": "member", "target_id": "c-a"}
    ]


def chunk(key: str, input_id: str | None) -> StoredRecord:
    return StoredRecord(key=key, user_id="owner", input_id=input_id, is_centroid=False)


def centroid(key: str) -> StoredRecord:
    return StoredRecord(key=key, user_id="owner", input_id=None, is_centroid=True)


def test_unlabelled_memories_are_counted_though_the_map_is_empty() -> None:
    response = assemble_universe_graph([], records=[chunk("k1", "m1"), chunk("k2", "m2")])

    assert response.points == []
    assert response.edges == []
    assert response.memory_count == 2
    assert response.topic_count == 0


def test_a_memory_split_into_several_chunks_counts_once() -> None:
    points = [
        VectorPoint(id="k1", label="A"),
        VectorPoint(id="c-a", label="A", is_central=True),
    ]
    records = [
        chunk("k1", "m1"),  # labelled
        chunk("k2", "m1"),  # same memory, not labelled yet
        chunk("k3", "m2"),
        chunk("k4", "m2"),
        chunk("k5", "m3"),
        centroid("c-a"),
    ]

    response = assemble_universe_graph(points, records=records)

    assert response.memory_count == 3
    assert response.topic_count == 1
    assert [point.id for point in response.points] == ["k1", "c-a"]


def test_centroids_count_as_topics_and_never_as_memories() -> None:
    response = assemble_universe_graph([], records=[centroid("c-a"), centroid("c-b")])

    assert response.memory_count == 0
    assert response.topic_count == 2


def test_each_chunk_without_an_input_id_counts_as_its_own_memory() -> None:
    """No input_id means the chunk cannot be grouped, so it is not dropped either."""
    records = [chunk("k1", None), chunk("k2", None), chunk("k3", "m1")]

    assert assemble_universe_graph([], records=records).memory_count == 3


def test_a_chunk_key_cannot_collide_with_an_input_id() -> None:
    records = [chunk("same", None), chunk("other", "same")]

    assert assemble_universe_graph([], records=records).memory_count == 2


def test_no_records_count_as_zero() -> None:
    response = assemble_universe_graph([])

    assert (response.memory_count, response.topic_count) == (0, 0)

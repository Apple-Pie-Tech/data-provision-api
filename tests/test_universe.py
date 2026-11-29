from app.universe import assemble_universe_graph  # pyright: ignore[reportMissingImports]
from app.vector_store import VectorPoint  # pyright: ignore[reportMissingImports]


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

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from .schemas import UniverseEdge, UniversePoint, UniverseResponse  # pyright: ignore[reportMissingImports]
from .vector_store import StoredRecord, VectorPoint  # pyright: ignore[reportMissingImports]


def assemble_universe_graph(
    points: list[VectorPoint], records: Iterable[StoredRecord] = ()
) -> UniverseResponse:
    grouped_points: dict[str, list[VectorPoint]] = defaultdict(list)
    for point in points:
        grouped_points[point.label].append(point)

    response_points = [
        UniversePoint(
            id=point.id,
            label=point.label,
            audio_url=point.audio_url,
            is_synthetic=point.is_synthetic,
            is_central=point.is_central,
        )
        for point in points
    ]

    central_ids = sorted({point.id for point in points if point.is_central})

    edges: list[UniverseEdge] = []

    label_central_ids: dict[str, str] = {}
    for label in sorted(grouped_points):
        label_points = grouped_points[label]
        label_centrals = sorted((point for point in label_points if point.is_central), key=lambda item: item.id)
        if label_centrals:
            label_central_ids[label] = label_centrals[0].id

    for label in sorted(grouped_points):
        label_points = grouped_points[label]
        central_id = label_central_ids.get(label)
        if central_id is None:
            continue

        for point in label_points:
            if point.is_central:
                continue
            edges.append(UniverseEdge(source_id=point.id, target_id=central_id))

    edges.extend(_topic_links(points, set(central_ids)))

    memory_count, topic_count = _count_memories_and_topics(records)

    return UniverseResponse(
        points=response_points,
        edges=edges,
        memory_count=memory_count,
        topic_count=topic_count,
    )


def _count_memories_and_topics(records: Iterable[StoredRecord]) -> tuple[int, int]:
    """Distinct memories among the chunks, and the number of topic centroids.

    A memory is one `input_id`; its chunks count once. A chunk with no
    `input_id` cannot be grouped, so it counts as a memory of its own rather
    than vanishing. The tag keeps a chunk key from colliding with an input id.
    """
    memories: set[tuple[str, str]] = set()
    topic_count = 0
    for stored in records:
        if stored.is_centroid:
            topic_count += 1
        elif stored.input_id is not None:
            memories.add(("input", stored.input_id))
        else:
            memories.add(("chunk", stored.key))
    return len(memories), topic_count


def _topic_links(points: list[VectorPoint], central_ids: set[str]) -> list[UniverseEdge]:
    """Each centroid's links to its nearest topics (ADR-0008), once per pair.

    A link counts only when both ends are centres in this response: a key the
    owner check dropped, or a stale centroid already deleted, is not drawn.
    Replaces linking every centre to every other, which carried no information.
    """
    pairs: set[tuple[str, str]] = set()
    for point in points:
        if point.id not in central_ids:
            continue
        for key in point.related_keys:
            if key != point.id and key in central_ids:
                pairs.add((min(point.id, key), max(point.id, key)))
    return [UniverseEdge(source_id=source, target_id=target) for source, target in sorted(pairs)]


__all__ = ["assemble_universe_graph"]
